import base64
import csv
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

ROOT = Path(__file__).resolve().parents[2]
with (ROOT / "pyproject.toml").open("rb") as manifest:
    PROJECT = tomllib.load(manifest)["project"]
RELEASE = PROJECT["version"]


def require(ok):
    if not ok:
        raise ValueError("Package invariant failed")


def publishing():
    mode = os.environ.get("RELEASE_MODE", "")
    require(mode in ("", "check", "publish"))
    return mode == "publish"


def check_tag(name, runner, version):
    package, release, build, tags = parse_wheel_filename(name)
    require(package == "ferrec" and str(release) == RELEASE and not build)
    abi = "cp" + version.replace(".", "")
    pattern = {
        "ubuntu-24.04": r"manylinux_2_34_x86_64",
        "ubuntu-24.04-arm": r"manylinux_2_34_aarch64",
        "windows-2025": r"win_amd64",
        "macos-15": r"macosx_\d+_\d+_arm64",
        "macos-15-intel": r"macosx_\d+_\d+_x86_64",
    }[runner]
    for tag in tags:
        require(
            tag.interpreter == tag.abi == abi and re.fullmatch(pattern, tag.platform)
        )
    return tags


def paths(names):
    require(len(set(names)) == len(names))
    for name in names:
        parts = PurePosixPath(name).parts
        require(
            parts
            and not name.startswith("/")
            and not set(parts).intersection(
                {"..", ".git", ".env", ".venv", "target", "__pycache__"}
            )
        )
        require(
            ":" not in name
            and "\\" not in name
            and not name.endswith((".npz", ".npy", ".log", ".pem", ".key", ".pyc"))
        )


def notices(data, packages):
    expected = []
    for dep in packages:
        if dep["name"] in ("ferrec", "ferrec-python") and "source" not in dep:
            continue
        require(
            dep.get("source") == "registry+https://github.com/rust-lang/crates.io-index"
        )
        expected.append(f"Crate: {dep['name']} {dep['version']} {dep['checksum']}")
    text = data.replace(b"\r\n", b"\n")
    headers = [line for line in text.decode().splitlines() if line.startswith("Crate:")]
    require(expected and sorted(headers) == sorted(expected))
    # The digest covers the reviewed license bodies as well as their attribution.
    require(
        hashlib.sha256(text).hexdigest()
        == "35dc848fffb9a19467c541a6e4065dca2f58d7d139c1b05132d77abcc3d3cafb"
    )


def inspect_files(files, root):
    notice = (root / "THIRD_PARTY.txt").read_bytes().replace(b"\r\n", b"\n")
    notices(notice, tomllib.loads((root / "Cargo.lock").read_text())["package"])
    license_text = (root / "LICENSE").read_bytes().splitlines()
    require(license_text == (root / "core/LICENSE").read_bytes().splitlines())
    hints = [str(root), str(Path.home())] + [
        os.environ.get(k, "") for k in ("RUNNER_TEMP", "CARGO_HOME", "RUSTUP_HOME")
    ]
    fingerprints = {p.replace("\\", "/").lower().encode() for p in hints if len(p) > 3}
    publish = publishing()
    found = 0
    for name, data in files.items():
        if PurePosixPath(name).name == "LICENSE":
            require(data.splitlines() == license_text)
        if PurePosixPath(name).name == "THIRD_PARTY.txt":
            require(data.replace(b"\r\n", b"\n") == notice)
        normalized = data.lower().replace(b"\\", b"/").replace(b"//", b"/")
        reference = (
            any(p in normalized for p in fingerprints) or b"file:/" in normalized
        )
        if publish:
            require(not reference)
            require(
                not re.search(
                    rb"(?<![a-z0-9_-])file:\S|/(?:home|users|tmp|nix/store)/",
                    normalized,
                )
            )
        found += reference
    if found:
        print(
            f"::warning::Build environment references in {found} entries. Keep this build private.",
            flush=True,
        )


def check_private(declared, actual):
    def private(values):
        return sorted(
            c.strip() for c in values if c.strip().lower().startswith("private")
        )

    expected = private(declared)
    require(private(actual) == expected)
    require(not publishing() or not expected)


def metadata(data):
    m = BytesParser().parsebytes(data)
    require(m["Name"] == "ferrec" and m["Version"] == RELEASE)
    require(m["License-Expression"] == "MIT")
    require(sorted(m.get_all("License-File", [])) == ["LICENSE", "THIRD_PARTY.txt"])
    check_private(PROJECT.get("classifiers", []), m.get_all("Classifier", []))
    require(
        m["Requires-Python"] == ">=3.10"
        and set(m.get_all("Requires-Dist")) == {"numpy>=1.24", "scipy>=1.10"}
    )


def attribution(data, root):
    bom = json.loads(data)
    components = bom["components"]
    require(any(c.get("author") for c in components))
    package = bom["metadata"]["component"]
    entries = components + [package] + package.get("components", [])
    refs = {c["bom-ref"] for c in entries}
    require(len(refs) == len(entries))
    for dep in bom["dependencies"]:
        require(dep["ref"] in refs and set(dep.get("dependsOn", [])) <= refs)
    require(all(c.get("licenses") for c in components))
    hashes = {
        (c["name"], c["version"], h["content"])
        for c in components
        for h in c.get("hashes", [])
        if h["alg"] == "SHA-256"
    }
    lock = tomllib.loads((root / "Cargo.lock").read_text())
    pinned = {
        (c["name"], c["version"], c["checksum"])
        for c in lock["package"]
        if "checksum" in c
    }
    require(hashes and hashes == pinned)
    if publishing():
        # Pin the reviewed attribution without embedding third-party contact details.
        credits = sorted(
            (c["name"], c.get("author"), c["licenses"]) for c in components
        )
        digest = hashlib.sha256(
            json.dumps(credits, sort_keys=True).encode()
        ).hexdigest()
        require(
            digest == "02f31a5fb3d5d0de39a68bb81d21fb45fa71980d2357bbe02da57ea35db43b1a"
        )
    crates = components + [package]
    names = {c["bom-ref"]: c["name"] for c in crates}
    locked = lock["package"]
    require(package["name"] == "ferrec-python")
    require(
        sorted((c["name"], c["version"]) for c in crates)
        == sorted((c["name"], c["version"]) for c in locked)
    )
    graph = {d["ref"]: set(d.get("dependsOn", [])) for d in bom["dependencies"]}
    require(len(graph) == len(bom["dependencies"]) and graph.keys() == names.keys())
    require(len(set(names.values())) == len(locked))
    expected = {
        c["name"]: {d.split()[0] for d in c.get("dependencies", [])} for c in locked
    }
    for ref, deps in graph.items():
        require(
            deps <= names.keys() and {names[d] for d in deps} == expected[names[ref]]
        )
    print(
        "SBOM components:",
        len(components),
        "with attribution:",
        sum(bool(c.get("author")) for c in components),
        flush=True,
    )


def wheel(path, root, runner, version):
    tags = check_tag(path.name, runner, version)
    require(tags.intersection(sys_tags()))
    contents(path, root, tags)


def contents(path, root, tags):
    with zipfile.ZipFile(path) as archive:
        paths(archive.namelist())
        require(archive.testzip() is None)
        require(all((i.external_attr >> 28) != 10 for i in archive.infolist()))
        files = {n: archive.read(n) for n in archive.namelist()}
    prefix = f"ferrec-{RELEASE}.dist-info/"
    native = [
        n
        for n in files
        if n.startswith("ferrec/_native.") and n.endswith((".so", ".pyd"))
    ]
    require(len(native) == 1)
    expected = {
        prefix + n
        for n in (
            "WHEEL",
            "METADATA",
            "RECORD",
            "licenses/LICENSE",
            "licenses/THIRD_PARTY.txt",
            "sboms/ferrec-python.cyclonedx.json",
        )
    }
    expected.update(
        "ferrec/" + n for n in ("__init__.py", "_native.pyi", "_storage.py", "py.typed")
    )
    require(set(files) == expected | set(native))
    require(
        set(BytesParser().parsebytes(files[prefix + "WHEEL"]).get_all("Tag"))
        == {str(t) for t in tags}
    )
    metadata(files[prefix + "METADATA"])
    attribution(files[prefix + "sboms/ferrec-python.cyclonedx.json"], root)
    records = list(csv.reader(io.StringIO(files[prefix + "RECORD"].decode())))
    require(len(records) == len(files) and {r[0] for r in records} == set(files))
    for name, digest, size in records:
        if name == prefix + "RECORD":
            require(not digest and not size)
        else:
            raw = files[name]
            require(int(size) == len(raw))
            require(
                digest
                == "sha256="
                + base64.urlsafe_b64encode(hashlib.sha256(raw).digest())
                .rstrip(b"=")
                .decode()
            )
    inspect_files(files, root)


def sdist(path, root):
    require(path.name == f"ferrec-{RELEASE}.tar.gz")
    with tarfile.open(path) as archive:
        paths(archive.getnames())
        require(
            all(
                m.isfile()
                and m.name.startswith(f"ferrec-{RELEASE}/")
                and not m.uname
                and not m.gname
                for m in archive
            )
        )
        files = {
            m.name.split("/", 1)[1]: archive.extractfile(m).read() for m in archive
        }
    expected = {
        "Cargo.toml",
        "Cargo.lock",
        "LICENSE",
        "THIRD_PARTY.txt",
        "README.md",
        "pyproject.toml",
        "benchmark.py",
        "PKG-INFO",
    }
    for folder in ("src", "core", "python", "examples", "tests", "benchmarks"):
        expected.update(
            p.relative_to(root).as_posix()
            for p in (root / folder).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        )
    require(expected == set(files))
    require(
        tomllib.loads(files["Cargo.lock"].decode())
        == tomllib.loads((root / "Cargo.lock").read_text())
    )
    project = tomllib.loads(files["pyproject.toml"].decode())["project"]
    require(project["version"] == RELEASE)
    check_private(PROJECT.get("classifiers", []), project.get("classifiers", []))
    metadata(files["PKG-INFO"])
    inspect_files(files, root)


if __name__ == "__main__":
    try:
        if sys.argv[1] == "--version":
            print(RELEASE)
            sys.exit(0)
        artifact = Path(sys.argv[1])
        if artifact.suffix == ".whl":
            wheel(
                artifact,
                ROOT,
                os.environ["EXPECTED_RUNNER"],
                os.environ["EXPECTED_PYTHON"],
            )
        else:
            sdist(artifact, ROOT)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        tarfile.TarError,
        zipfile.BadZipFile,
    ) as exc:
        raise SystemExit(f"Artifact inspection failed ({type(exc).__name__})") from None
