import os
import platform
import re
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[2]
RUNNER = os.environ["EXPECTED_RUNNER"]
VERSION = os.environ["EXPECTED_PYTHON"]
LINUX = RUNNER in {"ubuntu-24.04", "ubuntu-24.04-arm"}


def run(label, *command, cwd=ROOT):
    print(label, flush=True)
    result = subprocess.run(
        command, check=False, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    if result.returncode:
        tests = re.findall(rb"FAILED tests[/\\](test_\w+\.py::test_\w+)", result.stdout)
        if tests:
            print("Failed tests:", sorted({t.decode() for t in tests}))
        raise SystemExit(f"{label} failed ({result.returncode}). Raw output withheld.")
    return result.stdout


def check_host():
    expected = {
        "macos-15": ("Darwin", "arm64", "aarch64-apple-darwin"),
        "macos-15-intel": ("Darwin", "x86_64", "x86_64-apple-darwin"),
        "windows-2025": ("Windows", "amd64", "x86_64-pc-windows-msvc"),
        "ubuntu-24.04": ("Linux", "x86_64", "x86_64-unknown-linux-gnu"),
        "ubuntu-24.04-arm": ("Linux", "aarch64", "aarch64-unknown-linux-gnu"),
    }
    system, machine, triple = expected[RUNNER]
    if (platform.system(), platform.machine().lower()) != (system, machine):
        raise SystemExit("Unexpected native architecture")
    if LINUX and platform.libc_ver()[0] != "glibc":
        raise SystemExit("Expected glibc")
    if (
        sys.implementation.name != "cpython"
        or sysconfig.get_config_var("Py_GIL_DISABLED")
        or sys.version_info[:2] != tuple(map(int, VERSION.split(".")))
    ):
        raise SystemExit("Unexpected Python runtime")
    if ("host: " + triple).encode() not in run(
        "Check Rust host", "rustc", "-vV"
    ).splitlines():
        raise SystemExit("Unexpected Rust host")


def environment(folder):
    run("Create isolated environment", sys.executable, "-I", "-m", "venv", folder)
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def exercise(artifact, folder, release):
    py = environment(folder)
    run(
        "Install package and binary dependencies",
        py,
        "-I",
        "-m",
        "pip",
        "install",
        "--only-binary=numpy,scipy,pytest",
        "pytest",
        artifact,
        cwd=folder,
    )
    run("Check installed dependencies", py, "-I", "-m", "pip", "check", cwd=folder)
    run(
        "Verify installed imports",
        py,
        "-I",
        "-c",
        """import sys,sysconfig,ferrec,ferrec._native,numpy,scipy
from importlib.metadata import version
from pathlib import Path
assert sys.prefix!=sys.base_prefix and not sysconfig.get_config_var("Py_GIL_DISABLED")
assert all(Path(m.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()) for m in (ferrec,ferrec._native,numpy,scipy))
assert version("ferrec")==sys.argv[1]
""",
        release,
        cwd=folder,
    )
    run(
        "Exercise all four recommenders",
        py,
        "-IB",
        ROOT / "examples/recommend.py",
        cwd=folder,
    )
    tests = run(
        "Run numerical and API regressions",
        py,
        "-IB",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "tests",
    )
    counts = re.findall(rb"\d+ (?:passed|skipped|xfailed)", tests)
    print("Python tests:", ", ".join(c.decode() for c in counts))
    if not any(c.endswith(b" passed") for c in counts):
        raise SystemExit("No passing Python tests")


def check_policy(report):
    verdict = re.search(
        rb'is consistent with the following platform tag: "manylinux_2_(\d+)_(aarch64|x86_64)"\.',
        b" ".join(report.split()),
    )
    arch = b"x86_64" if RUNNER == "ubuntu-24.04" else b"aarch64"
    if not verdict or int(verdict[1]) > 34 or verdict[2] != arch:
        raise SystemExit("Incompatible glibc policy")


def want_sdist(mode, runner, version):
    return version == "3.12" and (not mode or runner == "ubuntu-24.04")


def export_checked(mode, temp, artifacts):
    if mode != "publish":
        return
    if any(
        p.is_symlink() or not p.is_file() or p.read_bytes() != data
        for p, data in artifacts
    ):
        raise ValueError("Artifact changed during verification")
    checked = temp / "checked"
    checked.mkdir()
    for path, data in artifacts:
        with (checked / path.name).open("xb") as out:
            out.write(data)


def encoded_rustflags(env, paths):
    flags = env.get("CARGO_ENCODED_RUSTFLAGS")
    if flags is None:
        flags = "\x1f".join(filter(None, env.get("RUSTFLAGS", "").split(" ")))
    args = [flags] if flags else []
    # rustc uses the last matching prefix, so remap children after their parents.
    for path, label in sorted(paths.items(), key=lambda pair: len(pair[0].parts)):
        if not path.is_absolute() or "\x1f" in str(path):
            raise ValueError("Invalid remap path")
        variants = {str(path), path.as_posix()}
        if path.drive and not str(path).startswith("\\\\"):
            variants.add("\\\\?\\" + str(path))
        for prefix in sorted(variants):
            args.append(f"--remap-path-prefix={prefix}={label}")
    return "\x1f".join(args)


def configure_remap(work):
    home = Path.home()
    sysroot = run("Locate Rust sysroot", "rustc", "--print", "sysroot").decode().strip()
    roots = {
        home: "local",
        Path(os.environ.get("CARGO_HOME", home / ".cargo")): "cargo",
        Path(os.environ.get("RUSTUP_HOME", home / ".rustup")): "rustup",
        Path(sysroot): "rust",
        ROOT: "workspace",
        work.parent: "runner",
        work: "build",
        work / "src": "src",
    }
    paths = {}
    for path, label in roots.items():
        paths[path.absolute()] = label
        paths[path.resolve()] = label
    os.environ["CARGO_ENCODED_RUSTFLAGS"] = encoded_rustflags(os.environ, paths)


def main():
    mode = os.environ.get("RELEASE_MODE", "")
    if mode not in ("", "check", "publish"):
        raise ValueError("Unexpected release mode")
    check_host()
    work = Path(mkdtemp(dir=os.environ["RUNNER_TEMP"]))
    os.environ["CARGO_TARGET_DIR"] = str(work / "target")
    source_tree = work / "src"
    snapshot = work / "tracked.zip"
    run(
        "Export tracked files", "git", "archive", "--format=zip", "-o", snapshot, "HEAD"
    )
    with zipfile.ZipFile(snapshot) as archive:
        if any(i.external_attr >> 28 == 10 for i in archive.infolist()):
            raise SystemExit("Unexpected symbolic link")
        archive.extractall(source_tree)
    if mode in ("check", "publish"):
        configure_remap(work)
    tools = environment(work / "tools")
    deps = ["maturin==1.17.1", "packaging>=24"]
    if VERSION == "3.10":
        deps.append("tomli")
    if LINUX:
        deps.append("auditwheel>=6")
    run(
        "Install build tools",
        tools,
        "-I",
        "-m",
        "pip",
        "install",
        "--only-binary=:all:",
        *deps,
    )
    if VERSION == "3.12":
        run(
            "Test Rust including numerical references",
            "cargo",
            "test",
            "--locked",
            "-p",
            "ferrec",
        )
        run(
            "Exercise four Rust models",
            "cargo",
            "run",
            "--release",
            "--locked",
            "-p",
            "ferrec",
            "--example",
            "recommend",
        )
        run("Check Rust package", "cargo", "package", "--locked", "-p", "ferrec")
    dist = work / "dist"
    flags = (
        ["--compatibility", "manylinux_2_34", "--auditwheel", "check"] if LINUX else []
    )
    run(
        "Build native wheel",
        tools,
        "-I",
        "-m",
        "maturin",
        "build",
        "--locked",
        "--release",
        "-i",
        sys.executable,
        "--out",
        dist,
        *flags,
        cwd=source_tree,
    )
    (wheel,) = dist.glob("*.whl")
    if mode in ("check", "publish"):
        import portable

        wheel = portable.normalize(wheel)
    snapshots = []
    if mode == "publish":
        snapshots.append((wheel, wheel.read_bytes()))
    if LINUX:
        report = run(
            "Inspect shared libraries and versioned symbols",
            tools,
            "-I",
            "-m",
            "auditwheel",
            "show",
            wheel,
        )
        check_policy(report)
    check = [tools, "-B", ROOT / ".github/ci/verify.py"]
    release = run("Read project version", *check, "--version").decode().strip()
    run_check(check, wheel)
    exercise(wheel, work / "wheel", release)
    if want_sdist(mode, RUNNER, VERSION):
        run(
            "Build sdist",
            tools,
            "-I",
            "-m",
            "maturin",
            "sdist",
            "--out",
            dist,
            cwd=source_tree,
        )
        (archive,) = dist.glob("*.tar.gz")
        if mode == "publish":
            snapshots.append((archive, archive.read_bytes()))
        run_check(check, archive)
        os.environ["CARGO_TARGET_DIR"] = str(work / "sdist-target")
        exercise(archive, work / "sdist", release)
    export_checked(mode, Path(os.environ["RUNNER_TEMP"]), snapshots)


def run_check(command, artifact):
    print("Check archive, attribution and build references", flush=True)
    if subprocess.run([*command, artifact], check=False).returncode:
        raise SystemExit("Artifact inspection failed")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise SystemExit(f"Native verification failed ({type(exc).__name__})") from None
