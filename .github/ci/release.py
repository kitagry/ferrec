import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import tomllib

VERSION = "0.0.1"
TAG = f"refs/tags/v{VERSION}"
MAIN = "refs/heads/main"
ROOT = Path(__file__).resolve().parents[2]


def require(ok):
    if not ok:
        raise ValueError("Release policy check failed")


def route(repo, event, ref, created, sha, main, tag):
    require(
        repo == "kitagry/ferrec" and sha == main and re.fullmatch("[a-f0-9]{40}", sha)
    )
    if event == "workflow_dispatch" and ref == MAIN:
        return "check"
    require(event == "push" and ref == TAG and created and tag == sha)
    return "publish"


def check_versions(project, core, binding, locked, mode):
    require(mode in ("publish", "check"))
    target = VERSION if mode == "publish" else project["version"]
    expected = [("ferrec", target), ("ferrec-python", target)]
    packages = [c for c in locked if c["name"] in {"ferrec", "ferrec-python"}]
    for items in ([project, binding], [core, binding], packages):
        require(sorted((c["name"], c["version"]) for c in items) == expected)
    if mode == "publish":
        require(
            not any(
                c.strip().lower().startswith("private")
                for c in project.get("classifiers", [])
            )
        )


def read(name):
    with (ROOT / name).open("rb") as f:
        return tomllib.load(f)


def gate():
    env = os.environ
    event = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_bytes())
    refs = subprocess.check_output(
        ["git", "ls-remote", "origin", MAIN, TAG, TAG + "^{}"], text=True
    )
    remote = {ref: sha for sha, ref in (line.split() for line in refs.splitlines())}
    mode = route(
        env["GITHUB_REPOSITORY"],
        env["GITHUB_EVENT_NAME"],
        env["GITHUB_REF"],
        event.get("created") and not event.get("deleted") and not event.get("forced"),
        env["GITHUB_SHA"],
        remote.get(MAIN),
        remote.get(TAG + "^{}", remote.get(TAG)),
    )
    require(
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        == env["GITHUB_SHA"]
    )
    check_versions(
        read("pyproject.toml")["project"],
        read("core/Cargo.toml")["package"],
        read("Cargo.toml")["package"],
        read("Cargo.lock")["package"],
        mode,
    )
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
        print(f"mode={mode}", file=f)


def assemble(source, dist):
    slots = {
        f"checked-{runner}-3.{minor}": (runner, f"3.{minor}")
        for runner in (
            "ubuntu-24.04",
            "ubuntu-24.04-arm",
            "windows-2025",
            "macos-15",
            "macos-15-intel",
        )
        for minor in range(10, 15)
    }
    require({p.name for p in source.iterdir()} == set(slots))
    import verify

    require(verify.publishing() and verify.RELEASE == VERSION)
    dist.mkdir()
    for name, (runner, python) in slots.items():
        folder = source / name
        require(folder.is_dir() and not folder.is_symlink())
        files = set(folder.iterdir())
        require(all(p.is_file() and not p.is_symlink() for p in files))
        wheels = [p for p in files if p.suffix == ".whl"]
        require(len(wheels) == 1)
        wheel = wheels[0]
        tags = verify.check_tag(wheel.name, runner, python)
        verify.contents(wheel, ROOT, tags)
        files.remove(wheel)
        if runner == "ubuntu-24.04" and python == "3.12":
            require(len(files) == 1)
            verify.sdist(files.pop(), ROOT)
        require(not files)
        for path in folder.iterdir():
            with path.open("rb") as src, (dist / path.name).open("xb") as dst:
                shutil.copyfileobj(src, dst)


if __name__ == "__main__":
    if sys.argv[1:] == ["gate"]:
        gate()
    elif sys.argv[1:] == ["collect"]:
        assemble(Path(os.environ["RUNNER_TEMP"]) / "incoming", ROOT / "dist")
    else:
        sys.exit("Expected gate or collect")
