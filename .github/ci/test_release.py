import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import release


class ReleaseTests(unittest.TestCase):
    def test_route(self):
        sha = "a" * 40
        tag = "refs/tags/v0.0.1"
        main = "refs/heads/main"
        args = ["kitagry/ferrec", "push", tag, True, sha, sha, sha]
        self.assertEqual(release.route(*args), "publish")
        for index, value in enumerate(
            ["fork/ferrec", "workflow_dispatch", main, False, "b" * 40, None, None]
        ):
            bad = args.copy()
            bad[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                release.route(*bad)
        with self.assertRaises(ValueError):
            release.route(*args[:2], "refs/tags/v0.0.2", *args[3:])
        self.assertEqual(
            release.route(args[0], "workflow_dispatch", main, False, sha, sha, None),
            "check",
        )

    def test_versions(self):
        project = {"name": "ferrec", "version": "0.0.1"}
        core = project.copy()
        binding = dict(project, name="ferrec-python")
        locked = [core.copy(), binding.copy()]
        release.check_versions(project, core, binding, locked, "publish")
        for package in [project, core, binding, *locked]:
            package["version"] = "0.8.0"
            with self.assertRaises(ValueError):
                release.check_versions(project, core, binding, locked, "publish")
            package["version"] = "0.0.1"
        project["classifiers"] = ["Private :: Do Not Upload"]
        release.check_versions(project, core, binding, locked, "check")
        with self.assertRaises(ValueError):
            release.check_versions(project, core, binding, locked, "publish")

    def test_check_uses_declared_version_only_for_rehearsal(self):
        project = {"name": "ferrec", "version": "0.8.0"}
        binding = dict(project, name="ferrec-python")
        args = (project, project, binding, [project, binding])
        release.check_versions(*args, "check")
        for mode in ("publish", "", "invalid"):
            with self.assertRaises(ValueError):
                release.check_versions(*args, mode)
        with self.assertRaises(ValueError):
            release.check_versions(
                dict(project, version="0.0.1"),
                project,
                binding,
                [project, binding],
                "check",
            )

    def test_incomplete_set(self):
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            release.assemble(Path(tmp), Path(tmp) / "dist")


if __name__ == "__main__":
    unittest.main()
