import sys
import unittest
import zipfile
from pathlib import Path

import verify


class NoticeTests(unittest.TestCase):
    def setUp(self):
        self.text = (verify.ROOT / "THIRD_PARTY.txt").read_bytes()
        self.lock = verify.tomllib.loads((verify.ROOT / "Cargo.lock").read_text())[
            "package"
        ]

    def test_reviewed_notices(self):
        verify.notices(self.text, self.lock)

    def test_checkout_line_endings(self):
        data = self.text.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        verify.notices(data, self.lock)

    def test_missing_credit(self):
        (wheel,) = self.dist.glob("*.whl")
        with zipfile.ZipFile(wheel) as archive:
            metadata = archive.read(f"ferrec-{verify.RELEASE}.dist-info/METADATA")
        verify.metadata(metadata)
        for name in (b"LICENSE", b"THIRD_PARTY.txt"):
            with self.assertRaises(ValueError):
                verify.metadata(
                    metadata.replace(b"License-File: " + name, b"Removed: " + name)
                )

    def test_changed_text(self):
        for data in (
            b"",
            self.text[:-16],
            self.text.replace(b"Copyright", b"copyright"),
        ):
            with self.assertRaises(ValueError):
                verify.notices(data, self.lock)

    def test_dependency_changes(self):
        dep = next(p for p in self.lock if "checksum" in p)
        for key in ("version", "checksum", "name"):
            changed = dict(dep, **{key: "changed"})
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.notices(
                    self.text, [changed if p == dep else p for p in self.lock]
                )
        for new in [dict(dep, name="extra"), {"name": "untracked", "version": "1"}]:
            with self.assertRaises(ValueError):
                verify.notices(self.text, [*self.lock, new])

    def test_artifacts(self):
        (wheel,) = self.dist.glob("*.whl")
        (source,) = self.dist.glob("*.tar.gz")
        verify.contents(wheel, verify.ROOT, verify.parse_wheel_filename(wheel.name)[3])
        verify.sdist(source, verify.ROOT)


if __name__ == "__main__":
    NoticeTests.dist = Path(sys.argv.pop(1))
    unittest.main()
