import base64
import csv
import hashlib
import io
import json
import zipfile
from urllib.parse import parse_qsl, urlsplit


def rewrite(data):
    bom = json.loads(data)
    root = bom["metadata"]["component"]
    refs = {}
    for component in [root, *root.get("components", []), *bom["components"]]:
        ref = component["bom-ref"]
        if not ref.startswith("path+file:"):
            continue
        name = component["name"]
        if name not in {"ferrec", "ferrec-python", "_native"}:
            raise ValueError("Unexpected local dependency")
        url = urlsplit(component["purl"])
        query = parse_qsl(url.query, strict_parsing=True)
        if (
            len(query) != 1
            or query[0][0] != "download_url"
            or not query[0][1].startswith("file:")
        ):
            raise ValueError("Unexpected workspace URL")
        portable = url._replace(query="").geturl()
        refs[ref] = portable
        component["bom-ref"] = component["purl"] = portable
    for edge in bom["dependencies"]:
        edge["ref"] = refs.get(edge["ref"], edge["ref"])
        if "dependsOn" in edge:
            edge["dependsOn"] = [refs.get(dep, dep) for dep in edge["dependsOn"]]
    result = json.dumps(bom, ensure_ascii=False).encode()
    if b"file:" in result.lower():
        raise ValueError("Unresolved local reference")
    return result


def digest(data):
    encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
    return "sha256=" + encoded.rstrip(b"=").decode()


def normalize(wheel):
    target = wheel.parent / "portable" / wheel.name
    target.parent.mkdir()
    with zipfile.ZipFile(wheel) as source:
        (sbom,) = (
            n for n in source.namelist() if n.endswith("/ferrec-python.cyclonedx.json")
        )
        (record,) = (n for n in source.namelist() if n.endswith("/RECORD"))
        original = source.read(sbom)
        updated = rewrite(original)
        rows = list(csv.reader(io.StringIO(source.read(record).decode())))
        (row,) = (r for r in rows if r[0] == sbom)
        if row[1:] != [digest(original), str(len(original))]:
            raise ValueError("Inconsistent SBOM record")
        row[1:] = [digest(updated), str(len(updated))]
        buffer = io.StringIO()
        csv.writer(buffer, lineterminator="\n").writerows(rows)
        replacements = {sbom: updated, record: buffer.getvalue().encode()}
        with zipfile.ZipFile(target, "x") as output:
            for info in source.infolist():
                data = replacements.get(info.filename)
                output.writestr(info, source.read(info) if data is None else data)
    return target
