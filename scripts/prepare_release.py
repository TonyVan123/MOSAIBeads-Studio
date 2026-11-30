"""Audit Git history and assemble release notices and SHA-256 checksums."""

import hashlib
import re
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from PyInstaller.archive.readers import CArchiveReader

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
SECRET = re.compile(
    rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"
    rb"|(?:gh[pousr]_|github_pat_|sk-(?:proj-|ant-)?)[A-Za-z0-9_-]{24,}"
    rb"|(?:AKIA|ASIA)[A-Z0-9]{16}|xox[baprs]-[A-Za-z0-9-]{15,}"
    rb"|https?://[^/\s:@]+:[^/\s@]+@[\w.-]+"
    rb"|(?im:^\s*(?:api[_-]?key|auth[_-]?token|password|client_secret)\s*[:=]\s*[\"'][^\s\"']{12,}[\"'])"
)
PRIVATE = {".git", ".venv", "node_modules", ".env", "homework_final", "conversations",
           "handoff_to_codex.md", "test_picture.jpg", "test_picture.xlsx", "outputs", "dist", "build"}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def check_content(name, data):
    if SECRET.search(data):
        raise ValueError(f"Possible credential in {name}; inspect locally.")


def main():
    # Walk every tree that will be published, including old names for renamed blobs.
    commits = git("rev-list", "HEAD").decode().splitlines()
    seen = set()
    largest = (0, "")
    for commit in commits:
        check_content(commit, git("cat-file", "commit", commit))
        for row in git("ls-tree", "-r", "-z", commit).split(b"\0"):
            if not row:
                continue
            header, raw_name = row.split(b"\t", 1)
            mode, kind, oid = header.decode().split()
            name = raw_name.decode()
            path = Path(name.lower())
            if (PRIVATE.intersection(path.parts) or path.name.startswith(".env.")
                    or path.suffix in {".exe", ".pth", ".pem", ".pfx", ".key", ".safetensors"}
                    or mode not in {"100644", "100755"} or kind != "blob"):
                raise ValueError(f"Unexpected release path: {name}")
            if oid not in seen:
                seen.add(oid)
                data = git("cat-file", "blob", oid)
                if len(data) > 20 * 1024**2:
                    raise ValueError(f"Oversized source file: {name}")
                largest = max(largest, (len(data), name))
                check_content(name, data)
    print(f"{len(commits)} commits, {len(seen)} distinct blobs; largest source: {largest}")

    exe = DIST / "MOSAIBeads.exe"
    bundle = CArchiveReader(str(exe))
    names = {name.replace("\\", "/"): name for name in bundle.toc}
    for directory in ("frontend/dist", "assets/parser", "assets/samples", "data/models", "data/palettes"):
        for path in (ROOT / directory).rglob("*"):
            if path.is_file():
                key = path.relative_to(ROOT).as_posix()
                if bundle.extract(names[key]) != path.read_bytes():
                    raise ValueError(f"Bundled resource differs: {key}")
    modules = bundle.open_embedded_archive("PYZ.pyz").toc
    heavy = {"torch", "torchvision", "onnxruntime", "rembg", "transformers", "lpips", "open_clip"}
    if heavy.intersection(key.split(".")[0] for key in modules):
        raise ValueError("Optional inference packages in executable")
    for key in names:
        path = Path(key.lower())
        if (PRIVATE.difference({"dist"}).intersection(path.parts)
                or path.suffix in {".pth", ".safetensors"} or path.name.startswith(("cudart", "cudnn"))):
            raise ValueError(f"Unexpected executable payload: {key}")
    notices = DIST / "THIRD-PARTY-LICENSES.zip"
    with ZipFile(notices, "w", ZIP_DEFLATED) as target:
        for key, original in sorted(names.items()):
            if key.startswith("licenses/") or key in {
                "LICENSE", "THIRD_PARTY_NOTICES.md", "data/palettes/SOURCES.md", "data/models/LICENSE-YuNet.txt"
            }:
                target.writestr(ZipInfo(key), bundle.extract(original), compress_type=ZIP_DEFLATED)
    checksum = ""
    for path in (exe, notices):
        with path.open("rb") as stream:
            checksum += f"{hashlib.file_digest(stream, 'sha256').hexdigest()}  {path.name}\n"
    (DIST / "SHA256SUMS.txt").write_text(checksum, encoding="ascii")
    print(f"{exe.stat().st_size:,} bytes\n{checksum}")


if __name__ == "__main__":
    main()
