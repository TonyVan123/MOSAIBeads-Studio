"""Assemble a local AI4P submission from the committed source and real benchmark outputs."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/outputs/stage5"
FORMATS = ("png", "pdf", "xlsx", "csv")
PUBLIC_DIRS = {"src", "tests", "frontend", "benchmarks", "scripts", "assets", "data"}
PUBLIC_FILES = {".gitignore", "LICENSE", "README.md", "THIRD_PARTY_NOTICES.md", "pyproject.toml", "MOSAIBeads.spec"}
BLOCKED = {".git", ".venv", "node_modules", "__pycache__", "outputs", "dist", "build", "homework_final"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "homework_final")
    parser.add_argument("--conversation", type=Path, action="append", default=[],
                        help="Copy an original transcript into the local submission. Repeat for multiple files.")
    args = parser.parse_args()
    output = args.output.resolve()
    if (output == ROOT or output in ROOT.parents
            or (output.is_relative_to(ROOT) and output.relative_to(ROOT).parts[0] in PUBLIC_DIRS)):
        parser.error("Choose a dedicated submission directory.")
    manifest_path = output / "manifest.json"
    if output.exists() and any(output.iterdir()) and not manifest_path.is_file():
        parser.error("The destination already contains unrelated files. Choose a fresh --output.")
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    archive = subprocess.check_output(["git", "archive", "--format=zip", commit], cwd=ROOT)
    if not all((RESULTS / f"chelsea-edited.{ext}").is_file() for ext in FORMATS):
        subprocess.run([sys.executable, str(ROOT / "benchmarks/run_stage5_benchmark.py"), "--api-only"], check=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        with ZipFile(BytesIO(archive)) as source:
            for entry in source.infolist():
                path = Path(entry.filename)
                if entry.is_dir():
                    continue
                if ((path.parts[0] not in PUBLIC_DIRS and path.as_posix() not in PUBLIC_FILES)
                        or BLOCKED.intersection(path.parts) or path.is_absolute() or ".." in path.parts
                        or entry.file_size > 20 * 1024**2):
                    raise ValueError(f"Unexpected file for submission: {path}")
                target = stage / "source" / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read(entry))
        results = stage / "results"
        results.mkdir()
        for ext in FORMATS:
            shutil.copyfile(RESULTS / f"chelsea-edited.{ext}", results / f"chelsea-edited.{ext}")
        conversations = stage / "conversations"
        conversations.mkdir()
        existing = output / "conversations"
        inputs = sorted(existing.iterdir()) if existing.is_dir() else []
        for path in [*inputs, *args.conversation]:
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Expected a regular transcript file: {path.name}")
            destination = conversations / path.name
            if destination.exists() and destination.read_bytes() != path.read_bytes():
                raise ValueError(f"Two transcripts have the same filename: {path.name}")
            shutil.copyfile(path, destination)
        transcript_count = len(list(conversations.iterdir()))
        (stage / "README.md").write_text(
            "# MOSAIBeads · AI4P 期末提交\n\n"
            f"源码版本 `{commit}`。\n\n"
            "- [项目使用、安装与 AI 协作说明](source/README.md)\n"
            "- [定量评测与对比图](source/benchmarks/STAGE5.md)\n"
            "- [真实样图导出的 Excel](results/chelsea-edited.xlsx)、[打印图纸](results/chelsea-edited.pdf)、"
            "[高清 PNG](results/chelsea-edited.png) 和 [豆量清单](results/chelsea-edited.csv)\n\n"
            "Chelsea 原图在 source/assets/samples 中。总表第一个有豆的位置已换色，第二个已清空，"
            "其余三种格式来自重新导入后的图纸。\n\n"
            f"原始对话目录 `conversations/` 当前含 {transcript_count} 个文件。"
            + ("提交前请核对是否覆盖 Antigravity 与 Codex 两段对话。\n" if transcript_count else
               "待补 Antigravity 与 Codex 原始对话。将导出文件放入此目录后，重新运行打包命令即可更新 ZIP。\n"),
            encoding="utf-8",
        )
        contents = sorted(p for p in stage.rglob("*") if p.is_file())
        hashes = {p.relative_to(stage).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in contents}
        # Protect manually edited files and avoid leaving obsolete source in a refreshed directory.
        for name, old_hash in previous.get("files", {}).items():
            if name.startswith("conversations/"):
                continue
            if name not in hashes:
                raise ValueError("Source layout changed. Use a fresh --output to preserve the previous submission.")
            path = output / name
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() not in {old_hash, hashes[name]}:
                raise ValueError(f"Locally edited submission file: {name}. Choose a fresh --output.")
        (stage / "manifest.json").write_text(json.dumps({"commit": commit, "files": hashes},
                                               indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        contents.append(stage / "manifest.json")
        output.mkdir(exist_ok=True)
        (output / "conversations").mkdir(exist_ok=True)
        zipped = stage / "submission.zip"
        with ZipFile(zipped, "w", ZIP_DEFLATED) as bundle:
            bundle.writestr(f"{output.name}/conversations/", "")
            for path in contents:
                rel = path.relative_to(stage)
                bundle.write(path, (Path(output.name) / rel).as_posix())
                target = output / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        zipped.replace(output.with_name(output.name + ".zip"))
    print(f"{output} and {output.name}.zip: {len(contents)} files, {transcript_count} transcript(s)")


if __name__ == "__main__":
    main()
