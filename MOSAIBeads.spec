"""Build from the checkout after npm ci and npm run build in frontend/."""

import sys
import tomllib
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path
from packaging.requirements import Requirement

root = Path(SPECPATH)
if not (root / "frontend/dist/index.html").is_file():
    raise SystemExit("Build frontend/dist with npm run build first.")

resources = [(str(root / path), path) for path in (
    "frontend/dist", "assets/samples", "assets/parser", "data/palettes", "data/models"
)]
resources += [(str(root / name), ".") for name in ("LICENSE", "THIRD_PARTY_NOTICES.md")]
for package in ("react", "react-dom", "scheduler", "lucide-react"):
    resources += [(str(root / "frontend/node_modules" / package / "LICENSE"), f"licenses/{package}")]
python_license = next((Path(sys.base_prefix) / name for name in ("LICENSE.txt", "LICENSE_PYTHON.txt")
                       if (Path(sys.base_prefix) / name).is_file()), None)
if python_license is None:
    raise SystemExit("The build interpreter must include the Python license.")
resources.append((str(python_license), "licenses/python"))
cv2_dir = Path(find_spec("cv2").origin).parent
resources += [(str(file), "licenses/opencv") for file in cv2_dir.glob("LICENSE*.txt")]
project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
pending = [Requirement(item).name for item in project["dependencies"]] + ["pyinstaller"]
visited = set()
while pending:
    name = pending.pop()
    if name.lower() in visited:
        continue
    visited.add(name.lower())
    package = distribution(name)
    for raw in package.requires or ():
        req = Requirement(raw)
        if req.marker is None or req.marker.evaluate({"extra": ""}):
            pending.append(req.name)
    for file in package.files or ():
        # Keep wheel copyright and bundled-library notices with their original text.
        if (".dist-info" in str(file) and any(word in file.name.lower()
                for word in ("license", "copying", "notice"))):
            source = Path(package.locate_file(file))
            if source.is_file():
                resources.append((str(source), f"licenses/{file.parent.as_posix()}"))

analysis = Analysis(
    [str(root / "scripts/portable_entry.py")], pathex=[str(root / "src")],
    datas=resources, hiddenimports=["python_multipart.multipart", "multipart.multipart"],
    excludes=["torch", "torchvision", "transformers", "open_clip", "lpips", "rembg",
              "onnxruntime", "pytest", "matplotlib", "pandas", "IPython", "tkinter"],
)
# OpenCV's large FFmpeg video plug-in is unused by still-image conversion.
analysis.binaries = [item for item in analysis.binaries if "opencv_videoio_ffmpeg" not in item[0].lower()]
analysis.datas = [item for item in analysis.datas if "opencv_videoio_ffmpeg" not in item[0].lower()]
exe = EXE(PYZ(analysis.pure), analysis.scripts, analysis.binaries, analysis.datas,
          [], name="MOSAIBeads", console=True, upx=False)
