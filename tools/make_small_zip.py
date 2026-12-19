"""Shrink a PlantVillage zip into several small zips that are easy to share.
Reads the zip directly (no unzipping), skips repeated images, resizes every image.

Usage: python make_small_zip.py PATH_TO_ZIP [--size 96] [--quality 85] [--max-mb 25]
Writes plantdisease_part1.zip, plantdisease_part2.zip, ... in the current folder.
Needs only Pillow.
"""
import argparse
import io
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("source")
parser.add_argument("--size", type=int, default=96, help="side length in pixels")
parser.add_argument("--quality", type=int, default=85, help="JPEG quality")
parser.add_argument("--max-mb", type=float, default=25, help="size limit of each part")
parser.add_argument("--prefix", default="plantdisease_part")
args = parser.parse_args()

limit = args.max_mb * 1e6
taken, seen, skipped, repeated = Counter(), set(), 0, 0
parts, current, used = [], None, 0


def new_part():
    global current, used
    if current:
        current.close()
    parts.append(f"{args.prefix}{len(parts) + 1}.zip")
    current, used = zipfile.ZipFile(parts[-1], "w", zipfile.ZIP_STORED), 0


with zipfile.ZipFile(args.source) as src:
    for info in src.infolist():
        path = PurePosixPath(info.filename)
        if info.is_dir() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or "__MACOSX" in path.parts:
            continue
        key = (path.parent.name, path.stem.lower())
        if key in seen:  # the Kaggle zip holds every image twice
            repeated += 1
            continue
        seen.add(key)
        try:
            with Image.open(io.BytesIO(src.read(info))) as image:
                small = image.convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
            buffer = io.BytesIO()
            small.save(buffer, format="JPEG", quality=args.quality)
        except Exception:
            skipped += 1
            continue
        payload = buffer.getvalue()
        if current is None or used + len(payload) + 200 > limit:
            new_part()
        current.writestr(str(PurePosixPath(path.parent.name) / (path.stem + ".jpg")), payload)
        used += len(payload) + 200
        taken[path.parent.name] += 1
if current:
    current.close()

print(f"{sum(taken.values())} images, {len(taken)} classes; {repeated} repeats skipped, "
      f"{skipped} unreadable skipped")
for name in parts:
    print(f"  {name}: {Path(name).stat().st_size / 1e6:.1f} MB")
for name, count in sorted(taken.items()):
    print(f"  {count:5d}  {name}")
