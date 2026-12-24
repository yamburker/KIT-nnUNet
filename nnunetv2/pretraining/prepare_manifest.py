"""Index a curated image directory and remove exact grayscale duplicates."""
import argparse
import hashlib
import json
from pathlib import Path

from .ssl_data import read_gray, safe_path
from .transfer import sha256_file


def prepare(root, out):
    root, out = root.resolve(), out.resolve()
    if not root.is_dir() or out.is_relative_to(root) or root.is_relative_to(out):
        raise ValueError("Use a valid image root and a separate new output folder.")
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    duplicates = 0
    manifest = out / "train.jsonl"
    with manifest.open("x", encoding="utf8") as f:
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
                continue
            rel = p.relative_to(root)
            path = safe_path(root, rel.as_posix())
            digest = sha256_file(path)
            gray = read_gray(path, digest)
            key = hashlib.sha256(f"L:{gray.width}:{gray.height}:".encode() + gray.tobytes()).hexdigest()
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            row = dict(selection="ssl-image-only-v1", path=rel.as_posix(),
                       source=rel.parts[0] if len(rel.parts) > 1 else "images",
                       file_sha256=digest, gray_sha256=key)
            print(json.dumps(row), file=f)
    if not seen:
        raise ValueError("No supported images found.")
    report = dict(selected=len(seen), duplicates=duplicates, manifest_sha256=sha256_file(manifest))
    (out / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    (out / "COMPLETE.txt").write_text("OK", encoding="utf8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.root, args.out)
