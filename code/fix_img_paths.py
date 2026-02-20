#!/usr/bin/env python3
"""
Fix Image Paths in JSON Files

Utility script to fix image paths in JSON annotation files by removing
a common prefix. This is useful when dataset paths change or need to be
normalized after download.

Features:
- Recursively processes all JSON files in a directory
- Finds and updates "images" fields containing path lists
- Atomic writes to prevent data corruption
- Dry-run mode to preview changes

Usage:
    # Preview changes without modifying files
    python fix_img_paths.py --root ./medSG/MedSG-Train --dry-run
    
    # Apply changes
    python fix_img_paths.py --root ./medSG/MedSG-Train

The script removes the prefix "MedSG-Bench/MedSG-Train/" from all image paths.
"""

import argparse, json, os, sys, tempfile
from pathlib import Path
from typing import Any, Tuple

PREFIX = "MedSG-Bench/MedSG-Train/"
REPLACEMENT = ""  # empty string

def replace_in_images(node: Any) -> int:
    """Recursively traverse JSON; when key == 'images' and value is list of str, replace prefix."""
    changed = 0
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "images" and isinstance(v, list):
                new_list = []
                for item in v:
                    if isinstance(item, str):
                        new_item = item.replace(PREFIX, REPLACEMENT)
                        if new_item != item:
                            changed += 1
                        new_list.append(new_item)
                    else:
                        new_list.append(item)
                node[k] = new_list
            else:
                changed += replace_in_images(v)
    elif isinstance(node, list):
        for i in range(len(node)):
            changed += replace_in_images(node[i])
    return changed

def process_file(path: Path, dry_run: bool) -> Tuple[bool, int]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[skip] {path}: failed to parse JSON ({e})", file=sys.stderr)
        return False, 0

    changes = replace_in_images(data)
    if changes == 0:
        return False, 0

    if dry_run:
        print(f"[dry-run] {path}: {changes} path(s) would change")
        return True, changes

    # Atomic write
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", delete=False, dir=str(path.parent), suffix=".tmp", encoding="utf-8") as f:
            tmp = Path(f.name)
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, path)
        print(f"[fixed] {path}: {changes} path(s) updated")
        return True, changes
    finally:
        if tmp and tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("MedSG-Train"), help="Folder to scan for JSON files")
    ap.add_argument("--dry-run", action="store_true", help="Show what would change without writing")
    args = ap.parse_args()

    if not args.root.exists():
        print(f"Error: root folder not found: {args.root}", file=sys.stderr)
        sys.exit(1)

    files = sorted(args.root.rglob("*.json"))
    if not files:
        print("No JSON files found.")
        return

    total_changed_files = 0
    total_replacements = 0
    for fp in files:
        changed, n = process_file(fp, args.dry_run)
        if changed:
            total_changed_files += 1
            total_replacements += n

    mode = "dry-run" if args.dry_run else "write"
    print(f"\nDone ({mode}). Files scanned: {len(files)} | Files changed: {total_changed_files} | Replacements: {total_replacements}")

if __name__ == "__main__":
    main()
