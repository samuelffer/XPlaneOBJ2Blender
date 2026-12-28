"""Build the release ZIP files for the X-Plane OBJ importer.

Outputs (under Zips/):
  xplane-obj-importer-<version>-blender41-legacy.zip
      Legacy add-on layout: one top-level folder ``xplane_obj_importer/`` that
      is installed with Edit > Preferences > Add-ons > Install from Disk
      (Blender 4.1, and 4.2+ with legacy add-ons enabled).
  xplane-obj-importer-<version>-blender42plus-extension.zip
      Extension layout: ``blender_manifest.toml`` at the archive root,
      installed with Get Extensions > Install from Disk (Blender 4.2+).

Usage:
  python tools/build_zips.py            # fail if the ZIP already exists
  python tools/build_zips.py --replace  # developer rebuild before publishing

The script never overwrites an existing ZIP silently: with the same version
number the default is to fail.  Bump VERSION in xplane_obj_importer/__init__.py
(and blender_manifest.toml) for a new release.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDON_DIR = os.path.join(ROOT, "xplane_obj_importer")
ZIPS_DIR = os.path.join(ROOT, "Zips")

LEGACY_FILES = ["__init__.py", "parser.py", "blender_import.py", "compat.py", "controller.py", "vrconfig.py", "xplane_patch_xp2b.py", "README.md", "CHANGELOG.md", "LICENSE"]
EXTENSION_FILES = ["blender_manifest.toml", "__init__.py", "parser.py", "blender_import.py", "compat.py", "controller.py", "vrconfig.py", "xplane_patch_xp2b.py", "README.md", "CHANGELOG.md", "LICENSE"]
# Documentation lives at the repository root and is copied into the archives.
ROOT_DOCS = {"README.md", "CHANGELOG.md", "LICENSE"}


def source_for(name: str) -> str:
    base = ROOT if name in ROOT_DOCS else ADDON_DIR
    return os.path.join(base, name)

# Fixed timestamp so rebuilding the same sources yields an identical archive.
FIXED_DATE_TIME = (2026, 1, 1, 0, 0, 0)


def read_version() -> str:
    init_path = os.path.join(ADDON_DIR, "__init__.py")
    with open(init_path, encoding="utf-8") as handle:
        text = handle.read()
    match = re.search(r'"version"\s*:\s*\((\d+),\s*(\d+),\s*(\d+)\)', text)
    if not match:
        raise SystemExit("Could not find bl_info version tuple in __init__.py")
    return ".".join(match.groups())


def check_manifest(version: str) -> None:
    manifest_path = os.path.join(ADDON_DIR, "blender_manifest.toml")
    with open(manifest_path, encoding="utf-8") as handle:
        text = handle.read()
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    if not match or match.group(1) != version:
        raise SystemExit(
            f"Version mismatch: __init__.py has {version}, blender_manifest.toml has "
            f"{match.group(1) if match else 'missing'}"
        )
    if 'schema_version = "1.0.0"' not in text:
        raise SystemExit("blender_manifest.toml is missing schema_version 1.0.0")


def add_file(zf: zipfile.ZipFile, arcname: str, source: str) -> None:
    info = zipfile.ZipInfo(arcname, date_time=FIXED_DATE_TIME)
    info.create_system = 3  # Stable ZIP metadata on Windows and Linux.
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    with open(source, "rb") as handle:
        data = handle.read()
    zf.writestr(info, data)


def build_zip(out_path: str, prefix: str, files: list[str]) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in files:
            source = source_for(name)
            if not os.path.isfile(source):
                raise SystemExit(f"Missing source file: {source}")
            add_file(zf, prefix + name, source)
    verify_zip(out_path, prefix, files)


def verify_zip(path: str, prefix: str, files: list[str]) -> None:
    expected = sorted(prefix + name for name in files)
    with zipfile.ZipFile(path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise SystemExit(f"{path}: corrupted entry {bad}")
        names = sorted(zf.namelist())
        if names != expected:
            raise SystemExit(f"{path}: unexpected content\n  got {names}\n  expected {expected}")
        for name in expected:
            arc = zf.read(name)
            if not arc:
                raise SystemExit(f"{path}: empty entry {name}")
            if name.endswith(".py"):
                compile(arc.decode("utf-8"), name, "exec")
        if "__pycache__" in " ".join(names) or ".pyc" in " ".join(names):
            raise SystemExit(f"{path}: bytecode caches must not be packaged")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replace", action="store_true", help="overwrite ZIPs that already exist for this version")
    parser.add_argument("--out-dir", default=ZIPS_DIR, help="output folder (default: Zips/)")
    parser.add_argument("--legacy-only", action="store_true", help="Build only for Blender 3.6 to 4.1")
    args = parser.parse_args()

    version = read_version()
    if not args.legacy_only:
        check_manifest(version)

    targets = [
        (
            os.path.join(args.out_dir, f"xplane-obj-importer-{version}-blender41-legacy.zip"),
            "xplane_obj_importer/",
            LEGACY_FILES,
        ),
        (
            os.path.join(args.out_dir, f"xplane-obj-importer-{version}-blender42plus-extension.zip"),
            "",
            EXTENSION_FILES,
        ),
    ]

    if args.legacy_only:
        targets = targets[:1]
    existing = [path for path, _, _ in targets if os.path.exists(path)]
    if existing and not args.replace:
        for path in existing:
            print("Refusing to overwrite existing release archive:", path, file=sys.stderr)
        print("Bump the version or pass --replace for a local pre-release rebuild.", file=sys.stderr)
        return 2
    if existing:
        for path in existing:
            os.remove(path)

    for path, prefix, files in targets:
        build_zip(path, prefix, files)
        print(f"Built {os.path.relpath(path, ROOT)} ({os.path.getsize(path)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
