"""End-to-end delivery verification for the X-Plane OBJ importer.

Runs, in order:
  1. Parser unit tests (current Python interpreter).
  2. Blender integration tests (synthetic OBJ8 files + generated textures).
  3. Real X-Plane 11 model imports.
  4. Build (optional) and static verification of the two release ZIPs.
  5. Clean-profile install + real import with the legacy ZIP (Blender 4.1).
  6. If --blender42 is given: manifest validation, clean-profile install of
     the extension ZIP, integration tests and a real import on Blender 4.2+.

Example:
  python tools/verify_delivery.py ^
      --blender41 "C:\\Program Files (x86)\\Steam\\steamapps\\common\\Blender\\blender.exe" ^
      --blender42 "D:\\DevTools\\Blender\\blender-4.2.23-windows-x64\\blender.exe" --rebuild

Requires X-Plane 11 under XP_AIRCRAFT_ROOT (default path below) for steps 3, 5, 6.
Exit code 0 only if every executed step passes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIPS = os.path.join(ROOT, "Zips")
REPORT = os.path.join(ROOT, "sample_output", "delivery_report.json")
DEFAULT_XP = r"D:\SteamLibrary\steamapps\common\X-Plane 11\Aircraft\Laminar Research"
SAMPLE_REL = r"Cessna 172SP\objects\fuselage.obj"

sys.path.insert(0, ROOT)
from tools.build_zips import read_version  # noqa: E402


def run(cmd, *, env=None, check=True, timeout=1800):
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, env=full_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", timeout=timeout)
    output = proc.stdout or ""
    ok = proc.returncode == 0
    return {"cmd": cmd, "ok": ok, "seconds": round(time.time() - t0, 2), "output": output}


def tail(text, patterns, limit=14):
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    picked = [ln for ln in lines if any(re.search(p, ln) for p in patterns)]
    return "\n".join(picked[:limit] if picked else lines[-limit:])


def run_logged(results, name, cmd, *, env=None, patterns=None, timeout=1800):
    res = run(cmd, env=env, timeout=timeout)
    print(("PASS " if res["ok"] else "FAIL ") + name + f" ({res['seconds']} s)")
    summary = tail(res["output"], patterns or [r"^(PASS|FAIL|OK|====|Ran |OK$|FAILED|  FAILED|INSTALL-CHECK|Validation|.*Error)"])
    if summary:
        print("\n".join("    " + ln for ln in summary.splitlines()))
    res["name"] = name
    res.pop("cmd", None)
    # Keep output bounded in the JSON report.
    res["output_tail"] = "\n".join(res.pop("output").splitlines()[-60:])
    results[name] = res
    return res


def verify_zip_static(path, prefix, version):
    problems = []
    with zipfile.ZipFile(path) as zf:
        bad = zf.testzip()
        if bad:
            problems.append(f"corrupt entry {bad}")
        names = zf.namelist()
        if any("__pycache__" in n or n.endswith(".pyc") for n in names):
            problems.append("contains python caches")
        if prefix:
            if any(not n.startswith(prefix) for n in names):
                problems.append(f"all entries must be inside {prefix}")
        else:
            if "blender_manifest.toml" not in names:
                problems.append("manifest missing at archive root")
        for n in names:
            data = zf.read(n)
            if not data:
                problems.append(f"empty file {n}")
            if n.endswith(".py"):
                try:
                    compile(data.decode("utf-8"), n, "exec")
                except SyntaxError as exc:
                    problems.append(f"syntax error in {n}: {exc}")
        if "blender_manifest.toml" in " ".join(names):
            manifest_name = next(n for n in names if n.endswith("blender_manifest.toml"))
            manifest = zf.read(manifest_name).decode("utf-8")
            if f'version = "{version}"' not in manifest:
                problems.append("manifest version mismatch")
            if 'id = "xplane_obj_importer"' not in manifest:
                problems.append("manifest id mismatch")
        init_name = next((n for n in names if n.endswith("__init__.py") and n.count("/") <= (1 if prefix else 0)), None)
        if init_name is None:
            problems.append("__init__.py not found at package root")
        else:
            init = zf.read(init_name).decode("utf-8")
            if f'"version": ({", ".join(version.split("."))})' not in init:
                problems.append("bl_info version mismatch")
            if not any(n.endswith("/compat.py") or n == "compat.py" for n in names):
                problems.append("compat.py missing")
            if '"blender": (3, 6, 0)' not in init:
                problems.append("bl_info blender minimum changed unexpectedly")
    return names, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blender41", required=True, help="Blender 4.1 executable")
    ap.add_argument("--blender42", default="", help="optional Blender 4.2+ executable")
    ap.add_argument("--xp-root", default=os.environ.get("XP_AIRCRAFT_ROOT", DEFAULT_XP))
    ap.add_argument("--rebuild", action="store_true", help="rebuild ZIPs even if they already exist")
    ap.add_argument("--skip-real", action="store_true", help="skip steps that need X-Plane files")
    ap.add_argument("--skip-41", action="store_true", help="do not run the Blender 4.1 checks")
    ap.add_argument("--output-dir", help="directory for delivery_report.json")
    args = ap.parse_args()
    report_path = os.path.join(args.output_dir, "delivery_report.json") if args.output_dir else REPORT

    version = read_version()
    legacy_zip = os.path.join(ZIPS, f"xplane-obj-importer-{version}-blender41-legacy.zip")
    extension_zip = os.path.join(ZIPS, f"xplane-obj-importer-{version}-blender42plus-extension.zip")
    sample_obj = os.path.join(args.xp_root, SAMPLE_REL)
    results = {}
    tmp_root = os.path.join(tempfile.gettempdir(), "opencode", "xp_delivery_check")
    os.makedirs(tmp_root, exist_ok=True)

    # ---- 1. parser unit tests -------------------------------------------
    run_logged(results, "parser unit tests",
               [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_parser.py"],
               patterns=[r"^(Ran |OK|FAILED|FAIL:|ERROR:)"])

    # ---- 2/3. Blender 4.1 test suites ------------------------------------
    if not args.skip_41 and os.path.isfile(args.blender41):
        run_logged(results, "Blender 4.1 integration tests",
                   [args.blender41, "--background", "--factory-startup", "--python-exit-code", "1", "--python", "tests/test_blender_import.py"],
                   patterns=[r"^(PASS|FAIL|====|  FAILED)"])
        if not args.skip_real:
            run_logged(results, "Blender 4.1 real X-Plane 11 models",
                       [args.blender41, "--background", "--factory-startup", "--python-exit-code", "1", "--python", "tests/real_models_blender.py"],
                       env={"XP_AIRCRAFT_ROOT": args.xp_root},
                       patterns=[r"^(OK|FAIL|SKIP|====|  FAILED)"], timeout=1800)

    # ---- 4. ZIPs -----------------------------------------------------------
    build_ok = None
    if args.rebuild or not (os.path.isfile(legacy_zip) and os.path.isfile(extension_zip)):
        cmd = [sys.executable, "tools/build_zips.py"] + (["--replace"] if args.rebuild else [])
        build_res = run(cmd)
        build_ok = build_res["ok"]
        print(("PASS " if build_ok else "FAIL ") + "build ZIPs")
        if not build_ok:
            print(build_res["output"][-2000:])
        results["build ZIPs"] = {"ok": build_ok, "output_tail": "\n".join(build_res["output"].splitlines()[-30:])}

    zip_report = {}
    for label, path, prefix in (("legacy", legacy_zip, "xplane_obj_importer/"), ("extension", extension_zip, "")):
        if not os.path.isfile(path):
            zip_report[label] = {"ok": False, "problems": ["file missing"], "path": path}
            continue
        names, problems = verify_zip_static(path, prefix, version)
        zip_report[label] = {
            "ok": not problems, "path": path, "bytes": os.path.getsize(path), "entries": names, "problems": problems,
        }
        print(("PASS " if not problems else "FAIL ") + f"{label} ZIP static check: " + ", ".join(names) +
              ("" if not problems else " -> " + "; ".join(problems)))
    results["zip_static"] = {"ok": all(v["ok"] for v in zip_report.values()), "archives": zip_report}

    # ---- 5. legacy install on 4.1 in a clean profile ------------------------
    if not args.skip_41 and os.path.isfile(args.blender41) and os.path.isfile(legacy_zip) and os.path.isfile(sample_obj):
        prof = os.path.join(tmp_root, "bl41_profile")
        shutil.rmtree(prof, ignore_errors=True)
        os.makedirs(os.path.join(prof, "config"), exist_ok=True)
        os.makedirs(os.path.join(prof, "scripts"), exist_ok=True)
        run_logged(results, "Blender 4.1 clean-profile legacy install + import",
                   [args.blender41, "--background", "--factory-startup", "--python-exit-code", "1", "--python", "tests/test_install.py",
                    "--", "legacy", legacy_zip, sample_obj],
                   env={"BLENDER_USER_CONFIG": os.path.join(prof, "config"),
                        "BLENDER_USER_SCRIPTS": os.path.join(prof, "scripts")},
                   patterns=[r"^(INSTALL-CHECK|  imported|Error|Traceback)"])

    # ---- 6. Blender 4.2+ extension checks -----------------------------------
    if args.blender42:
        b42 = args.blender42
        if not os.path.isfile(b42):
            results["Blender 4.2 extension runs"] = {"ok": False, "output_tail": "executable not found: " + b42}
            print("FAIL Blender 4.2 executable not found:", b42)
        else:
            res42 = run([b42, "--version"])
            ver_line = next((ln for ln in res42["output"].splitlines() if ln.startswith("Blender ")), "?")
            results["blender42_version"] = ver_line
            print("INFO", ver_line)
            # 6a. manifest validation via the extension CLI
            run_logged(results, "Blender 4.2 extension validate",
                       [b42, "--command", "extension", "validate", extension_zip],
                       patterns=[r"."], timeout=300)
            # 6b. integration tests directly on 4.2
            run_logged(results, "Blender 4.2 integration tests",
                       [b42, "--background", "--factory-startup", "--python-exit-code", "1", "--python", "tests/test_blender_import.py"],
                       patterns=[r"^(PASS|FAIL|====|  FAILED)"])
            # 6c. clean-profile extension install + real import
            if os.path.isfile(sample_obj):
                resdir = os.path.join(tmp_root, "bl42_resources")
                shutil.rmtree(resdir, ignore_errors=True)
                os.makedirs(resdir, exist_ok=True)
                env42 = {"BLENDER_USER_RESOURCES": resdir}
                for kind in ("CONFIG", "SCRIPTS", "EXTENSIONS", "DATAFILES"):
                    subdir = os.path.join(resdir, kind.lower())
                    os.makedirs(subdir, exist_ok=True)
                    env42["BLENDER_USER_" + kind] = subdir
                inst = run_logged(results, "Blender 4.2 extension install-file",
                                  [b42, "--command", "extension", "install-file", "-r", "user_default", "-e", extension_zip],
                                  env=env42, patterns=[r"."], timeout=300)
                if inst["ok"]:
                    run_logged(results, "Blender 4.2 clean-profile extension import",
                               [b42, "--background", "--factory-startup", "--python-exit-code", "1", "--python", "tests/test_install.py",
                                "--", "extension", extension_zip, sample_obj,
                                "bl_ext.user_default.xplane_obj_importer"],
                               env=env42, patterns=[r"^(INSTALL-CHECK|  imported|WARNING: extension|Error|Traceback)"])
                    if not args.skip_real:
                        run_logged(results, "Blender 4.2 real X-Plane 11 models",
                                   [b42, "--background", "--factory-startup", "--python-exit-code", "1", "--python", "tests/real_models_blender.py"],
                                   env=env42, patterns=[r"^(OK|FAIL|SKIP|====|  FAILED)"], timeout=1800)

    failed = [name for name, res in results.items() if isinstance(res, dict) and res.get("ok") is False]
    report = {
        "version": version,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "blender41": args.blender41,
        "blender42": args.blender42,
        "xp_root": args.xp_root,
        "failed": failed,
        "results": results,
    }
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print("\n==== Delivery verification: %d checks, %d failed -> %s ====" % (
        sum(1 for v in results.values() if isinstance(v, dict) and "ok" in v), len(failed), report_path))
    for name in failed:
        print("  FAILED:", name)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
