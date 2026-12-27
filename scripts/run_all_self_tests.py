#!/usr/bin/env python3
"""Run built-in self-test across all skills in skills/*/scripts/*.py."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = ROOT / "skills"

def main() -> int:
    scripts = sorted(SKILLS_DIR.glob("*/scripts/*.py"))
    if not scripts:
        print("No skill scripts found.")
        return 1

    passed = 0
    failed = []
    print(f"Running {len(scripts)} script self-tests across {len({s.parent.parent.name for s in scripts})} skills...\n")

    for script in scripts:
        skill_name = f"{script.parent.parent.name}/{script.stem}"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(script), "self-test"],
            capture_output=True,
            text=True,
        )
        dt = time.perf_counter() - t0
        ok = proc.returncode == 0 and "SELF-TEST PASSED" in (proc.stdout + proc.stderr)
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {skill_name:<30} ({dt:.2f}s)")
        if ok:
            passed += 1
        else:
            failed.append((skill_name, proc.returncode, proc.stderr[-300:] or proc.stdout[-300:]))

    print(f"\nSummary: {passed}/{len(scripts)} passed.")
    if failed:
        for name, code, err in failed:
            print(f"--- FAILED: {name} (exit {code}) ---\n{err}")
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
