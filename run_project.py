from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import os

ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mélytanulási projekt: tanítási kísérlet vagy automatikus ellenőrzések futtatása."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="Az automatikus tesztek futtatása újratanítás nélkül.")
    mode.add_argument("--train", action="store_true", help="Az adatok feldolgozása és az összes modell újratanítása (alapértelmezett).")
    args = parser.parse_args()

    if args.test:
        command = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
    else:
        command = [sys.executable, str(ROOT / "src" / "experiment.py")]

    try:
        env = os.environ.copy()
        # Force a non-interactive plotting backend before experiment.py imports
        # Matplotlib. This prevents Tkinter shutdown errors on Windows CLI runs.
        env["MPLBACKEND"] = "Agg"
        env.setdefault("PYTHONUNBUFFERED", "1")
        completed = subprocess.run(command, cwd=ROOT, check=False, env=env)
    except OSError as exc:
        print(f"Nem sikerült elindítani a folyamatot: {exc}", file=sys.stderr)
        return 1
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
