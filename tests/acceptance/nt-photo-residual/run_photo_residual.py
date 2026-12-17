"""Entry point for the nt-photo-residual acceptance suite."""

import argparse
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    args, rest = parser.parse_known_args()
    script = args.repo_root / "tests/acceptance/run_checks.py"
    command = [sys.executable, str(script), "nt-photo-residual"]
    sys.exit(subprocess.call([*command, "--repo-root", str(args.repo_root), *rest]))
