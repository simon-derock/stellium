# Fails when a secret could leave this machine: any value from .env that looks like a key,
# token or password, or anything shaped like a Google API key, found in a file git tracks, a file
# git would add, or the built site. It names the variable and the file, never the value.
# Usage: uv run python scripts/scan_secrets.py
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHAPES = {
    "Google API key": re.compile(rb"AIza[0-9A-Za-z_-]{35}"),
    "Google Cloud API key": re.compile(rb"AQ\.[0-9A-Za-z_-]{40,}"),
}
_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|COHERE|^CH_", re.IGNORECASE)
_MAX_BYTES = 64 * 1024 * 1024


def env_secrets(path: Path) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"\s*(?:export\s+)?([A-Za-z0-9_]+)\s*=\s*(.*)", line)
        if not match:
            continue
        name, value = match.group(1), match.group(2).strip().strip("'\"")
        if _SECRET_NAME.search(name) and len(value) >= 8 and " " not in value:
            found[name] = value.encode()
    return found


def candidate_files() -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.split(b"\0")
    files = [ROOT / name.decode() for name in listed if name]
    dist = ROOT / "web" / "dist"
    if dist.is_dir():
        files += [path for path in dist.rglob("*") if path.is_file()]
    return [path for path in files if path.is_file() and path.stat().st_size <= _MAX_BYTES]


def main() -> int:
    secrets = env_secrets(ROOT / ".env")
    problems: list[str] = []
    for path in candidate_files():
        data = path.read_bytes()
        where = path.relative_to(ROOT)
        problems += [f"{where}: the value of {name}" for name, v in secrets.items() if v in data]
        problems += [f"{where}: a {shape}" for shape, rx in SHAPES.items() if rx.search(data)]
    for problem in problems:
        print(f"SECRET  {problem}")
    print(f"scanned for {len(secrets)} .env secrets and {len(SHAPES)} key shapes")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
