"""Which versions the version 2 TRL adapter was tried with, and whether this computer has the same ones.

    python -m flightrecorder.adapters.versions

It prints both lists. The exit code is 0 if they agree and the adapter is the file that was tried, and 1 if not. It
imports none of the packages, so it works without them. README.md beside this file explains the rest.
"""
from __future__ import annotations

import hashlib
import sys
from importlib import metadata
from pathlib import Path

# Last tried inside a real trainer on 2026-12-31. experiments/live_trl_v2/README.md has that run and the earlier ones.
TESTED = {"trl": "1.14.2", "transformers": "5.19.0", "accelerate": "1.15.0", "torch": "2.11.0", "datasets": "5.1.0",
          "numpy": "2.5.3"}
ADAPTER = Path(__file__).with_name("trl_v2.py")
ADAPTER_SHA256 = "226dd7e98475dc0b4ad993007c4db2d7592687abf727120929047742708b7f62"       # with LF line endings


def adapter_is_the_tested_one(path: Path = ADAPTER) -> bool:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == ADAPTER_SHA256


def installed() -> dict[str, str]:
    found = {}
    for name in TESTED:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return found


def compare(found: dict[str, str]) -> list[tuple[str, str, str, str]]:
    """(package, version tried, version here, "same", "OTHER" or "MISSING"). A build like 2.11.0+cpu is the same."""
    rows = []
    for name, tested in TESTED.items():
        here = found.get(name)
        word = "MISSING" if here is None else "same" if here.split("+")[0] == tested else "OTHER"
        rows.append((name, tested, here or "-", word))
    return rows


def main() -> int:
    rows, same_file = compare(installed()), adapter_is_the_tested_one()
    print("%-14s %-10s %-14s" % ("package", "tried", "here"))
    for row in rows:
        print("%-14s %-10s %-14s %s" % row)
    print("trl_v2.py is the file that was tried" if same_file else "trl_v2.py has CHANGED since it was tried")
    if same_file and all(r[3] == "same" for r in rows):
        return 0
    print("Not tried with these versions or this file. experiments/live_trl_v2/run_all.py --any-version tries it.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
