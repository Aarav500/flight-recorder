"""The one task of launch rel1: build the tables, then check them against the run files with the separate program."""
import json, platform, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE / "out"


def main():
    OUT.mkdir(exist_ok=True)
    rec = {"python": platform.python_version(), "system": platform.system(), "steps": {}}
    for name in ("build_release", "check_release"):
        r = subprocess.run([sys.executable, "-B", str(HERE / (name + ".py")), str(ROOT), str(OUT / "files")],
                           capture_output=True, text=True, encoding="utf-8")
        print(r.stdout + r.stderr[-1500:], flush=True)
        (OUT / (name + ".txt")).write_text(r.stdout, encoding="utf-8", newline="\n")
        rec["steps"][name] = r.returncode
        if r.returncode:
            break
    rec["state"] = "done" if list(rec["steps"].values()) == [0, 0] else "failed"
    (OUT / "record.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0 if rec["state"] == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
