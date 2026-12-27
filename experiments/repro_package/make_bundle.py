"""Collects the package into one zip file, with a hash for every file in it.

    python make_bundle.py            writes out/fr_repro_147.zip

It stops if a file holds a home folder, an e-mail address, a cloud account, a machine id or an access key. It also
stops if the tables aren't the ones INVENTORY.md names or the frozen plan's hash has changed. Making the zip isn't
publishing it.
"""
import hashlib
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
OWN = ["README.md", "RULE.md", "INVENTORY.md", "requirements.in", "requirements.txt", "event_rule.py", "replay_a.py",
       "replay_b.py", "replay_alarm.py", "worked_example.py", "compare.py", "expected.json", "make_tables.py",
       "check_tables.py", "make_expected.py", "tests/test_repro_package.py"]
OTHERS = {"tables/LICENSE.txt": "repro_package/tables_license.txt",
          "alarm_rows.csv": "alarm_replay/out/replication/rows.csv",
          "alarm_rows_j5.csv": "alarm_replay/out/j5/rows.csv",
          "specs/study_147_plan.md": "e1b_replication/PRESPEC.md",
          "specs/study_147_plan.sha256": "e1b_replication/PRESPEC.sha256",
          "specs/study_147_deviations.md": "e1b_replication/DEVIATIONS.md",
          "specs/alarm_replay_plan.md": "alarm_replay/PRESPEC.md"}
PLAN = "5d015f0038173725960c8feb3d1bf61e82df312a70a503a4d0a384fdd88bf2bb"
PRIVATE = {
    "home folder": r"[A-Za-z]:[\\/]+Users[\\/]+\w|/(home|Users)/\w|/c/" + "Users/",
    "e-mail address": r"[\w.+-]+@[\w-]+\.[a-z]{2,}",
    "cloud resource name": r"arn:aws",
    "access key": r"\b(AKIA|ASIA)[A-Z0-9]{16}\b|\bhf_[A-Za-z0-9]{30,}|\bgh[pousr]_[A-Za-z0-9]{30,}|\bsk-[\w-]{20,}",
    "machine id": r"\bi-[0-9a-f]{17}\b",
    "private key": r"BEGIN [A-Z ]*PRIVATE KEY",
}


def private_text(text):
    """The kinds of private text found, by name. Never the text itself."""
    return [k for k, rx in PRIVATE.items() if re.search(rx, text)]


def bundle(tables, target, check_counts=True):
    files = {n: HERE / n for n in OWN}
    files.update({n: EXPERIMENTS / p for n, p in OTHERS.items()})
    files.update({"tables/" + n: Path(tables) / n for n in ("runs.csv", "steps.csv")})
    body = {}
    for name, path in files.items():
        if not path.is_file():
            sys.exit("STOP: missing " + name)
        body[name] = path.read_bytes().replace(b"\r\n", b"\n")
        found = private_text(body[name].decode("utf-8"))
        if found:
            sys.exit("STOP: %s holds a %s" % (name, " and a ".join(found)))
    sha = {n: hashlib.sha256(b).hexdigest() for n, b in body.items()}
    if sha["specs/study_147_plan.md"] != PLAN:
        sys.exit("STOP: the frozen plan's hash has changed")
    if check_counts:
        listed = (HERE / "INVENTORY.md").read_text(encoding="ascii")
        for n in ("tables/runs.csv", "tables/steps.csv"):
            if sha[n] not in listed:
                sys.exit("STOP: %s isn't the table INVENTORY.md names" % n)
    body["SHA256SUMS"] = "".join("%s  %s\n" % (sha[n], n) for n in sorted(sha)).encode("ascii")
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for n in sorted(body):
            info = zipfile.ZipInfo(n, date_time=(2026, 12, 25, 0, 0, 0))      # the same bytes every time
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, body[n])
    return target


if __name__ == "__main__":
    t = bundle(HERE / "out" / "tables", HERE / "out" / "fr_repro_147.zip")
    print(t.name, t.stat().st_size, "bytes", hashlib.sha256(t.read_bytes()).hexdigest())
