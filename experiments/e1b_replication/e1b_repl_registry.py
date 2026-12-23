"""E1b replication registry: the registered launch commits and the spend rule, shared by the launcher and the analysis.

A copy of experiments/e1b_registry.py (E1b's registered bytes, SHA-256 28a1969d...) for the powered E1b replication,
changed only as experiments/PAID_BUILD_1218_CONTRACT.md sections 4.1 and 4.2 say (cited as "contract x.y").
experiments/e1b_replication/diffcheck.py refuses any other change. E1b's docstring, read at 6b73e22, describes the
spend rule and the hours writer, and both are unchanged here.

1. Which commits may jobs be built from? PRESPEC.md is committed before the code (contract 8), so it can't name the
   code commit. freeze_commit() reads experiments/e1b_replication/REGISTERED.json at HEAD (git show HEAD:<path>,
   read-only): {"commit", "date", "prespec_sha256", "riders_prespec_sha256"}. deviation_commits() reads the
   "COMMIT <40 hex> <YYYY-MM-DD> <reason>" rows of DEVIATIONS.md at HEAD, inside ```commit-deviation blocks; each
   reason must hold the author's quoted words, since the replication is registered. pin_deviations() reads the
   "PIN <path> <old> <new> <YYYY-MM-DD> <reason>" rows inside ```pins-deviation blocks (K-judge's form).
   registered_commits() is the freeze commit plus the COMMIT rows, and nothing else.
2. How much has a budget group committed? PRESPEC.md section 12. The groups are 'smoke' (smoke_a, smoke_b, smoke_c)
   and 'primary' (main and main_replace); E1b's J3 group goes. committed() and room() are E1b's. 'smoke_rerun'
   (smoke_b2) isn't in section 12: DEVIATIONS.md adds it after the freeze, with its own approvals.json cell.
3. How are measured hours written? E1b's update_instance_hours(), into runs/e1b_repl/instance_hours.json.

Standard library only.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PREREG = REPO / "experiments" / "e1b_replication" / "PRESPEC.md"
INSTANCE_HOURS = REPO / "runs" / "e1b_repl" / "instance_hours.json"
REGISTERED = REPO / "experiments" / "e1b_replication" / "REGISTERED.json"     # contract 4.2, read at HEAD
DEVIATIONS = REPO / "experiments" / "e1b_replication" / "DEVIATIONS.md"       # contract 4.2, read at HEAD

# g6e only (section 12: "AWS g6e"), every size with one L40S 48 GB, cheapest first. On-demand list USD/h from the AWS
# pricing API, 2026-10-07 (E1's FALLBACK). A spot instance is priced at these too: its price is capped by them.
TYPES = (("g6e.xlarge", 1.861), ("g6e.2xlarge", 2.242), ("g6e.4xlarge", 3.004))
PRICE = dict(TYPES)
# Planning GPU-hours of one run, the figure the ceilings were built from (section 4: "About 1.4 GPU-hours per run";
# experiments/e1b_power.py GPU_H_PER_RUN = 125/90). At g6e.xlarge's price it is section 4's USD 2.58 per run.
PLAN_H = 125 / 90
# PRESPEC.md section 12 rows (contract 4.1): (the row's first cell; ceiling GPU-hours; ceiling USD). smoke_rerun has no
# row there and isn't in the section 12 total: it's DEVIATIONS.md's one added leg, and USD 5 admits exactly one.
CEILINGS = {"smoke": ("Smoke", 10.0, 10.0), "primary": ("Primary", 520.0, 970.0),
            "smoke_rerun": ("Smoke rerun", 5.0, 5.0)}
BUDGET_GROUP = {"smoke_a": "smoke", "smoke_b": "smoke", "smoke_c": "smoke", "main": "primary",
                "main_replace": "primary", "smoke_b2": "smoke_rerun"}               # stage -> group
# Planning hours per launch record: every record is one run (PLAN_H).
PLAN_H_PER_RECORD = {"smoke": PLAN_H, "primary": PLAN_H, "smoke_rerun": PLAN_H}
CAP_USD = 980.0                                                                    # section 12 total
CAP_H = 530.0                                                                      # section 12 total
HOURS_LOCK_WAIT_S = 120.0     # how long update_instance_hours waits for another writer's lock file

_HEX = re.compile(r"\b[0-9a-f]{7,40}\b")


def section(text, num):
    """Lines of '## <num>.' up to the next '## ' heading, or None."""
    lines = text.split("\n")
    start = next((i for i, ln in enumerate(lines) if ln.startswith("## %d." % num)), None)
    if start is None:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return lines[start + 1:end]


def table_rows(lines):
    """Markdown table rows as lists of stripped cells, separator rows dropped."""
    out = []
    for ln in lines or []:
        if ln.strip().startswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                out.append(cells)
    return out


_FENCE = re.compile(r"^[ ]{0,3}```[ \t]*([^\s`]*)[ \t]*$")
_REG_KEYS = ("commit", "date", "prespec_sha256", "riders_prespec_sha256")


def _head_text(path):
    """The text of path (a Path under REPO) as committed at HEAD (git show HEAD:<path>, read-only), or None when HEAD
    has no such file. CRLF is refused, as E1b's _blob refuses it."""
    import subprocess
    rel = Path(path).resolve().relative_to(REPO).as_posix()
    r = subprocess.run(["git", "-C", str(REPO), "show", "HEAD:" + rel], capture_output=True)
    if r.returncode != 0:
        return None
    if b"\r\n" in r.stdout:
        raise ValueError("%s at HEAD has CRLF line endings" % rel)
    return r.stdout.decode("utf-8")


def _valid_date(s):
    try:
        datetime.strptime(s, "%Y-%m-%d")
        return True
    except (TypeError, ValueError):
        return False


def fenced_blocks(text, info):
    """The bodies (lists of lines) of the ``` blocks whose info string is exactly info (K-judge's reader)."""
    blocks, cur, cur_info = [], None, None
    for ln in text.replace("\r\n", "\n").split("\n"):
        m = _FENCE.match(ln)
        if cur is None:
            if m:
                cur, cur_info = [], m.group(1)
            continue
        if m and m.group(1) == "":
            if cur_info == info:
                blocks.append(cur)
            cur, cur_info = None, None
            continue
        cur.append(ln)
    return blocks


def read_registered(text=None):
    """REGISTERED.json (contract 4.2) as a dict, or None while HEAD has none. text: the file's text (tests);
    default: the file at HEAD. A file that isn't exactly {"commit": 40 hex, "date": YYYY-MM-DD, "prespec_sha256":
    64 hex, "riders_prespec_sha256": 64 hex} raises ValueError, so a launcher refuses instead of guessing."""
    text = _head_text(REGISTERED) if text is None else text
    if text is None:
        return None
    d = json.loads(text)
    if not isinstance(d, dict) or sorted(d) != sorted(_REG_KEYS):
        raise ValueError("REGISTERED.json must hold exactly the keys %s" % ", ".join(_REG_KEYS))
    if not (isinstance(d["commit"], str) and re.fullmatch(r"[0-9a-f]{40}", d["commit"])):
        raise ValueError("REGISTERED.json's commit is not a full 40-hex commit id")
    if not (isinstance(d["date"], str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d["date"]) and _valid_date(d["date"])):
        raise ValueError("REGISTERED.json's date is not YYYY-MM-DD")
    for k in ("prespec_sha256", "riders_prespec_sha256"):
        if not (isinstance(d[k], str) and re.fullmatch(r"[0-9a-f]{64}", d[k])):
            raise ValueError("REGISTERED.json's %s is not a 64-hex SHA-256" % k)
    return d


def freeze_commit(text=None):
    """The freeze commit named by REGISTERED.json at HEAD, or None before the main session writes it."""
    d = read_registered(text)
    return d["commit"] if d else None


def _rows(text, word, info, pattern):
    """The rows of DEVIATIONS.md that start with word, all inside ```info blocks. A row outside its block, or one
    that does not match pattern, raises ValueError (a misplaced row is never ignored)."""
    rows = [ln.strip() for blk in fenced_blocks(text, info) for ln in blk if ln.strip()]
    if any(not r.startswith(word + " ") for r in rows):
        raise ValueError("a ```%s block in DEVIATIONS.md holds a line that is not a %s row" % (info, word))
    every = sum(1 for ln in text.replace("\r\n", "\n").split("\n") if ln.strip().startswith(word + " "))
    if every != len(rows):
        raise ValueError("DEVIATIONS.md holds a %s row outside a ```%s block" % (word, info))
    out = []
    for ln in rows:
        m = re.fullmatch(pattern, ln)
        if not m or not _valid_date(m.group("date")):
            raise ValueError("malformed %s row in DEVIATIONS.md: %r" % (word, ln[:100]))
        out.append(m)
    return out


def deviation_commits(text=None):
    """Commit ids of the COMMIT rows of DEVIATIONS.md at HEAD (contract 4.2), in file order. text: the file's text
    (tests). A row is "COMMIT <40 hex> <YYYY-MM-DD> <reason>" inside a ```commit-deviation block, and its reason
    must hold the author's words in double quotes."""
    text = _head_text(DEVIATIONS) if text is None else text
    if not text:
        return []
    ms = _rows(text, "COMMIT", "commit-deviation",
               r'COMMIT (?P<commit>[0-9a-f]{40}) (?P<date>\d{4}-\d{2}-\d{2}) (?P<why>\S.*)')
    for m in ms:
        if not re.search(r'"[^"]*\w[^"]*"', m.group("why")):
            raise ValueError("COMMIT row %s holds no quoted words of the author" % m.group("commit")[:12])
    return [m.group("commit") for m in ms]


def pin_deviations(text=None):
    """[(path, old, new, date, reason)] of the PIN rows of DEVIATIONS.md at HEAD, in file order: K-judge's
    ```pins-deviation form, "PIN <path> <old 64 hex> <new 64 hex> <YYYY-MM-DD> <reason>"."""
    text = _head_text(DEVIATIONS) if text is None else text
    if not text:
        return []
    ms = _rows(text, "PIN", "pins-deviation",
               r"PIN (?P<path>\S+) (?P<old>[0-9a-f]{64}) (?P<new>[0-9a-f]{64}) (?P<date>\d{4}-\d{2}-\d{2}) (?P<why>\S.*)")
    return [(m.group("path"), m.group("old"), m.group("new"), m.group("date"), m.group("why")) for m in ms]


def registered_commits(registered_text=None, deviations_text=None):
    """The freeze commit and every COMMIT row's commit, full 40-hex ids, and nothing else."""
    fc = freeze_commit(registered_text)
    return ([fc] if fc else []) + deviation_commits(deviations_text)


def commit_registered(commit, tokens):
    """True when the full commit id starts with one of the registered ids (an abbreviated id counts)."""
    return isinstance(commit, str) and bool(re.fullmatch(r"[0-9a-f]{40}", commit)) and \
        any(commit.startswith(t) for t in tokens)


def load_instance_hours(path=INSTANCE_HOURS):
    """{instance_id: {"hours": float, "final": bool}} as the launchers record it; {} when absent. A Windows sharing
    error (a writer replacing the file at that moment) is retried for up to a second."""
    for _ in range(20):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except PermissionError:
            time.sleep(0.05)
        except (OSError, ValueError):
            return {}
    return {}


def _read_hours_strict(path):
    """The hours file as the writer reads it under the lock: {} when absent. A file that cannot be read, or is not a
    JSON object, stops the writer (SystemExit) instead of being replaced by a file without its entries."""
    for _ in range(40):
        try:
            raw = Path(path).read_bytes()
        except FileNotFoundError:
            return {}
        except PermissionError:          # Windows: a reader outside the lock has it open for a moment
            time.sleep(0.05)
            continue
        try:
            d = json.loads(raw.decode("utf-8"))
        except ValueError:
            d = None
        if not isinstance(d, dict):
            raise SystemExit("REFUSE: %s is not a JSON object of instance hours; nothing written (restore it by hand)"
                             % Path(path).name)
        return d
    raise SystemExit("REFUSE: could not read %s; nothing written" % Path(path).name)


def _merge_hours(prev, new):
    """prev with new merged in: no entry of prev is dropped, a final entry is never changed, a final measurement
    replaces a non-final one, and a non-final one never lowers the hours already recorded (a running instance's
    measured hours only grow, so an older measurement written later cannot undo a newer one)."""
    out = dict(prev)
    for iid, v in new.items():
        if v == prev.get(iid):           # unchanged (a writer passes an entry back as it read it)
            continue
        h = v.get("hours") if isinstance(v, dict) else None
        if isinstance(h, bool) or not isinstance(h, (int, float)):
            raise ValueError("measured hours of %s are not {'hours': number, 'final': bool}: %r" % (iid, v))
        v = {"hours": float(h), "final": bool(v.get("final"))}
        old = prev.get(iid)
        if isinstance(old, dict) and old.get("final"):
            continue
        if isinstance(old, dict) and not v["final"]:
            v["hours"] = max(v["hours"], float(old.get("hours") or 0.0))
        out[iid] = v
    return out


def update_instance_hours(update, path=INSTANCE_HOURS, wait_s=HOURS_LOCK_WAIT_S):
    """Merge measured hours into runs/e1b/instance_hours.json, safely when several launcher commands write at once.
    update is {instance_id: {"hours", "final"}}, or a function of the file's current content that returns it (called
    under the lock, so a measurement that depends on the last one sees the latest file). Under an exclusive lock file
    <path>.lock (created with O_EXCL, holding the writer's pid and time, removed at the end) the file is read again,
    merged by _merge_hours and, when that changes it, written to a temporary file in the same folder that os.replace
    moves over the old one, so a reader sees the old file or the new one, never part of one. A lock file still there
    after wait_s stops the writer (a writer was killed while it held it: delete it by hand). -> the whole file."""
    path = Path(path)
    lock = path.with_name(path.name + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except (FileExistsError, PermissionError):   # PermissionError: Windows, while its holder deletes it
            if time.monotonic() - t0 > wait_s:
                try:
                    held = lock.read_text(encoding="ascii", errors="replace").strip()
                except OSError:
                    held = "unreadable"
                raise SystemExit("REFUSE: %s exists (%s) and was not released within %d s: another launcher is "
                                 "writing the instance hours, or one was killed while it did. If no launcher is "
                                 "running, delete the file and run this again; nothing written"
                                 % (lock.name, held or "empty", wait_s))
            time.sleep(0.02)
    try:
        os.write(fd, ("pid %d, since %s\n" % (os.getpid(), datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"))).encode("ascii"))
        os.close(fd)
        fd = None
        prev = _read_hours_strict(path)
        out = _merge_hours(prev, update(dict(prev)) if callable(update) else update)
        if out != prev:
            tfd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
            with os.fdopen(tfd, "w", encoding="ascii", newline="\n") as f:
                f.write(json.dumps({k: out[k] for k in sorted(out)}, indent=1) + "\n")
            for i in range(100):
                try:
                    os.replace(tmp, path)
                    break
                except PermissionError:          # Windows: a reader outside the lock has the file open
                    if i == 99:
                        os.unlink(tmp)
                        raise
                    time.sleep(0.05)
        return out
    finally:
        if fd is not None:
            os.close(fd)
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def committed(records, group, hours=None):
    """(USD, GPU-hours) committed in a budget group ('pilot', 'primary' or 'j3'). One entry per launched instance:
    the larger of its records x PLAN_H_PER_RECORD[group] (runs x PLAN_H; J3_PLAN_H for a J3 instance) and its
    measured hours, at its type's list price (an unknown type at the dearest)."""
    if group not in CEILINGS:
        raise ValueError("unknown budget group %r (one of %s)" % (group, ", ".join(CEILINGS)))
    hours = load_instance_hours() if hours is None else hours
    per = {}
    for r in records:
        if r.get("instance_id") and BUDGET_GROUP.get(r.get("stage")) == group:
            per.setdefault(r["instance_id"], []).append(r)
    usd = gpu_h = 0.0
    for iid, v in per.items():
        h = max(len(v) * PLAN_H_PER_RECORD[group], float((hours.get(iid) or {}).get("hours") or 0.0))
        usd += h * PRICE.get(v[0].get("instance_type"), max(PRICE.values()))
        gpu_h += h
    return usd, gpu_h


def room(records, group, hours=None):
    """(USD, GPU-hours) left under the group's section 12 ceiling."""
    usd, gpu_h = committed(records, group, hours)
    _, ceil_h, ceil_usd = CEILINGS[group]
    return ceil_usd - usd, ceil_h - gpu_h


def _selftest():
    sha = "0123456789abcdef0123456789abcdef01234567"
    reg = json.dumps({"commit": sha, "date": "2026-12-20", "prespec_sha256": "a" * 64,
                      "riders_prespec_sha256": "b" * 64})
    assert freeze_commit(reg) == sha and read_registered(reg)["prespec_sha256"] == "a" * 64
    for bad in (dict(json.loads(reg), commit=sha[:12]), dict(json.loads(reg), date="2026-13-01"),
                dict(json.loads(reg), extra=1), {k: v for k, v in json.loads(reg).items() if k != "date"},
                dict(json.loads(reg), prespec_sha256="A" * 64)):
        try:
            read_registered(json.dumps(bad))
            raise AssertionError("a malformed REGISTERED.json was accepted: %r" % bad)
        except ValueError:
            pass
    dev = "\n".join([
        "# Deviations", "", "A line that mentions COMMIT in prose is fine.", "",
        "```commit-deviation", "COMMIT fedcba9876543210fedcba9876543210fedcba98 2026-12-21 "
        'the author, 2026-12-21: "yes, fix the logging"', "```", "",
        "```pins-deviation", "PIN experiments/x.py %s %s 2026-12-21 a logging fix" % ("1" * 64, "2" * 64), "```", ""])
    assert deviation_commits(dev) == ["fedcba9876543210fedcba9876543210fedcba98"], deviation_commits(dev)
    assert pin_deviations(dev) == [("experiments/x.py", "1" * 64, "2" * 64, "2026-12-21", "a logging fix")]
    assert deviation_commits("") == [] and pin_deviations("") == []
    toks = registered_commits(reg, dev)
    assert toks == [sha, "fedcba9876543210fedcba9876543210fedcba98"]
    assert commit_registered(sha, toks) and commit_registered("fedcba9876543210fedcba9876543210fedcba98", toks)
    assert not commit_registered("89abcdef" + "0" * 32, toks)
    assert not commit_registered(sha[:12], toks)                              # a full id is required
    for bad in ("COMMIT %s 2026-12-21 \"outside a block\"\n" % ("f" * 40),
                "```commit-deviation\nCOMMIT %s 2026-12-21 no quoted words\n```\n" % ("f" * 40),
                "```commit-deviation\nCOMMIT %s 2026-02-30 \"bad date\"\n```\n" % ("f" * 40),
                "```commit-deviation\nCOMMIT fffffff 2026-12-21 \"short id\"\n```\n",
                "```commit-deviation\nsomething else\n```\n"):
        try:
            deviation_commits(bad)
            raise AssertionError("a bad COMMIT row was accepted: %r" % bad)
        except ValueError:
            pass
    try:
        pin_deviations("PIN a.py %s %s 2026-12-21 outside\n" % ("1" * 64, "2" * 64))
        raise AssertionError("a PIN row outside its block was accepted")
    except ValueError:
        pass
    recs = [{"stage": "main", "instance_id": "i-1", "instance_type": "g6e.xlarge"}] * 12 + \
           [{"stage": "smoke_a", "instance_id": "i-2", "instance_type": "g6e.xlarge"}]
    usd, gh = committed(recs, "primary", hours={})
    assert abs(usd - 12 * PLAN_H * 1.861) < 1e-9 and abs(gh - 12 * PLAN_H) < 1e-9
    usd2, _ = committed(recs, "primary", hours={"i-1": {"hours": 20.0, "final": True}})
    assert abs(usd2 - 20.0 * 1.861) < 1e-9                                    # measured hours above plan count
    usd3, _ = committed(recs, "primary", hours={"i-1": {"hours": 1.0, "final": True}})
    assert abs(usd3 - usd) < 1e-9                                             # never below the plan
    assert abs(committed(recs, "smoke", hours={})[0] - PLAN_H * 1.861) < 1e-9
    _selftest_groups()
    _selftest_hours_writer()
    print("SELFTEST OK")


def _launch_fits(recs, group, hours, n):
    """E1b's budget_guard ceiling test for a launch of n runs at plan and the cheapest type (contract 4.5)."""
    c_usd, c_h = committed(recs, group, hours)
    _, ceil_h, ceil_usd = CEILINGS[group]
    return c_usd + n * PLAN_H * TYPES[0][1] <= ceil_usd + 1e-9 and c_h + n * PLAN_H <= ceil_h + 1e-9


def _main_queue(rate):
    """The 294-run main queue as launched (12 runs an instance, 25 instances) and its hours measured at rate."""
    recs, hours = [], {}
    for k in range(0, 294, 12):
        iid = "i-main-%02d" % (k // 12)
        runs = min(12, 294 - k)
        recs += [{"stage": "main", "instance_id": iid, "instance_type": "g6e.xlarge"}] * runs
        hours[iid] = {"hours": runs * rate, "final": True}
    return recs, hours


def _selftest_groups():
    """Contract 4.1 groups and the 4.5 arithmetic (9.5(f) cases)."""
    assert set(BUDGET_GROUP.values()) == set(CEILINGS) == set(PLAN_H_PER_RECORD)
    rows = [c for g, c in CEILINGS.items() if g != "smoke_rerun"]              # section 12's own rows
    assert abs(sum(c[2] for c in rows) - CAP_USD) < 1e-9                       # 10 + 970 = 980
    assert abs(sum(c[1] for c in rows) - CAP_H) < 1e-9                         # 10 + 520 = 530
    assert TYPES[0] == ("g6e.xlarge", 1.861) and abs(PLAN_H - 125 / 90) < 1e-12
    # smoke: three legs fit (4.17 GPU-h, USD 7.75 at plan), a fourth would count USD 10.34
    legs = []
    for i, st in enumerate(("smoke_a", "smoke_b", "smoke_c")):
        assert _launch_fits(legs, "smoke", {}, 1), st
        legs.append({"stage": st, "instance_id": "i-s%d" % i, "instance_type": "g6e.xlarge"})
    u, h = committed(legs, "smoke", hours={})
    assert abs(h - 4.1667) < 1e-3 and abs(u - 7.754) < 1e-3, (u, h)
    assert not _launch_fits(legs, "smoke", {}, 1)
    assert abs((u + PLAN_H * 1.861) - 10.339) < 1e-3
    # the added rider leg (DEVIATIONS.md): one fits USD 5 at plan (USD 2.58), a second would count USD 5.17
    assert _launch_fits(legs, "smoke_rerun", {}, 1)
    b2 = [{"stage": "smoke_b2", "instance_id": "i-s3", "instance_type": "g6e.xlarge"}]
    assert not _launch_fits(legs + b2, "smoke_rerun", {}, 1)
    assert committed(legs + b2, "smoke", hours={}) == (u, h)
    # the main queue in one submit at plan: 408.3 GPU-h and USD 759.91
    assert _launch_fits([], "primary", {}, 294)
    assert abs(294 * PLAN_H - 408.33) < 1e-2 and abs(294 * PLAN_H * 1.861 - 759.91) < 1e-2
    # 45 replacements after the main queue measures r hours a run: allowed at 1.359 and 1.55, refused at 1.57 and 1.965
    for rate, ok in ((1.359, True), (1.55, True), (1.57, False), (1.965, False)):
        recs, hours = _main_queue(rate)
        assert _launch_fits(recs, "primary", hours, 45) is ok, (rate, committed(recs, "primary", hours))
    recs, hours = _main_queue(1.359)
    u, h = committed(recs + [{"stage": "main_replace", "instance_id": "i-r%d" % (i // 14),
                              "instance_type": "g6e.xlarge"} for i in range(45)], "primary", hours)
    assert abs(h - 470.83) < 1e-2 and abs(u - 876.22) < 1e-2, (u, h)
    assert committed(legs + recs, "primary", hours) == committed(recs, "primary", hours)    # groups kept apart
    try:
        committed(recs, "j3", hours={})
        raise AssertionError("E1b's J3 group is gone, but it was accepted")
    except ValueError:
        pass


_HAMMER = r"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import e1b_repl_registry as R
path, tag, n = sys.argv[2], sys.argv[3], int(sys.argv[4])
for i in range(n):
    R.update_instance_hours({"%s-%03d" % (tag, i): {"hours": float(i), "final": i % 2 == 0},
                             "shared": {"hours": float(i), "final": False}}, path)
"""


def _selftest_hours_writer():
    """update_instance_hours: the merge rule, the lock, a refused unreadable file, and two concurrent writers."""
    import subprocess
    import sys
    prev = {"a": {"hours": 5.0, "final": True}, "b": {"hours": 3.0, "final": False},
            "c": {"hours": 2.0, "final": False}, "e": {"hours": 1.0, "final": True}}
    got = _merge_hours(prev, {"a": {"hours": 9.0, "final": False}, "b": {"hours": 1.0, "final": False},
                              "c": {"hours": 1.5, "final": True}, "d": {"hours": 0.5, "final": False}})
    assert got == {"a": {"hours": 5.0, "final": True}, "b": {"hours": 3.0, "final": False},
                   "c": {"hours": 1.5, "final": True}, "d": {"hours": 0.5, "final": False},
                   "e": {"hours": 1.0, "final": True}}, got
    with tempfile.TemporaryDirectory(prefix="e1b_registry_selftest_") as td:
        p = Path(td) / "instance_hours.json"
        assert update_instance_hours({"i-1": {"hours": 1.0, "final": False}}, p) == {"i-1": {"hours": 1.0,
                                                                                            "final": False}}
        seen = []
        out = update_instance_hours(lambda cur: seen.append(dict(cur)) or {"i-2": {"hours": 2.0, "final": True}}, p)
        assert seen == [{"i-1": {"hours": 1.0, "final": False}}] and out == load_instance_hours(p) and len(out) == 2
        raw = p.read_bytes()
        assert raw.endswith(b"\n") and b"\r" not in raw
        lock = Path(td) / "instance_hours.json.lock"
        lock.write_text("pid 1, since 2026-10-25T00:00:00Z\n")                  # a writer killed while it held it
        try:
            update_instance_hours({"i-3": {"hours": 3.0, "final": False}}, p, wait_s=0.3)
            raise AssertionError("a held lock was ignored")
        except SystemExit as e:
            assert "instance_hours.json.lock exists" in str(e), e
        assert p.read_bytes() == raw and lock.exists()                          # nothing written, the lock left
        lock.unlink()
        p.write_text("{not json")
        try:
            update_instance_hours({"i-3": {"hours": 3.0, "final": False}}, p)
            raise AssertionError("an unreadable file was replaced")
        except SystemExit as e:
            assert "not a JSON object" in str(e), e
        assert p.read_text() == "{not json" and not lock.exists()
        p.write_bytes(raw)
        # two writers at once, each merging 150 entries of its own and one shared running instance, while this
        # process reads: every read is a whole file holding at least what the previous read held, and no entry is lost
        n = 150
        procs = [subprocess.Popen([sys.executable, "-B", "-c", _HAMMER, str(Path(__file__).resolve().parent), str(p),
                                   tag, str(n)]) for tag in ("w1", "w2")]
        last, reads = {}, 0
        while any(q.poll() is None for q in procs):
            cur = load_instance_hours(p)
            assert set(last) <= set(cur), sorted(set(last) - set(cur))[:5]
            last, reads = cur, reads + 1
            time.sleep(0.002)
        assert all(q.wait() == 0 for q in procs), [q.returncode for q in procs]
        final = load_instance_hours(p)
        want = {"%s-%03d" % (t, i) for t in ("w1", "w2") for i in range(n)} | {"i-1", "i-2", "shared"}
        assert set(final) == want, (len(final), sorted(want - set(final))[:5])
        assert all(final["%s-%03d" % (t, i)] == {"hours": float(i), "final": i % 2 == 0}
                   for t in ("w1", "w2") for i in range(n))
        assert final["shared"] == {"hours": float(n - 1), "final": False}       # the largest measurement stays
        assert sorted(x.name for x in Path(td).iterdir()) == ["instance_hours.json"], list(Path(td).iterdir())


if __name__ == "__main__":
    _selftest()
