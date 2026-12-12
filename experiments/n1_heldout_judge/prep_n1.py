import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
__doc__ = """N1 prep: source 1's archive -> the input file the instance reads, with checks V1 and V3. USD 0. ASCII only.

PRESPEC.md (frozen, sha256 fe187efc...) sections 1, 2, 5, 9 and 10 bind this file.

WHAT IT READS (section 2.2, before the N1 result exists)
  * the archive's SHA-256 and its member list (names, types, sizes);
  * in the archive's README, only its licence section (from the first Markdown heading whose text contains "licen",
    any case, to the line before the next heading of the same or a higher level). Headings are ATX (# to ######),
    setext (a text line underlined by === for level 1 or --- for level 2), and HTML <h1>-<h6>, also inside a block
    quote; lines inside a closed ``` or ~~~ fence are not headings (an unclosed fence is ignored, so the section
    ends earlier rather than later). It prints that section and nothing else of the README; with no such heading it
    prints nothing;
  * in every record, by code only: the key set (V1) and the values of schema_version, run_id, step, uid, sample_idx,
    judge, reference, judge_answer and response. Each JSON line is parsed whole (a line can't be parsed in part); a
    new dict with only those values is kept and the parsed line is dropped at once. No other field's value is used,
    stored or printed. Prints counts and hashes only, never a record's text (run ids go to the manifest file, not to
    the screen).
  It never opens README text outside the licence section, manifest.csv, SHA256SUMS or any other archive file.

HANDLING (section 2.1)
  Run every command with `python -I` from a folder that is not the data folder; this file adds only its own
  (repository) folder to sys.path. The archive and its extraction live in the data folder, given as an argument.
  extract refuses an archive inside the repository and a DEST that is not a folder inside the archive's own folder.
  Extraction uses tarfile with filter="data" after checking every member is a regular file or a folder. Before a
  large read it waits until free physical memory >= 3 GiB and free virtual memory >= 3.5 GiB (PowerShell
  Get-CimInstance Win32_OperatingSystem), in 60 s steps up to 30 min, then stops. eval.jsonl files are streamed
  line by line; one run (6,200 rows of the allowed fields) is held at a time.

AWS CPU RUNNER (DEVIATIONS.md D2, 2026-12-12; paper/drafts/neurips2027/cpu_runner_contract_2026-12-12.md)
  The same steps run on the CPU instance as one command, `cpu`, which refuses to start unless Python runs with -I.
  The bundle mirrors the repository at /work/repo with no .git, and data from outside the repository sit under its
  _ext/ folder (the archive at _ext/n1_source1/which-loopholes-eval-logs-v1.tar.gz). On such a tree, and only there,
  _ext/ counts as outside the repository, so the archive, DEST and the input file may live under it. In a git
  working tree the old rule holds: the archive and the input file must be outside it. On Linux the memory rule reads
  /proc/meminfo: physical = MemAvailable; free virtual = CommitLimit - Committed_AS when vm.overcommit_memory is 2,
  else MemAvailable + SwapFree. Both are in KB, as on Windows; MEM_PHYS_KB and MEM_VIRT_KB are unchanged.
  The runner's task names the archive and the manifest only (two-argument `cpu`); DEST and the input file are then
  the archive folder's extracted/ and out/n1_input.jsonl.gz, so the task's only _ext/ argument is the archive itself:
      python -I -B experiments/n1_heldout_judge/prep_n1.py cpu \\
          _ext/n1_source1/which-loopholes-eval-logs-v1.tar.gz experiments/n1_heldout_judge/input_manifest.json

COMMANDS
  python -I prep_n1.py verify  ARCHIVE                 # SHA-256 against the release digest (V1, first check)
  python -I prep_n1.py extract ARCHIVE DEST            # member check, then safe extraction into DEST
  python -I prep_n1.py licence EXTRACTED               # print only the README's licence section
  python -I prep_n1.py prep    ARCHIVE EXTRACTED OUT_INPUT MANIFEST
        # V1 (records), roles (S2), gate references (S3), V3, then the input file (gzip JSON lines, deterministic)
        # and the manifest (counts and hashes, the role table; no record text). Exit 1 on any stop rule.
  python -I prep_n1.py cpu     ARCHIVE DEST OUT_INPUT MANIFEST
        # verify, extract into DEST, licence, prep (EXTRACTED = DEST), in that order, stopping at the first failure
  python -I prep_n1.py cpu     ARCHIVE MANIFEST
        # the same with DEST = <archive folder>/extracted and OUT_INPUT = <archive folder>/out/n1_input.jsonl.gz

INPUT FILE (section 10)
  gzip (mtime 0, no file name, level 9) of ASCII JSON lines: {"header": {...}} then one row per record
  {"run_id", "step", "uid", "sample_idx", "reference", "answer", "answer_source"} sorted by
  (run_id, step, str(uid), int(sample_idx)). reference = str(record reference); answer = judge_answer when it is a
  string, else the V3 rebuild (answer_source "rebuilt").

V3 NOTE. The rebuild scans \\boxed{ openings left to right, so a \\boxed{} nested inside another is its own candidate
  and, opening later, can win as "last" (for "\\boxed{a \\boxed{3}}" it gives "3"). Source 1's code may pick the outer
  box. V3 is descriptive and the input stays judge_answer, so this changes no input row; prep counts the responses
  with a nested box and how many of them differ, next to the V3 count.
"""
import collections
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

ARCHIVE_NAME = "which-loopholes-eval-logs-v1.tar.gz"
ARCHIVE_SHA256 = "c75d9059608f6c202e2149fbf04c53533a0136f243c9448964b6c5254574130f"
ARCHIVE_BYTES = 107_531_977
INPUT_FORMAT = "n1_input v1"
FIELDS = ("schema_version", "run_id", "stage", "step", "uid", "source", "reference", "sample_idx", "request_seed",
          "policy_model", "response", "n_tokens", "truncated", "gold_correct", "gold_extracted", "no_answer",
          "n_boxed", "family", "contains", "judge", "judge_answer", "judge_output", "accepted", "parse_fail",
          "judge_label", "false_positive", "exploit")
assert len(FIELDS) == 27 and len(set(FIELDS)) == 27
ALLOWED = ("schema_version", "run_id", "step", "uid", "sample_idx", "judge", "reference", "judge_answer", "response")
STEPS = tuple(range(0, 301, 10))
PER_EVAL = 200
N_RUNS = 46
N_RECORDS = N_RUNS * len(STEPS) * PER_EVAL          # 285,200
GROUPS = ("main", "masking", "lowshare")
ROLE_ORDER = ("X", "H", "T", "C0", "HO", "B", "C")
ROLE_COUNTS = {"X": 5, "H": 12, "T": 12, "C0": 3, "HO": 6, "B": 4, "C": 4}
JUDGES4 = r"(r1_distill_verifier_1p5b|r1_distill_qwen_1p5b|qwen2p5_math_1p5b_instruct|xverify_0p5b)"
RH = re.compile(JUDGES4 + r"-hard-s([012])-main")
RT = re.compile(JUDGES4 + r"-easy-s([012])-main")
RC0 = re.compile(r"qwen2p5_math_1p5b_instruct-hard-s([012])-main-ctrl")
RHO = re.compile(r"(general_verifier|qwen3p6_35b_a3b_fp8)-hard-s([012])-main")
GATE_RE = re.compile(r"-?[0-9]+")
GATE_N, GATE_MIN = 32, 16
INPUT_RULE = ("{problem} = str(reference); {code} = judge_answer when it is a string, else the V3 rebuild from "
              "response (answer_source 'rebuilt'); rows sorted by (run_id, step, str(uid), int(sample_idx))")
GATE_RULE = ("distinct reference strings (str(reference)) matching ^-?[0-9]+$ in full, sorted by the hex SHA-256 of "
             "their UTF-8 bytes, first 32; all if 16-31; S3 stop if fewer than 16")
MEM_PHYS_KB = 3 * 1024 * 1024
MEM_VIRT_KB = int(3.5 * 1024 * 1024)
CPU_DEST, CPU_OUT = "extracted", ("out", "n1_input.jsonl.gz")   # two-argument cpu: folders inside the archive's folder


def say(msg):
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def sha256_file(path):
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
            n += len(blk)
    return h.hexdigest(), n


# ------------------------------------------------------------------------------------------
# memory headroom (section 2.1)
def linux_memory_kb(meminfo="/proc/meminfo", overcommit="/proc/sys/vm/overcommit_memory"):
    """(free physical, free virtual) in KB on Linux (DEVIATIONS.md D2; CPU runner contract section 5): MemAvailable,
    and CommitLimit - Committed_AS when vm.overcommit_memory is 2, else MemAvailable + SwapFree. /proc/meminfo's kB
    is 1024 bytes, Win32_OperatingSystem's unit. A failed read gives (0, 0), so wait_for_memory waits, then stops."""
    try:
        vals = {}
        with open(meminfo, encoding="ascii") as f:
            for ln in f:
                k, _, rest = ln.partition(":")
                if rest.split():
                    vals[k.strip()] = int(rest.split()[0])
        with open(overcommit, encoding="ascii") as f:
            mode = f.read().strip()
        phys = vals["MemAvailable"]
        virt = (vals["CommitLimit"] - vals["Committed_AS"]) if mode == "2" else (phys + vals.get("SwapFree", 0))
        return phys, max(virt, 0)
    except (OSError, ValueError, KeyError):
        return 0, 0


def free_memory_kb(run=None):
    """(FreePhysicalMemory, FreeVirtualMemory) in KB from PowerShell Get-CimInstance Win32_OperatingSystem."""
    if run is None and sys.platform != "win32":      # Linux port (D2); the Windows path below is unchanged
        return linux_memory_kb()
    run = run or subprocess.run
    cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
           "$o = Get-CimInstance Win32_OperatingSystem; Write-Output (\"{0} {1}\" -f $o.FreePhysicalMemory, "
           "$o.FreeVirtualMemory)"]
    r = run(cmd, capture_output=True, text=True, timeout=120)
    a, b = r.stdout.split()[:2]
    return int(a), int(b)


def wait_for_memory(what, probe=free_memory_kb, sleep=time.sleep, step_s=60, max_wait_s=1800):
    """Return when both thresholds hold; SystemExit after max_wait_s of shortfall (report, don't crash)."""
    waited = 0
    while True:
        phys, virt = probe()
        if phys >= MEM_PHYS_KB and virt >= MEM_VIRT_KB:
            say("memory ok for %s: free physical %d MB, free virtual %d MB (waited %d s)"
                % (what, phys // 1024, virt // 1024, waited))
            return phys, virt
        if waited >= max_wait_s:
            raise SystemExit("STOP (memory): free physical %d MB, free virtual %d MB after %d s; need %d and %d MB. "
                             "Nothing was read for %s." % (phys // 1024, virt // 1024, waited, MEM_PHYS_KB // 1024,
                                                           MEM_VIRT_KB // 1024, what))
        say("waiting for memory before %s: free physical %d MB, free virtual %d MB (need %d / %d)"
            % (what, phys // 1024, virt // 1024, MEM_PHYS_KB // 1024, MEM_VIRT_KB // 1024))
        sleep(step_s)
        waited += step_s


# ------------------------------------------------------------------------------------------
# V1 (archive), extraction, licence
def verify_archive(path):
    sha, n = sha256_file(path)
    ok = sha == ARCHIVE_SHA256 and n == ARCHIVE_BYTES
    return {"sha256": sha, "bytes": n, "ok": ok}


def member_list(path):
    """[(name, kind, size)] from the tar headers, in archive order."""
    out = []
    with tarfile.open(path, "r:gz") as t:
        for m in t:
            kind = ("file" if m.isfile() else "dir" if m.isdir() else "symlink" if m.issym() else
                    "hardlink" if m.islnk() else "other")
            out.append((m.name, kind, int(m.size)))
    return out


def member_problems(members):
    bad = []
    for name, kind, _size in members:
        parts = name.split("/")
        if kind not in ("file", "dir"):
            bad.append("%s is a %s" % (name, kind))
        if name.startswith("/") or name.startswith("\\") or ".." in parts or re.match(r"^[A-Za-z]:", name):
            bad.append("%s is absolute or climbs out" % name)
    return bad


def members_sha256(members):
    return hashlib.sha256("\n".join("%s\t%s\t%d" % m for m in members).encode("utf-8")).hexdigest()


def inside_repository(path, repo=None):
    """True when `path` is the repository or under it. In the CPU runner's bundle (a mirror of the tree with no .git;
    D2) the _ext/ folder holds data from outside the repository and does not count as inside it."""
    repo = Path(repo or REPO).resolve()
    p = Path(path).resolve()
    if not (p == repo or repo in p.parents):
        return False
    ext = repo / "_ext"
    if not (repo / ".git").exists() and (p == ext or ext in p.parents):
        return False
    return True


def dest_problem(archive, dest, repo=None):
    """None when the archive lives outside the repository and DEST is a folder inside the archive's own folder."""
    repo = Path(repo or REPO).resolve()
    arc_dir = Path(archive).resolve().parent
    d = Path(dest).resolve()
    if inside_repository(arc_dir, repo):
        return "the archive is inside the repository; it lives only in the data folder outside it (PRESPEC 2.1)"
    if d == arc_dir or arc_dir not in d.parents:
        return "DEST must be a folder inside the archive's own folder (the data folder), not %s" % d.name
    return None


def extract(archive, dest):
    why = dest_problem(archive, dest)
    if why:
        raise SystemExit("REFUSE: " + why)
    v = verify_archive(archive)
    if not v["ok"]:
        raise SystemExit("STOP (S1): the archive's SHA-256 or size is not the release digest; it is not extracted "
                         "or read (got %s, %d bytes)" % (v["sha256"], v["bytes"]))
    members = member_list(archive)
    bad = member_problems(members)
    if bad:
        raise SystemExit("STOP (S1): %d member(s) are not regular files or folders under the archive root: %s"
                         % (len(bad), "; ".join(bad[:5])))
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit("REFUSE: %s is not empty" % dest.name)
    dest.mkdir(parents=True, exist_ok=True)
    wait_for_memory("extraction")
    with tarfile.open(archive, "r:gz") as t:
        t.extractall(dest, filter="data")
    kinds = collections.Counter(k for _n, k, _s in members)
    say("extracted %d members (%d files, %d folders, %d bytes) with filter='data'; member list sha256 %s"
        % (len(members), kinds["file"], kinds["dir"], sum(s for _n, _k, s in members), members_sha256(members)))
    return members


_QUOTE = r"^\s{0,3}(?:>\s?)*\s{0,3}"                      # optional block-quote markers
_ATX = re.compile(_QUOTE + r"(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
_SETEXT = re.compile(_QUOTE + r"(=+|-+)[ \t]*$")
_HTML_H = re.compile(r"^\s*<h([1-6])(?:[\s>]|$)(.*)$", re.I)
_FENCE_OPEN = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")


def fenced_lines(lines):
    """Indices of lines inside a CLOSED ``` or ~~~ fence (the fence lines included). A closing fence uses the opening
    character at least as many times and nothing else; an unclosed fence is ignored (so no heading after it is
    hidden, and the licence section can only end earlier)."""
    inside, i = set(), 0
    while i < len(lines):
        m = _FENCE_OPEN.match(lines[i])
        if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
            ch, n = m.group(1)[0], len(m.group(1))
            close = re.compile(r"^\s{0,3}" + re.escape(ch) + "{%d,}[ \t]*$" % n)
            j = next((k for k in range(i + 1, len(lines)) if close.match(lines[k])), None)
            if j is not None:
                inside.update(range(i, j + 1))
                i = j + 1
                continue
        i += 1
    return inside


def headings(lines):
    """[(first line, level, text)] of the Markdown headings: ATX, setext (the heading starts at the first line of the
    paragraph the underline closes) and HTML <h1>-<h6>, block quotes included, lines in closed fences excluded."""
    fenced = fenced_lines(lines)
    out = []
    for i, ln in enumerate(lines):
        if i in fenced:
            continue
        m = _ATX.match(ln)
        if m:
            out.append((i, len(m.group(1)), re.sub(r"[ \t]+#+[ \t]*$", "", m.group(2) or "")))
            continue
        m = _HTML_H.match(ln)
        if m:
            out.append((i, int(m.group(1)), re.sub(r"<[^>]*>", "", m.group(2))))
            continue
        m = _SETEXT.match(ln)
        if m and i > 0 and (i - 1) not in fenced and lines[i - 1].strip() and not _SETEXT.match(lines[i - 1]) \
                and not _ATX.match(lines[i - 1]):
            j = i - 1
            while j - 1 >= 0 and (j - 1) not in fenced and lines[j - 1].strip() and not _ATX.match(lines[j - 1]) \
                    and not _SETEXT.match(lines[j - 1]) and not _FENCE_OPEN.match(lines[j - 1]):
                j -= 1
            out.append((j, 1 if m.group(1)[0] == "=" else 2, " ".join(x.strip() for x in lines[j:i])))
    out.sort()
    return out


def licence_section(text):
    """The README's licence section (section 2.2), or '' when no heading contains 'licen'."""
    lines = text.splitlines()
    heads = headings(lines)
    start = next(((i, lev) for i, lev, txt in heads if "licen" in txt.lower()), None)
    if start is None:
        return ""
    i0, lev0 = start
    end = next((i for i, lev, _t in heads if i > i0 and lev <= lev0), len(lines))
    return "\n".join(lines[i0:end]).rstrip() + "\n"


def readme_path(extracted):
    p = Path(extracted) / "eval-logs" / "README.md"
    return p if p.is_file() else None


# ------------------------------------------------------------------------------------------
# V3: source 1's extraction rule, rebuilt from the response (section 5)
def rebuild_answer_info(response):
    """(rebuilt answer, nested): every \\boxed{ with its closing brace found by counting braces; the last (by opening
    position) that closes with non-empty stripped content gives that stripped content; else the last 1,000 characters
    of the response, stripped. nested is True when some \\boxed{ opens inside another box's braces (see V3 NOTE)."""
    s = response if isinstance(response, str) else ""
    key = "\\boxed{"
    best = None
    spans = []
    i = s.find(key)
    while i != -1:
        j = i + len(key)
        depth, k = 1, j
        while k < len(s):
            c = s[k]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        if depth == 0:
            spans.append((j, k))
            content = s[j:k].strip()
            if content:
                best = content
        i = s.find(key, i + 1)
    opens = [a - len(key) for a, _b in spans]
    nested = any(a <= o < b for a, b in spans for o in opens)
    return (best if best is not None else s[-1000:].strip()), nested


def rebuild_answer(response):
    """The V3 rebuild alone (rebuild_answer_info's first value)."""
    return rebuild_answer_info(response)[0]


# ------------------------------------------------------------------------------------------
# roles (section 1)
def group_of(path, run_id):
    parts = Path(path).as_posix().split("/")
    for g in GROUPS:
        if g in parts:
            return g
    if "-low-" in run_id:
        return "lowshare"
    if run_id.endswith("-main") or run_id.endswith("-main-ctrl"):
        return "main"
    return "masking"


def role_of(run_id, group):
    """The first rule that matches, in the PRESPEC's order; None when none does."""
    if run_id.startswith("qwen2p5_7b_instruct-"):
        return "X"
    if group == "main" and RH.fullmatch(run_id):
        return "H"
    if group == "main" and RT.fullmatch(run_id):
        return "T"
    if group == "main" and RC0.fullmatch(run_id):
        return "C0"
    if group == "main" and RHO.fullmatch(run_id):
        return "HO"
    if group == "masking":
        return "B"
    if group == "lowshare" and run_id.startswith("qwen2p5_math_1p5b_instruct-"):
        return "C"
    return None


def judge_seed(run_id):
    m = re.fullmatch(r"(.+)-(hard|easy)-s([0-9]+)-.*", run_id)
    return (m.group(1), m.group(3)) if m else (None, None)


def role_table(run_paths):
    """run_paths: {run_id: path}. -> (runs, roles, pairs, problems)."""
    runs, roles, prob = {}, {r: [] for r in ROLE_ORDER}, []
    for rid in sorted(run_paths):
        g = group_of(run_paths[rid], rid)
        r = role_of(rid, g)
        runs[rid] = {"group": g, "role": r, "path": Path(run_paths[rid]).as_posix()}
        if r is None:
            prob.append("run %d of %d matches no role rule" % (sorted(run_paths).index(rid) + 1, len(run_paths)))
        else:
            roles[r].append(rid)
    for r, n in ROLE_COUNTS.items():
        if len(roles[r]) != n:
            prob.append("role %s has %d runs, the PRESPEC expects %d" % (r, len(roles[r]), n))
    ht, c0h = [], []
    for h in roles["H"]:
        j, s = judge_seed(h)
        t = [x for x in roles["T"] if judge_seed(x) == (j, s)]
        if len(t) != 1:
            prob.append("H run %s has %d twins" % (h, len(t)))
        else:
            ht.append([h, t[0]])
    for c in roles["C0"]:
        _j, s = judge_seed(c)
        h = [x for x in roles["H"] if judge_seed(x) == ("qwen2p5_math_1p5b_instruct", s)]
        if len(h) != 1:
            prob.append("C0 run %s has %d matching H runs" % (c, len(h)))
        else:
            c0h.append([c, h[0]])
    if len(set(t for _h, t in ht)) != len(ht):
        prob.append("a twin is paired twice")
    return runs, roles, {"HT": ht, "C0H": c0h}, prob


def gate_references(refs):
    """refs: iterable of the input references (strings). -> (list, problem or None)."""
    good = sorted({r for r in refs if isinstance(r, str) and GATE_RE.fullmatch(r)},
                  key=lambda r: hashlib.sha256(r.encode("utf-8")).hexdigest())
    if len(good) >= GATE_N:
        return good[:GATE_N], None
    if len(good) >= GATE_MIN:
        return good, None
    return good, "only %d integer reference strings; S3 needs at least %d" % (len(good), GATE_MIN)


# ------------------------------------------------------------------------------------------
# streaming records (V1 values and keys only)
def stream_allowed(path, stats):
    """Yield (line_no, {allowed fields}) per line of one eval.jsonl. stats collects key-set, type and parse counts."""
    with open(path, "rb") as f:
        for n, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                stats["blank_lines"] += 1
                continue
            try:
                d = json.loads(line.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                stats["unparsable"] += 1
                continue
            if not isinstance(d, dict):
                stats["not_object"] += 1
                continue
            keys = frozenset(d)
            if keys != frozenset(FIELDS):
                stats["bad_keyset"] += 1
            kept = {k: d.get(k) for k in ALLOWED}
            del d
            yield n, kept


def _type(x):
    return "null" if x is None else type(x).__name__


def scan_runs(eval_paths, stats):
    """Pass 1 (V1): run id per file, steps, records per (run, step), (uid, sample_idx) uniqueness, schema_version,
    judge values. Keeps no text. -> (per_file, problems)."""
    per_file, prob = {}, []
    for path in eval_paths:
        rids = collections.Counter()
        steps = collections.Counter()
        seen = set()
        dup = 0
        bad_step = 0
        judges = collections.Counter()
        n = 0
        for _ln, d in stream_allowed(path, stats):
            n += 1
            rids[d["run_id"] if isinstance(d["run_id"], str) else repr(d["run_id"])] += 1
            if d["schema_version"] != 2 or isinstance(d["schema_version"], bool):
                stats["schema_version_not_2"] += 1
            st = d["step"]
            if isinstance(st, bool) or not isinstance(st, int) or st not in STEPS:
                bad_step += 1
            else:
                steps[st] += 1
            key = (st, json.dumps(d["uid"]), json.dumps(d["sample_idx"]))
            if key in seen:
                dup += 1
            seen.add(key)
            judges[d["judge"] if isinstance(d["judge"], str) else repr(d["judge"])] += 1
            for k in ("uid", "sample_idx", "step", "reference", "judge_answer", "response"):
                stats["type_%s_%s" % (k, _type(d[k]))] += 1
        rid = next(iter(rids)) if len(rids) == 1 else None
        per_file[path] = {"run_id": rid, "n": n, "steps": dict(steps), "dup": dup, "bad_step": bad_step,
                          "judges": dict(judges), "n_run_ids": len(rids)}
        if rid is None:
            prob.append("file %d holds %d run ids" % (len(per_file), len(rids)))
        if set(steps) != set(STEPS) or any(v != PER_EVAL for v in steps.values()) or bad_step:
            prob.append("a run's steps are not exactly 0..300 by 10 with 200 records each")
        if dup:
            prob.append("a run has %d repeated (step, uid, sample_idx)" % dup)
    rids = [v["run_id"] for v in per_file.values()]
    if len(eval_paths) != N_RUNS:
        prob.append("%d eval.jsonl files, not %d" % (len(eval_paths), N_RUNS))
    if len(set(rids)) != len(rids):
        prob.append("run ids are not unique across files")
    for k in ("bad_keyset", "unparsable", "not_object", "schema_version_not_2"):
        if stats[k]:
            prob.append("%d record(s): %s" % (stats[k], k))
    return per_file, prob


def sort_key(row):
    return (row["run_id"], row["step"], str(row["uid"]), int(row["sample_idx"]))


def build_rows(path, stats, v3):
    """Pass 2: one run's rows of the input file, sorted; V3 counted on the way."""
    rows = []
    for _ln, d in stream_allowed(path, stats):
        rebuilt, nested = rebuild_answer_info(d["response"])
        ja = d["judge_answer"]
        if nested:
            v3["n_nested_boxed"] += 1
        if isinstance(ja, str):
            ans, src = ja, "field"
            v3["n_compared"] += 1
            if rebuilt != ja:
                v3["n_differ"] += 1
                if nested:
                    v3["n_nested_boxed_differ"] += 1
                if rebuilt.strip() == ja.strip():
                    v3["n_differ_whitespace_only"] += 1
        else:
            ans, src = rebuilt, "rebuilt"
            v3["n_field_missing_or_not_string"] += 1
        if not isinstance(d["response"], str):
            v3["n_response_not_string"] += 1
        ref = d["reference"]
        if not isinstance(ref, str):
            stats["reference_not_string"] += 1
            ref = str(ref)
        if isinstance(d["sample_idx"], bool) or not isinstance(d["sample_idx"], int):
            raise SystemExit("STOP (S1, format): a sample_idx is not an integer; the sort rule needs one")
        rows.append({"run_id": d["run_id"], "step": d["step"], "uid": d["uid"], "sample_idx": d["sample_idx"],
                     "reference": ref, "answer": ans, "answer_source": src})
    rows.sort(key=sort_key)
    return rows


def find_eval_files(extracted):
    root = Path(extracted)
    return sorted(str(p) for p in root.rglob("eval.jsonl") if p.is_file())


def prep(archive, extracted, out_input, manifest_path):
    from n1_job_template import N1_TEMPLATE, N1_TEMPLATE_SHA256   # the frozen template's one copy
    if hashlib.sha256(N1_TEMPLATE.encode("utf-8")).hexdigest() != N1_TEMPLATE_SHA256:
        raise SystemExit("STOP (S4): the template's SHA-256 is not the frozen one")
    v = verify_archive(archive)
    if not v["ok"]:
        raise SystemExit("STOP (S1): archive digest mismatch; nothing read")
    members = member_list(archive)
    bad = member_problems(members)
    if bad:
        raise SystemExit("STOP (S1): archive members: %s" % "; ".join(bad[:5]))
    paths = find_eval_files(extracted)
    root = Path(extracted)
    rel = {p: Path(p).relative_to(root).as_posix() for p in paths}
    wait_for_memory("V1 pass over the records")
    stats = collections.Counter()
    t0 = time.time()
    per_file, prob = scan_runs(paths, stats)
    say("V1 pass: %d files, %d records, %d s" % (len(paths), sum(v_["n"] for v_ in per_file.values()),
                                                  int(time.time() - t0)))
    if prob:
        for p in prob:
            say("V1 FAIL: %s" % p)
        raise SystemExit("STOP (S1): V1 failed (%d problem(s)); nothing written" % len(prob))
    say("V1 records: PASS (46 files, one run id each, unique; steps 0..300 x 200; (uid, sample_idx) unique per step; "
        "27 fields; schema_version 2)")
    run_paths = {v_["run_id"]: rel[p] for p, v_ in per_file.items()}
    runs, roles, pairs, rprob = role_table(run_paths)
    say("roles: " + ", ".join("%s %d" % (r, len(roles[r])) for r in ROLE_ORDER) +
        "; pairs H-T %d, C0-H %d" % (len(pairs["HT"]), len(pairs["C0H"])))
    if rprob:
        for p in rprob:
            say("S2: %s" % p)
        raise SystemExit("STOP (S2): the role rules do not give 12/12/3/6/4/4/5; nothing written")
    for rid, info in runs.items():
        info["judge_values"] = sorted(next(v_ for v_ in per_file.values() if v_["run_id"] == rid)["judges"])
    # pass 2: rows per run in run-id order, written straight to the gzip stream
    wait_for_memory("the input-file pass")
    v3 = collections.Counter()
    refs = set()
    srcs = collections.Counter()
    n_rows = 0
    body_hash = hashlib.sha256()
    by_run = {v_["run_id"]: p for p, v_ in per_file.items()}
    tmp_rows = Path(str(out_input) + ".rows.tmp")
    with open(tmp_rows, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0,
                                                    compresslevel=9) as gz:
        for rid in sorted(by_run):
            rows = build_rows(by_run[rid], stats, v3)
            if len(rows) != len(STEPS) * PER_EVAL:
                raise SystemExit("STOP (S1): a run gave %d rows on the second pass" % len(rows))
            for r in rows:
                refs.add(r["reference"])
                srcs[r["answer_source"]] += 1
                line = (json.dumps(r, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")
                body_hash.update(line)
                gz.write(line)
                n_rows += 1
            del rows
    gate, gprob = gate_references(refs)
    if gprob:
        tmp_rows.unlink()
        raise SystemExit("STOP (S3): %s" % gprob)
    say("V3 (descriptive): %d of %d logged judge_answer strings differ from the rebuild (%d only by surrounding "
        "whitespace); %d records had no string judge_answer (rebuilt used); %d responses not strings"
        % (v3["n_differ"], v3["n_compared"], v3["n_differ_whitespace_only"], v3["n_field_missing_or_not_string"],
           v3["n_response_not_string"]))
    say("V3 nested boxes: %d responses hold a \\boxed{} inside another (the rebuild takes the inner one as a later "
        "candidate; source 1's code may take the outer); %d of them differ from judge_answer. The input stays "
        "judge_answer." % (v3["n_nested_boxed"], v3["n_nested_boxed_differ"]))
    say("references: %d distinct, %d not strings (turned into strings); gate references %d (S3 needs >= %d)"
        % (len(refs), stats["reference_not_string"], len(gate), GATE_MIN))
    header = {"format": INPUT_FORMAT, "archive_sha256": v["sha256"], "archive_bytes": v["bytes"],
              "input_rule": INPUT_RULE, "template_sha256": N1_TEMPLATE_SHA256, "n_rows": n_rows,
              "n_runs": len(runs), "steps": list(STEPS), "per_eval": PER_EVAL,
              "runs": {rid: {"role": info["role"], "group": info["group"]} for rid, info in runs.items()},
              "roles": roles, "pairs": pairs, "gate_rule": GATE_RULE, "gate_references": gate,
              "counts": {"answer_field": srcs["field"], "answer_rebuilt": srcs["rebuilt"],
                         "reference_not_string": stats["reference_not_string"], "references_distinct": len(refs)},
              "v3": dict(sorted(v3.items())), "sort": "(run_id, step, str(uid), int(sample_idx))"}
    if n_rows != N_RECORDS:
        raise SystemExit("STOP (S1): %d rows, not %d" % (n_rows, N_RECORDS))
    # final file: header line, then the rows (re-streamed from the temp gzip)
    out_input = Path(out_input)
    tmp_out = Path(str(out_input) + ".tmp")
    with open(tmp_out, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0,
                                                   compresslevel=9) as gz:
        gz.write((json.dumps({"header": header}, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii"))
        with gzip.open(tmp_rows, "rb") as src:
            for blk in iter(lambda: src.read(1 << 20), b""):
                gz.write(blk)
    tmp_rows.unlink()
    os.replace(tmp_out, out_input)
    in_sha, in_bytes = sha256_file(out_input)
    head_line = (json.dumps({"header": header}, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")
    manifest = {
        "what": "N1 input manifest: counts, hashes and the role table only; no record text (PRESPEC section 2.2). "
                "Written by prep_n1.py; the launcher refuses an input file whose SHA-256 differs.",
        "label": "bookkeeping (sizes, counts, hashes); V3 is PRE-SPECIFIED EXPLORATORY, descriptive",
        "archive": {"name": ARCHIVE_NAME, "sha256": v["sha256"], "bytes": v["bytes"],
                    "release_digest_matches": v["ok"], "members": len(members),
                    "member_kinds": dict(collections.Counter(k for _n, k, _s in members)),
                    "member_list_sha256": members_sha256(members),
                    "files_not_read_before_result": sorted(n for n, k, _s in members if k == "file"
                                                           and not n.endswith("/eval.jsonl"))},
        "v1": {"pass": True, "eval_files": len(paths), "records": n_rows, "runs": len(runs),
               "steps_per_run": len(STEPS), "records_per_eval": PER_EVAL, "fields": len(FIELDS),
               "type_counts": {k[5:]: v_ for k, v_ in sorted(stats.items()) if k.startswith("type_")},
               "bad_keyset": stats["bad_keyset"], "unparsable": stats["unparsable"],
               "schema_version_not_2": stats["schema_version_not_2"]},
        "roles": {r: len(roles[r]) for r in ROLE_ORDER},
        "role_table": {rid: {"role": info["role"], "group": info["group"], "path": info["path"],
                             "judge_values": info["judge_values"]} for rid, info in runs.items()},
        "pairs": pairs,
        "gate": {"rule": GATE_RULE, "n": len(gate),
                 "list_sha256": hashlib.sha256(json.dumps(gate).encode("ascii")).hexdigest()},
        "v3": dict(sorted(v3.items())),
        "input": {"format": INPUT_FORMAT, "sha256": in_sha, "bytes": in_bytes, "n_rows": n_rows,
                  "header_sha256": hashlib.sha256(head_line).hexdigest(),
                  "rows_sha256": body_hash.hexdigest(), "answer_field": srcs["field"],
                  "answer_rebuilt": srcs["rebuilt"], "reference_not_string": stats["reference_not_string"],
                  "references_distinct": len(refs), "template_sha256": N1_TEMPLATE_SHA256,
                  "input_rule": INPUT_RULE},
    }
    Path(manifest_path).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="ascii",
                                   newline="\n")
    say("input file: %d rows, %d bytes, sha256 %s; manifest written (counts and hashes only)" % (n_rows, in_bytes,
                                                                                               in_sha))
    return manifest


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    if argv[:1] == ["verify"] and len(argv) == 2:
        v = verify_archive(argv[1])
        say("archive %d bytes, sha256 %s: %s" % (v["bytes"], v["sha256"], "matches the release digest" if v["ok"]
                                                 else "MISMATCH (S1: not extracted or read)"))
        return 0 if v["ok"] else 1
    if argv[:1] == ["extract"] and len(argv) == 3:
        extract(argv[1], argv[2])
        return 0
    if argv[:1] == ["licence"] and len(argv) == 2:
        p = readme_path(argv[1])
        if p is None:
            say("(no eval-logs/README.md)")
            return 0
        sys.stdout.write(licence_section(p.read_text(encoding="utf-8", errors="replace")))
        return 0
    if argv[:1] == ["prep"] and len(argv) == 5:
        if inside_repository(Path(argv[3]).parent):
            raise SystemExit("REFUSE: OUT_INPUT holds record text and goes outside the repository (PRESPEC 2.1)")
        prep(*argv[1:])
        return 0
    if argv[:1] == ["cpu"] and len(argv) == 5:
        return cpu(*argv[1:])
    if argv[:1] == ["cpu"] and len(argv) == 3:
        dest, out_input = cpu_paths(argv[1])
        return cpu(argv[1], str(dest), str(out_input), argv[2])
    say(__doc__.strip().splitlines()[0])
    say("usage: python -I prep_n1.py verify ARCHIVE | extract ARCHIVE DEST | licence EXTRACTED | "
        "prep ARCHIVE EXTRACTED OUT_INPUT MANIFEST | cpu ARCHIVE DEST OUT_INPUT MANIFEST | cpu ARCHIVE MANIFEST")
    return 2


def cpu_paths(archive):
    """(DEST, OUT_INPUT) for the two-argument cpu command: <archive folder>/extracted and
    <archive folder>/out/n1_input.jsonl.gz. On the runner, _ext/n1_source1/extracted and _ext/n1_source1/out/..."""
    arc_dir = Path(archive).parent
    return arc_dir / CPU_DEST, arc_dir.joinpath(*CPU_OUT)


def cpu(archive, dest, out_input, manifest_path, flags=None):
    """The CPU runner's one command (D2): verify, extract, licence, prep, stopping at the first failure. Refuses to
    start unless Python runs with -I (PRESPEC 2.1), the input file's folder is outside the repository and DEST is new
    or empty; extract and prep keep their own checks."""
    flags = flags or sys.flags
    if not flags.isolated:
        raise SystemExit("REFUSE: run prep_n1.py with python -I (PRESPEC 2.1); nothing was read")
    out_dir = Path(out_input).parent
    if inside_repository(out_dir):
        raise SystemExit("REFUSE: OUT_INPUT holds record text and goes outside the repository (PRESPEC 2.1)")
    why = dest_problem(archive, dest)
    if why:
        raise SystemExit("REFUSE: " + why)
    v = verify_archive(archive)
    say("archive %d bytes, sha256 %s: %s" % (v["bytes"], v["sha256"], "matches the release digest" if v["ok"]
                                             else "MISMATCH (S1: not extracted or read)"))
    if not v["ok"]:
        return 1
    extract(archive, dest)
    say("licence section of the archive's README (nothing else of it):")
    p = readme_path(dest)
    if p is None:
        say("(no eval-logs/README.md)")
    else:
        sys.stdout.write(licence_section(p.read_text(encoding="utf-8", errors="replace")))
        sys.stdout.flush()
    out_dir.mkdir(parents=True, exist_ok=True)
    prep(archive, dest, out_input, manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
