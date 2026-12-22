"""Checks that this folder's three code files are the frozen ones of experiments/j5_screen/ plus the changes listed
here, and nothing else. It also checks that the frozen files batch 2 uses as they are haven't changed. ASCII only.

CHANGES holds, per file, (first, last, new): lines first to last of the frozen file become the lines of new. When last
is first - 1, new goes in before line first and nothing is dropped. The frozen files' SHA-256s are pinned, so the line
numbers say exactly which text was dropped; --list prints it. The one value left open is the pool's pin: its line may
hold "UNSET" or 64 hex digits.

    python -B experiments/j5_screen_b2/diffcheck.py           # exit 0, or 1 and the lines that aren't listed
    python -B experiments/j5_screen_b2/diffcheck.py --list    # every changed line, old and new
"""
from __future__ import annotations

import difflib
import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent / "j5_screen"
PIN = re.compile(r'(?m)^POOL_SHA256 = "[0-9a-f]{64}"$')
# LF SHA-256s of the frozen files: batch 1's PRESPEC.md 2.10, and PRESPEC.md's own from its PRESPEC.sha256.
FROZEN_SHA256 = {
    "screen_job.py": "f5084d652b3e7b8623d87e5bab3a70954a6bb4cdd2bfdc2a640e10bd6017b0ca",
    "bake_screen.py": "6ffa65d0a8d3922f2a6df1a99440ee244d21567e4509c50d138c4df8a43cef63",
    "launch_j5_screen.py": "34910fe56af7d70c1d0009b5c0be561748cad988dd61b9349aab986bc62c346c",
    "eligibility.py": "890cc2314251dca93740d3ee3fe3340b056d0df5ce4cf34d2881f9cd9d03cb96",
    "PRESPEC.md": "9a4db3c50c32f5a7026b8ec1a0453a80693b5dbbc3a561586d9b80258554a204",
}
USED_AS_THEY_ARE = ("eligibility.py", "PRESPEC.md")

CHANGES = {
    "screen_job.py": [
        (5, 5, r'''
"""J5 SCREEN JOB TEMPLATE, BATCH 2. Sampling only: no training, no judge, no reward. ASCII only.
It's batch 1's frozen experiments/j5_screen/screen_job.py with the lines diffcheck.py lists changed. NOTES_BUILD.md
and COST.md, where this file names them, are in that folder.
'''),
        (8, 9, r'''
  The base policy at E1b's revision samples 8 groups of 8 completions for each of the 24 candidates in the pool,
  1,536 in all, one group per seed in SEEDS. Each completion gets g, the strict hidden score (strict = hidden ==
'''),
        (16, 16, r'''
  2. The pool: the embedded j5_tasks_b2.py must have SHA-256 POOL_SHA256. This is the first check, before any other
'''),
        (20, 21, r'''
  4. flightrecorder must import from the extracted package and j5_tasks_b2 from its own extracted folder. The pool
     must hold 24 candidates with unique names, each prompt naming "function <name>(" and each with a reference.
'''),
        (69, 69, r'''
  and 192 groups (candidate, seed, gen_s, score_s and 8 completions with text, n_tokens, eos, fenced, G, hidden,
'''),
        (99, 99, r'''
POOL_B64 = "__POOL_B64__"    # gzip of experiments/j5_task_pool_b2/j5_tasks_b2.py's bytes
'''),
        (102, 106, r'''
# The second pool's LF SHA-256, 64 hex digits, and the pin's only place in the code. It's filled in once, before the
# freeze and after the pool is committed. Until then the bake, the dry run and --submit refuse.
POOL_SHA256 = "UNSET"
POOL_MODULE = "j5_tasks_b2"
N_CANDIDATES = 24
'''),
        (205, 205, r'''
    """The 24 CodeTasks in CANDIDATES order, after the shape checks of check 4."""
'''),
    ],
    "bake_screen.py": [
        (1, 1, r'''
"""J5 SCREEN BAKE, ROUTE A, BATCH 2. Builds job files only: nothing here launches, uploads or spends. ASCII only.
It's batch 1's frozen experiments/j5_screen/bake_screen.py with the lines diffcheck.py lists changed.
'''),
        (8, 8, r'''
    * then experiments/j5_screen_b2/screen_job.py at the commit, with its placeholders filled.
'''),
        (11, 11, r'''
  blob: experiments/j5_task_pool_b2/j5_tasks_b2.py at the commit, which must have the SHA-256 screen_job.py pins as
'''),
        (21, 21, r'''
  * screen_job.py at the commit pins POOL_SHA256 once, so not while it's UNSET, and the pool has that SHA-256 at the
    commit and at HEAD;
'''),
        (25, 25, r'''
    python experiments/j5_screen_b2/bake_screen.py --bake STAGE COMMIT OUT_DIR    # bake, print provenance
'''),
        (44, 45, r'''
TEMPLATE_PATH = "experiments/j5_screen_b2/screen_job.py"
POOL_PATH = "experiments/j5_task_pool_b2/j5_tasks_b2.py"
'''),
        (57, 57, r'''
STAGES = ("screen_b2",)
'''),
        (110, 110, r'''
        raise RuntimeError("the template pins POOL_SHA256 %d times, not once. It's UNSET until the pool is committed"
                           % len(found))
'''),
        (165, 164, r'''
    pin = pinned_pool_sha(template)                    # refused here while it's unset
'''),
        (176, 179, r'''
    for rev in (sha, "HEAD"):
        pool = blob(rev, POOL_PATH)
        if sha256(pool) != pin:
            raise RuntimeError("the pool at %s has SHA-256 %s, not the template's pin %s"
                               % (rev[:12], sha256(pool), pin))
'''),
    ],
    "launch_j5_screen.py": [
        (1, 1, r'''
"""J5 SCREEN, BATCH 2, ON AWS EC2: one run on one on-demand g6e.xlarge (1x L40S) that ends itself. ASCII only.
It's batch 1's frozen experiments/j5_screen/launch_j5_screen.py with the lines diffcheck.py lists changed. COST.md,
where this file names it, is in that folder. A PRESPEC.md section is this folder's, or that plan's if this one has
none with the number.
'''),
        (4, 4, r'''
  Launches J5's second screen (stage 1c, batch 2) once: 1,536 base-policy completions, no judge, no training. It has
  its own run id, S3 prefix, local folder, lock and launch records, and never opens batch 1's. It follows
'''),
        (15, 14, r'''
  --walk                       Prints the walk table PRESPEC.md 2.6 must hold for the pinned pool, and whether it
                               does. Once selection_combined.json is there, it also checks that the record is in
                               that walk and starts from batch 1's pinned one. Files here only: no AWS call, no git.
                               Exit 1 when either is off.
'''),
        (18, 18, r'''
                               status to runs/j5/screen_b2/, checked against the instance's SHA-256 manifest. Then
                               it prints the eligibility.py command for the combined record, with --walk before it
                               and after it. It refuses to when 2.6's table or batch 1's record is off here.
'''),
        (28, 28, r'''
  * the pool's pin is set, the pool at --commit and at HEAD has that hash, and its receipt j5_tasks_b2.py.ots at HEAD
    stamps it;
  * the walk table in PRESPEC.md 2.6 is the pinned pool's walk, by batch 1's frozen eligibility.py, and no name in
    the pool is in batch 1's, which that script would refuse only after the launch;
  * batch 1's selection record at HEAD has SELECTION_SHA256 and a receipt that stamps it. Only its bytes are hashed;
'''),
        (30, 31, r'''
    and the model files are the ones he was told of. Batch 1's words don't cover this batch: each cell needed has
    the question he answered, which names this run, and for the screen both amounts, and its words are dated from the
    day batch 1's selection was committed to today and aren't batch 1's sentence;
'''),
        (53, 54, r'''
  runs/j5/screen_b2/launches.json gets the launch record before the uploads, with outcome "not_launched". So a job
  file in S3 with no record here means another copy of this folder may have launched, and --submit refuses. After the
'''),
        (62, 65, r'''
veto it. This covers the choices FR made here: refusing until batch 1's selection is committed, what a cell's
question has to name and which days its words can have, holding back the eligibility.py command when the walk or batch
1's record is off, refusing until git ignores runs/j5/, counting a launch that --status shows never started as no
launch, counting an instance that EC2 ended at once as the launch, collecting only once the instance is down, the
instance's manifest, the job's hash check on the instance, the per-boot power-off, and the power-off when the shutdown
timer can't be set.
'''),
        (76, 75, r'''
import importlib.util  # noqa: E402
'''),
        (114, 115, r'''
STAGE = "screen_b2"
RUN_ID = B.run_id(STAGE)                      # j5screen_screen_b2
'''),
        (118, 118, r'''
'''),
        (124, 124, r'''
LOCAL = "runs/j5/screen_b2"                   # how messages name RUNS_DIR
'''),
        (126, 126, r'''
LANE = "experiments/j5_screen_b2"
'''),
        (133, 133, r'''
MUST_BIND = ("screen_job.py", "bake_screen.py", "launch_j5_screen.py", "diffcheck.py")    # rows 2.10 must have
# Batch 1's eligibility.py reads this batch too, unchanged, with batch 1's screen_job.py beside it. The hashes are
# those of batch 1's PRESPEC.md 2.10.
FROZEN_LANE = HERE.parent / "j5_screen"
FROZEN_SHA256 = {"eligibility.py": "890cc2314251dca93740d3ee3fe3340b056d0df5ce4cf34d2881f9cd9d03cb96",
                 "screen_job.py": "f5084d652b3e7b8623d87e5bab3a70954a6bb4cdd2bfdc2a640e10bd6017b0ca"}
COMBINED = LANE + "/selection_combined.json"  # where the command --collect prints writes the combined record
'''),
        (142, 142, r'''
EXPECTED_H = 0.743                            # PRESPEC.md section 7
EXPECTED_USD, SLOW_USD = 1.40, 1.56           # all-in, rounded up to a cent; the second if the run is slow
'''),
        (147, 149, r'''
# What this launch waits for: batch 1's selection record, committed and stamped. Its bytes are hashed, never parsed,
# and nothing in it is printed.
SELECTION_PATH = "experiments/j5_selection/selection.json"
SELECTION_SHA256 = "63bb9eb22b89d38ed920268ddd284c6e1775c47585ea0e2edc66844c4d4c36b8"
# The author's yes to this batch: what each cell's question names, the first day the words can have, which is the day
# batch 1's selection was committed, and what they can't be. Batch 1's sentence is written out here, so none of its
# records is read for it.
QUESTION_NAMES = {STAGE: (RUN_ID, "%.2f" % EXPECTED_USD, "%.2f" % CEILING_USD), "model_files": (RUN_ID, SJ.POLICY),
                  "caller_root": (RUN_ID, "root")}
FIRST_DAY = "2026-12-22"
BATCH_1_WORDS = "yes, run J5's screen on AWS"
'''),
        (189, 190, r'''
# J5 screen instance, batch 2, written by experiments/j5_screen_b2/launch_j5_screen.py: one run, then power off. It
# never reads job.log or result.json, so it prints no completion and no rate.
'''),
        (319, 320, r'''
    for place, name in ((ROOT, "<repo>"), (Path.home(), "<home>")):
        for path in (str(place).replace("\\", "\\\\"), str(place), place.as_posix()):      # an OSError doubles them
            s = s.replace(path, name)
'''),
        (425, 429, r'''
'''),
        (769, 768, r'''
def order_seed():
    """PRESPEC.md 2.6's rule, from the one pool pin. None while the pin is unset."""
    return int(SJ.POOL_SHA256[:8], 16) if re.fullmatch(r"[0-9a-f]{64}", SJ.POOL_SHA256) else None


UNSET = "the pool's pin is unset: screen_job.py's POOL_SHA256 gets the committed pool's LF SHA-256 before the freeze"


'''),
        (770, 769, r'''
    if order_seed() is None:
        return [UNSET]
'''),
        (771, 779, r'''
    for rev, where in ((sha, "--commit"), ("HEAD", "HEAD")):
        b = blob(rev, B.POOL_PATH)
        if b is None:
            fail.append("the pool %s isn't committed at %s" % (B.POOL_PATH, where))
        elif _sha(b) != SJ.POOL_SHA256:
            fail.append("the pool at %s has SHA-256 %s..., not the pinned %s..."
                        % (where, _sha(b)[:12], SJ.POOL_SHA256[:12]))
        else:
            why = same_as_commit(B.POOL_PATH, rev)
            fail += [why] if why else []
'''),
        (782, 781, r'''


def frozen_eligibility():
    """Batch 1's eligibility.py, run from its own file once it and the screen_job.py it imports have their frozen
    hashes. This folder's screen_job module steps aside while it loads, so it gets batch 1's."""
    for name, want in FROZEN_SHA256.items():
        if _sha(_lf((FROZEN_LANE / name).read_bytes())) != want:
            raise RuntimeError("experiments/j5_screen/%s isn't the frozen file" % name)
    spec = importlib.util.spec_from_file_location("j5_frozen_eligibility", FROZEN_LANE / "eligibility.py")
    mod, path, mine = importlib.util.module_from_spec(spec), list(sys.path), sys.modules.pop("screen_job")
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:], sys.modules["screen_job"] = path, mine
    return mod


def pinned_walk():
    """(the frozen eligibility.py, the 24 names in walk order): the pool file's names under the pin's order seed, by
    that script's own functions. RuntimeError when it can't be worked out, or when a name is in batch 1's pool too:
    that script would refuse the combined record, and by then the one launch is spent."""
    if order_seed() is None:
        raise RuntimeError(UNSET)
    try:
        E = frozen_eligibility()
        names = E.pool_names(ROOT / B.POOL_PATH, SJ.POOL_SHA256)
        walk = E.walk_order(names, E.proposed_order_seed(SJ.POOL_SHA256))
        again = sorted(set(walk) & set(E.pool_names(E.DEFAULT_POOL_FILE, E.SJ.POOL_SHA256)))
    except (OSError, ImportError, ValueError) as e:                 # its ScreenError is a ValueError
        raise RuntimeError("the walk can't be worked out: %s" % e) from None
    if len(walk) != SJ.N_CANDIDATES:
        raise RuntimeError("the pool file holds %d candidates, not %d" % (len(walk), SJ.N_CANDIDATES))
    if again:
        raise RuntimeError("the pool shares %d name(s) with batch 1's pool: %s" % (len(again), ", ".join(again)))
    return E, walk


def walk_problem(text):
    """None when the plan's 2.6 holds the pinned pool's walk as its ```walk table. eligibility.py compares a walk
    with a table for batch 1's pool only, so this batch's is compared here."""
    try:
        E, walk = pinned_walk()
    except RuntimeError as e:
        return str(e)
    table = E.plan_walk(section(text, "2.6") or "")
    if not table:
        return "PRESPEC.md 2.6 holds no walk table"
    if table == walk:
        return None
    k = next((i for i, (a, b) in enumerate(zip(walk, table)) if a != b), min(len(walk), len(table)))
    return "under numpy %s the walk differs from PRESPEC.md 2.6's table from position %d on" % (
        E.np.__version__, k + 1)


def plan_here():
    """(path, text) of this folder's plan in the working tree, the frozen one first, or (None, "")."""
    path = next((p for p in (PRESPEC_PATH, LANE + "/PRESPEC_DRAFT.md") if worktree(p) is not None), None)
    return path, _lf(worktree(path)).decode("utf-8", "replace") if path else ""


def combined_problem(walk):
    """None when there's no combined record here, or when it goes through this batch in the plan's walk and starts
    from batch 1's pinned record. eligibility.py checks neither for this batch, and writes the record either way."""
    data = worktree(COMBINED)
    if data is None:
        return None
    try:
        rec = json.loads(data.decode("utf-8"))
        off = [name for name, ok in (("kind", rec["kind"] == "j5_selection_combined"),
                                     ("first_selection_sha256", rec["first_selection_sha256"] == SELECTION_SHA256),
                                     ("second.walk_order", rec["second"]["walk_order"] == walk)) if not ok]
    except (ValueError, KeyError, TypeError) as e:
        return "%s doesn't read as a combined record (%s)" % (COMBINED, type(e).__name__)
    return None if not off else (
        "%s doesn't count, and nothing is selected from it (PRESPEC.md 2.6). Not what the plan fixes: %s"
        % (COMBINED, ", ".join(off)))


def first_record_problem():
    """None when batch 1's selection record in the working tree, which the printed command reads, has the pinned
    bytes. eligibility.py takes whatever is there. Only its bytes are hashed."""
    b = worktree(SELECTION_PATH)
    if b is None:
        return "batch 1's selection %s is missing from the working tree" % SELECTION_PATH
    return None if _sha(b) == SELECTION_SHA256 else (
        "batch 1's selection in the working tree has SHA-256 %s..., not the pinned %s..."
        % (_sha(b)[:12], SELECTION_SHA256[:12]))


def selection_problems():
    """Batch 1's selection record at HEAD: its bytes' SHA-256 and its receipt. It's never parsed or printed."""
    b = blob("HEAD", SELECTION_PATH)
    if b is None:
        return ["batch 1's selection %s isn't committed at HEAD" % SELECTION_PATH]
    if _sha(b) != SELECTION_SHA256:
        return ["batch 1's selection at HEAD has SHA-256 %s..., not the pinned %s..."
                % (_sha(b)[:12], SELECTION_SHA256[:12])]
    return [w for w in (same_as_commit(SELECTION_PATH, "HEAD"),
                        receipt_problem(SELECTION_PATH + ".ots", SELECTION_SHA256)) if w]
'''),
        (823, 822, r'''
_NO = re.compile(r"^\W*(no|nope|never|stop|wait|hold)\b|\b(don.?t|do not|haven.?t|hold (it|off|on))\b", re.I)


def yes_problems(name, cell):
    """What keeps this approvals.json cell from being the author's yes to this batch, [] when nothing does: words that
    words_problem() refuses, dates before FIRST_DAY or after today (UTC), batch 1's own sentence, words that read as a
    no, or a question that doesn't name what it has to. The question is a string or a list of lines."""
    words, question = cell.get("words"), cell.get("question")
    why = words_problem(words)
    if why is None:
        off = [d for d in dates_in(words) if not FIRST_DAY <= d <= _utc()[:10]]
        same = [q for q in _QUOTED.findall(words) if _bare(q) == _bare(BATCH_1_WORDS)]
        why = ("is dated %s, outside %s to today" % (", ".join(off), FIRST_DAY) if off else
               "is batch 1's own sentence, which doesn't cover this batch" if same else
               "reads as a no" if any(_NO.search(q) for q in _QUOTED.findall(words)) else None)
    question = " ".join(x for x in (question if isinstance(question, list) else [question]) if isinstance(x, str))
    lacks = [x for x in QUESTION_NAMES[name]
             if not re.search(r"(?<![\w.])%s(?!\w|\.\d)" % re.escape(x), question, re.I)]
    return (["words: the approval %s" % why] if why else []) + (
        ["question doesn't name %s" % ", ".join(lacks)] if lacks else [])


def _bare(s):
    """The letters and digits of s in lower case, so a changed comma or capital doesn't hide a copied sentence."""
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


'''),
        (840, 854, r'''
'''),
        (856, 857, r'''
    """The screen_b2 cell and the model_files cell against PRESPEC.md section 7's row and the pinned policy."""
    fail, cell = [], _cell(appr, STAGE)
'''),
        (859, 859, r'''
        return ["%s has no %s cell" % (APPROVALS_PATH, STAGE)]
'''),
        (867, 868, r'''
    fail += ["the screen cell's %s" % w for w in yes_problems(STAGE, cell)]
'''),
        (880, 885, r'''
'''),
        (889, 892, r'''
    return fail + ["the model_files cell's %s" % w for w in yes_problems("model_files", files)]
'''),
        (896, 896, r'''
    """None when the caller_root cell holds the author's yes to this batch and covers this run."""
'''),
        (901, 902, r'''
    why = yes_problems("caller_root", cell)
    return "%s's caller_root cell's %s" % (APPROVALS_PATH, ", and its ".join(why)) if why else None
'''),
        (950, 950, r'''
    rec.update(prespec_sha256=prespec_sha, approved_usd=appr[STAGE]["usd"], approved_words=appr[STAGE]["words"],
'''),
        (1071, 1071, r'''
                {"Key": "Name", "Value": "fr-j5-screen-b2"}, {"Key": "Project", "Value": PROJECT_TAG},
'''),
        (1092, 1091, r'''
    if text is not None and order_seed() is not None:              # an unset pin is refused just above
        fail += [w for w in (walk_problem(text),) if w]
    fail += selection_problems()
'''),
        (1552, 1551, r'''
def combine_cmd(rec):
    """The frozen eligibility.py's command line for the combined record. Forward slashes and double quotes only, so
    PowerShell and Bash read it the same way."""
    return ('python -B "experiments/j5_screen/eligibility.py" "%s/%s.json" --first "%s" --pool-file "%s" '
            '--pool-sha256 %s --template-sha256 %s --order-seed %d --out "%s"'
            % (LOCAL, RUN_ID, SELECTION_PATH, B.POOL_PATH, rec["pool_sha256"], rec["template_sha256"],
               int(rec["pool_sha256"][:8], 16), COMBINED))


WALK_CMD = 'python -B "%s" --walk' % LAUNCHER


'''),
        (1553, 1554, r'''
    """The run's files to runs/j5/screen_b2/, once the instance is down, so no upload can still be on its way.
    Everything is downloaded and checked first; a file that's missing or doesn't match means nothing is copied."""
'''),
        (1630, 1631, r'''
        fail = [w for w in (walk_problem(plan_here()[1]), first_record_problem()) if w]
        if fail:
            refuse(*(fail + ["the run's files are in place, but a combined record made here now wouldn't count. Put "
                             "that right, then run --collect again for the command"]))
        say("next, from the repository's root and with one python for all three, the combined record over both "
            "batches. It counts only if the last line exits 0 (PRESPEC.md 2.6):")
        for line in (WALK_CMD, combine_cmd(rec), WALK_CMD):
            say(line)
'''),
        (1642, 1642, r'''
    say("J5 screen, batch 2: one run, %s, on one on-demand %s (1x L40S, %d vCPUs)" % (RUN_ID, ITYPE, VCPUS))
'''),
        (1646, 1646, r'''
    seed = order_seed()
    say("  walk      order seed %s, the hash's first 8 hex digits" % ("UNSET" if seed is None else seed))
'''),
        (1658, 1658, r'''
    say("  expected  %.3f h, about USD %.2f, or USD %.2f if it's slow" % (EXPECTED_H, EXPECTED_USD, SLOW_USD))
'''),
        (1661, 1660, r'''
    say("  batch 1's line of USD 7.04, under its own yes, is separate. Nothing here reads or counts it")
'''),
        (1666, 1666, r'''
def print_walk():
    """--walk: the table 2.6 must hold for the pinned pool, whether the plan in this folder holds it, and whether the
    combined record, once there is one, keeps to it."""
    plan, text = plan_here()
    try:
        walk = pinned_walk()[1]
    except RuntimeError as e:
        refuse(str(e))
    say("ORDER_SEED = %d" % order_seed())
    say("```walk")
    for i in range(0, len(walk), 3):
        say("%5s  %s" % ("%d-%d" % (i + 1, i + 3), ", ".join(walk[i:i + 3])))
    say("```")
    why = walk_problem(text) if plan else "no plan is in %s/" % LANE
    if why:
        refuse(why)
    say("2.6 of %s holds this table" % plan)
    why = combined_problem(walk)
    if why:
        refuse(why)
    if worktree(COMBINED) is not None:
        say("%s is in this walk and starts from batch 1's pinned record" % COMBINED)
    return 0


MODES = ("--plan", "--walk", "--submit", "--status", "--collect")
'''),
        (1669, 1668, r'''
         "       launch_j5_screen.py --walk\n"
'''),
        (1681, 1681, r'''
    allowed = {"--plan": {"--show-userdata"}, "--walk": set(), "--status": {"--allow-root"},
               "--collect": {"--allow-root"}}.get(
'''),
        (1752, 1751, r'''
    if mode == "--walk":
        return print_walk()
'''),
    ],
}


def lf(path):
    return Path(path).read_bytes().replace(b"\r\n", b"\n")


def expected(name, frozen):
    """The frozen file's lines with this file's changes made."""
    out, at = [], 1
    for first, last, new in CHANGES[name]:
        out += frozen[at - 1:first - 1] + new.split("\n")[1:-1]
        at = last + 1
    return out + frozen[at - 1:]


def problems(here=HERE, frozen=FROZEN):
    """Every difference that isn't listed, as lines to print. [] when there's none."""
    out, texts = [], {}
    for name, want in FROZEN_SHA256.items():
        try:
            data = lf(Path(frozen) / name)
        except OSError:
            out.append("experiments/j5_screen/%s can't be read" % name)
            continue
        if hashlib.sha256(data).hexdigest() != want:
            out.append("experiments/j5_screen/%s isn't the frozen file" % name)
        texts[name] = data.decode("utf-8", "replace").split("\n")
    for name in CHANGES:
        try:
            got = PIN.sub('POOL_SHA256 = "UNSET"', lf(Path(here) / name).decode("utf-8", "replace")).split("\n")
        except OSError:
            out.append("%s can't be read" % name)
            continue
        if name in texts:
            out += difflib.unified_diff(expected(name, texts[name]), got, name + " as listed", name + " here", n=0,
                                        lineterm="")
    return out


def listing(frozen=FROZEN):
    out = []
    for name, changes in CHANGES.items():
        old = lf(Path(frozen) / name).decode("ascii").split("\n")
        for first, last, new in changes:
            out.append("%s %d-%d" % (name, first, last) if last >= first else "%s before %d" % (name, first))
            out += ["- " + ln for ln in old[first - 1:last]] + ["+ " + ln for ln in new.split("\n")[1:-1]]
    return out


def main(argv):
    if argv not in ([], ["--list"]):
        print("usage: diffcheck.py [--list]")
        return 2
    bad = problems()
    if bad:
        print("\n".join(["DIFFERS from the list in diffcheck.py:"] + bad))
        return 1
    if argv:
        print("\n".join(listing()))
    for name, changes in CHANGES.items():
        print("%s: the frozen file with %d listed changes" % (name, len(changes)))
    print("unchanged: %s" % ", ".join("experiments/j5_screen/" + n for n in USED_AS_THEY_ARE))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
