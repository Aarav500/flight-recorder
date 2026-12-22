"""E1b replication: the diff check of experiments/PAID_BUILD_1218_CONTRACT.md section 4.4. ASCII only.

Each copy is compared with its original's bytes at E1b's package commit 6b73e22 (whose SHA-256 must be E1b's
registered one), line by line (difflib). Every changed line is mapped to the top-level statement that holds it in
its own file (comment and blank lines directly above a statement belong to it; the module docstring is "__doc__"),
and the check refuses any changed statement outside the copy's allowlist below. Inside the job copy's UV template
the only change allowed is the four rider blocks of contract 2.3: with them stripped, UV must be E1b's UV byte for
byte (an independent strip here, and Lane D's rider_bundle.strip_riders and check_host_blocks when they import).

    python experiments/e1b_replication/diffcheck.py                 # the working-tree copies
    python experiments/e1b_replication/diffcheck.py --commit=<sha>  # the copies as committed at <sha>

check(commit=None, read=None) returns the problems as a list of strings (empty: the copies pass). read(path) -> bytes
replaces the copies' reader (tests plant a change through it); the originals are always read from git.

Allowlist entries outside contract 4.4's list carry "DELEGATED" in their reason: chosen by the assistant on the
author's instruction 2026-12-18; he has not read the final text and can veto it (experiments/e1b_replication/NOTES_R.md).
"""
import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
import ast  # noqa: E402
import difflib  # noqa: E402
import hashlib  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
E1B_PACKAGE_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"
RIDER_NAMES = ("unpack", "setup", "attach", "result")

D = "DELEGATED 2026-12-18"
_JOB = {
    "__doc__": "the docstring (4.4)",
    "ROOT": D + ": the copy sits in experiments/e1b_replication/, two folders down",
    "STAGE_SEEDS": "STAGE_SEEDS (4.4; contract 3.1)",
    "RIDER_STAGES": "RIDER_STAGES (4.4; contract 2.2)",
    "TEMPLATE_PATH": "TEMPLATE_PATH (4.4)",
    "E1B_PACKAGE_COMMIT": "E1B_PACKAGE_COMMIT (4.4; contract 2.4)",
    "E1B_PACKAGE_TREE": D + ": E1b's registered values bake() checks E1B_PACKAGE_COMMIT's package, template and lock by",
    "E1B_TEMPLATE_PATH": D + ": as E1B_PACKAGE_TREE",
    "E1B_TEMPLATE_SHA256": D + ": as E1B_PACKAGE_TREE",
    "E1B_GATE_SHA256": D + ": as E1B_PACKAGE_TREE",
    "E1B_LOCK_SHA256": D + ": as E1B_PACKAGE_TREE",
    "UV": "the four rider blocks only (4.4; checked by the strip rule below)",
    "_RIDER_PLACEHOLDERS": "the placeholder list (4.4)",
    "run_id": "run_id() (4.4; contract 3.1)",
    "RIDER_BUNDLE_PATH": "the import of rider_bundle (4.4)",
    "_rb": "the import of rider_bundle (4.4)",
    "RIDER_CHECKS": "contract 8 step 1 before any rider-on bake (critic minor 6, version 2): Lane D's two "
                    "freeze checks on the committed prompts and pairs",
    "_DATA_CHECKED": "as RIDER_CHECKS", "rider_data_checks": "as RIDER_CHECKS",
    "render": "render() (4.4; contract 2.4)",
    "bake": "bake() (4.4; contract 2.4), with the rider data checks before a rider-on bake (contract 8 step 1)",
    "main": D + ": --bake passes the stage's own RIDER_STAGES components to bake()",
}
_REGISTRY = {
    "__doc__": D + ": the docstring describes the copy",
    "REPO": "4.1 (the paths; the copy sits two folders down)",
    "PREREG": "4.1", "INSTANCE_HOURS": "4.1", "REGISTERED": "4.1", "DEVIATIONS": "4.1",
    "J3_PLAN_H": "4.1: E1b's J3 group goes", "CEILINGS": "4.1", "BUDGET_GROUP": "4.1", "PLAN_H_PER_RECORD": "4.1",
    "CAP_USD": "4.1", "CAP_H": "4.1",
    "_FENCE": "4.2", "_REG_KEYS": "4.2", "_head_text": "4.2", "_valid_date": "4.2", "fenced_blocks": "4.2",
    "read_registered": "4.2", "freeze_commit": "4.2", "_rows": "4.2", "deviation_commits": "4.2",
    "pin_deviations": "4.2", "registered_commits": "4.2",
    "_selftest": D + ": the selftest of 4.1 and 4.2 (9.3)",
    "_selftest_j3_group": D + ": removed with the J3 group (4.1)",
    "_launch_fits": D + ": the selftest's 4.5 arithmetic (9.5(f))",
    "_main_queue": D + ": the selftest's 4.5 arithmetic (9.5(f))",
    "_selftest_groups": D + ": the selftest of 4.1's groups and 4.5 (9.5(f))",
    "_HAMMER": D + ": the hours-writer selftest imports the copy, not E1b's registry",
}
_LAUNCHER = {
    "__doc__": "the docstring (4.4)",
    "ROOT": D + ": the copy sits two folders down",
    "expr: sys.path.insert(0, str(ROOT / 'scripts'))": D + ": the copies are imported from their own folder",
    "expr: sys.path.insert(0, str(ROOT / 'experiments'))": D + ": as above",
    "expr: sys.path.insert(0, str(ROOT / 'experiments' / 'e1b_replication'))": D + ": as above",
    "import e1b_job": "the job copy's import (4.4: the registry import, and the job copy it bakes)",
    "import e1b_registry": "the registry import (4.4)",
    "from e1b_registry": "the registry import (4.4)",
    "import e1b_repl_job": "the job copy's import (4.4)",
    "import e1b_repl_registry": "the registry import (4.4)",
    "from e1b_repl_registry": "the registry import (4.4)",
    "STAGES": "stage names (4.4)",
    "E1B_LAUNCHER": "the bucket read by parsing scripts/launch_e1b_aws.py (4.4)",
    "INSTANCE_HOURS": "its comment names runs/e1b_repl/ (4.1); the value is still the registry's INSTANCE_HOURS",
    "_parsed_bucket": "the bucket read by parsing scripts/launch_e1b_aws.py (4.4)",
    "BUCKET": "the parsed bucket (4.4)",
    "ACCOUNT": "FR-1's caller check (4.4), from the parsed bucket",
    "CALLER_PROFILE_DEFAULT": "FR-1's caller check (4.4)",
    "CREDENTIAL_ENV": "FR-1's caller check (4.4)",
    "S3_ROOT": "S3_ROOT (4.4)",
    "RUNS_DIR": "the run folder (4.4)",
    "NEUTRALITY": "the neutrality rule (4.4; contract 6)",
    "AUDIT_RAW": D + ": the audit-trail paths follow the run folder",
    "AUDIT_REDACTED": D + ": as AUDIT_RAW",
    "PREREG": D + ": the freeze checks of contract 8 read PRESPEC.md",
    "MANIFEST": D + ": E1b's freeze manifest is replaced by PRESPEC.md's pins (contract 8)",
    "PRESPEC_SHA": D + ": contract 8", "RIDERS_PRESPEC": D + ": contract 4.2 (riders_prespec_sha256)",
    "DEVIATIONS": D + ": contract 4.2", "RECEIPTS": D + ": contract 8 (the .ots receipt of PRESPEC.md)",
    "RIDERS_RECEIPTS": "contract 8 step 5 (the .ots receipt of riders/PRESPEC.md); critic minor 7, version 2",
    "LAUNCHER,AUTORUN": D + ": this launcher's path; the replication has no autorun",
    "REGISTRY": "the registry import (4.4)",
    "DIFFCHECK": D + ": the dry run and --submit run this check (4.4)",
    "APPROVALS_PATH": "FR-1's approval and root-consent checks (4.4; contract 6)",
    "D15_UNTIL": "the D15 rule (4.4; contract 6)",
    "RECORD_KEYS": "the rider fields in each launch record (4.4)",
    "LAUNCH_CAP": "LAUNCH_CAP (4.4)", "MAX_REPLACEMENTS": "MAX_REPLACEMENTS (4.4)",
    "RUNS_PER_INSTANCE": "RUNS_PER_INSTANCE (4.4)",
    "RATE": "the worst-case line (4.6, version 2)", "WORST_H": "the worst-case line (4.6, version 2)",
    "RATIO_ASK": "the hours-ratio rule (section 6, version 2)",
    "PROJECT_TAG": "the tag scan (4.7, version 2); the instance tag names the replication",
    "SCAN_STATES": "the tag scan's states (4.7, version 2)",
    "USER_DATA": "the user-data line of 2.10 (4.4)",
    "aws": "FR-1's caller check (4.4): every AWS call checks the caller first",
    "s3": "FR-1's caller check (4.4)",
    "caller_profile": "FR-1's caller_problem() and its use (4.4)", "env_problem": "as caller_profile",
    "caller_problem": "FR-1's caller_problem() (4.4)", "aws_argv": "as caller_profile", "s3_argv": "as caller_profile",
    "_CALLER": "as caller_profile", "check_caller": "as caller_profile",
    "redact": D + ": every printed line and refusal redacts the account id (must-rule 7; 4.4's never printed)",
    "print": D + ": as redact",
    "result_dir": "the run folder (4.4)",
    "read_replacements": "MAX_REPLACEMENTS and the replacement seeds (4.4; contract 3.1)",
    "order_key": "DELEGATED 2026-12-22: the main queue's shuffle inside each seed (PRESPEC.md section 3)",
    "plan": "stage names, whole seeds in order and each seed's six runs shuffled (4.4; PRESPEC.md section 3)",
    "load_launches": D + ": its refusal names the run folder",
    "freeze_record": "the section 12 header (4.4)",
    "approval_problem": "FR-1's approval_problem() (4.4)",
    "_approvals_at_head": "FR-1's root_consent_problem() and its helper (4.4)",
    "root_consent_problem": "FR-1's root_consent_problem() (4.4)",
    "guards": D + ": contract 8's freeze checks, 4.2's registered commits and 4.3's section 12 check replace E1b's "
              "manifest, reader and section 13/14 checks",
    "_DRAFT": "as guards", "_APPROVAL_FORM": "as guards (4.3)", "lf_sha": "as guards", "parse_pins": "as guards",
    "effective_pins": "as guards", "bundle_sources": "as guards", "launch_files": "as guards",
    "prespec_problems": "as guards", "section12_problems": "the section 12 header and approvals.json (4.3)",
    "submit_rules": "the D15 rule and the neutrality rule (4.4; contract 6), through rider_bundle.neutrality_problems "
                    "with the launch commit (riders/PRESPEC.md sections 5 and 8), and the hours-ratio rule (section 6, "
                    "version 2)",
    "_work_bytes": "as submit_rules (the working-tree reader rider_bundle.riders_freeze_problems takes)",
    "riders_gate_inputs": "as submit_rules (the gate's pin, the gate at the launch commit, REGISTERED.json's "
                          "riders_prespec_sha256)",
    "riders_problems": "contract 8 steps 2 and 5 for riders/PRESPEC.md (rider_bundle.riders_freeze_problems and its "
                       "receipt), called by guards()",
    "aws_guards": D + ": run ids name the stage (contract 3.1); and the tag scan (4.7, version 2)",
    "worst_guard": "the worst-case line (4.6, version 2)",
    "packing_problem": "the packing rule (4.6 rule 2, version 2)",
    "launch_batch": "g6e.xlarge only for every stage (4.6, version 2); the ClientToken, the retry and the token "
                    "lookup (4.7, version 2); and " + D + ": instance tags name the replication",
    "client_token": "the ClientToken (4.7, version 2; FR-1b's)", "token_seed": "as client_token",
    "batch_tokens": "as client_token", "lookup_token": "the token lookup (4.7, version 2)",
    "_short": "as lookup_token (a redacted, one-line error text)",
    "launch_record": "the rider fields in each launch record (4.4)",
    "submit": D + ": run ids name the stage (contract 3.1); the worst-case line before each batch (4.6, version 2) "
              "and the IN FLIGHT note (4.7, version 2)",
    "_write_json_synced": "the IN FLIGHT rule (4.7, version 2): the records are on disk before the lock is reset",
    "inflight_note": "the IN FLIGHT note (4.7, version 2)", "hold_inflight": "as inflight_note",
    "lock_head": "as inflight_note", "lock_is_bare": "as inflight_note", "lock_write": "as inflight_note",
    "lock_append": "as inflight_note",
    "acquire_lock": D + ": its message names this launcher; it shows an IN FLIGHT note (4.7, version 2)",
    "release_lock": "the lock is deleted only when it holds no more than its pid line (4.7, version 2)",
    "collect": "the collector's riders/ copy and its s3_probe_pa field (4.4; contract 3.5)",
    "write_manifest": D + ": manifest names are relative to the stage folder, since a result and its status copy "
                      "share a file name (contract 3.5)",
    "KNOWN": "--plan and --allow-root (4.4)", "VALUED": "as KNOWN", "FLAGS": "as KNOWN",
    "parse_args": "as KNOWN; the packing rule at --submit (4.6, version 2); whole seeds and on-demand only at --submit "
                  "(DELEGATED 2026-12-22; PRESPEC.md section 3)",
    "main": "--plan, --allow-root and the redaction (4.4)",
    "_main": "as main", "_queue": "--plan (4.4)",
    "plan_only": "--plan (4.4); g6e.xlarge only, the worst-case line and the packing rule (4.6, version 2)",
    "launch": "--plan, the dry run's read-only AWS checks, the rider fields and the submit rules (4.4); the "
              "worst-case line, the packing rule and the launch commit passed to submit_rules (4.6, version 2; "
              "contract 6)",
}
COPIES = {    # name -> (copy path, original path, original's registered SHA-256, allowlist)
    "job": ("experiments/e1b_replication/e1b_repl_job.py", "scripts/e1b_job.py",
            "b8fd924529c1301772cb3c677be2dfd8e9db73383296878a83f76c16ba6222d3", _JOB),
    "registry": ("experiments/e1b_replication/e1b_repl_registry.py", "experiments/e1b_registry.py",
                 "28a1969d498b4be3b614653080060f263ad20a83997310155f21263d443a4903", _REGISTRY),
    "launcher": ("experiments/e1b_replication/launch_repl_aws.py", "scripts/launch_e1b_aws.py",
                 "1ed620c303b32e4d7770122eb378bf1bca1f98fa9af160f69a75bc28cf143d8d", _LAUNCHER),
}


def _git_blob(commit, path):
    r = subprocess.run(["git", "-C", str(ROOT), "cat-file", "blob", "%s:%s" % (commit, path)], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("%s is not committed at %s" % (path, commit[:12]))
    return r.stdout


def _key(n, i):
    if i == 0 and isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant) \
            and isinstance(n.value.value, str):
        return "__doc__"
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return n.name
    if isinstance(n, ast.Assign):
        names = []
        for tg in n.targets:
            names += [x.id for x in ([tg] if isinstance(tg, ast.Name) else getattr(tg, "elts", []))
                      if isinstance(x, ast.Name)]
        return ",".join(names) or "assign@%d" % n.lineno
    if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
        return n.target.id
    if isinstance(n, ast.Import):
        return "import " + ",".join(a.name for a in n.names)
    if isinstance(n, ast.ImportFrom):
        return "from " + (n.module or "")
    if isinstance(n, ast.Expr):
        return "expr: " + ast.unparse(n)[:80]
    if isinstance(n, ast.If) and "__name__" in ast.unparse(n.test):
        return "if __name__"
    return "%s@%d" % (type(n).__name__, n.lineno)


def statement_of(text):
    """{0-based line index: top-level statement key}. Comment and blank lines directly above a statement belong to
    it; lines after the last statement belong to the last."""
    body = ast.parse(text).body
    n_lines = len(text.split("\n"))
    out, prev = {}, 0
    for i, n in enumerate(body):
        key = _key(n, i)
        end = n.end_lineno if i < len(body) - 1 else n_lines
        for j in range(prev, end):
            out[j] = key
        prev = end
    return out


def strip_blocks(uv):
    """The independent strip: every line from '# RIDER-BEGIN <name>' through '# RIDER-END <name>' removed, the four
    names once each, in order, not nested. Raises ValueError otherwise."""
    out, cur, seen = [], None, []
    for ln in uv.split("\n"):
        m = re.fullmatch(r"# RIDER-(BEGIN|END) (\w+)", ln)
        if m and m.group(1) == "BEGIN":
            if cur is not None:
                raise ValueError("nested rider block %s inside %s" % (m.group(2), cur))
            cur = m.group(2)
            seen.append(cur)
            continue
        if m:
            if cur != m.group(2):
                raise ValueError("RIDER-END %s does not close %s" % (m.group(2), cur))
            cur = None
            continue
        if cur is None:
            out.append(ln)
    if cur is not None or tuple(seen) != RIDER_NAMES:
        raise ValueError("rider blocks %s, not %s once each in order" % (seen, list(RIDER_NAMES)))
    return "\n".join(out)


def _uv(text):
    """The UV template string of a job file (by string markers, as bake() reads E1b's)."""
    mark, close = "\nUV = r'''", "\n'''\n"
    i = text.index(mark) + len(mark)
    return text[i:text.index(close, i) + 1]


def _uv_problems(copy_text, orig_text):
    fail = []
    cu, ou = _uv(copy_text), _uv(orig_text)
    try:
        if strip_blocks(cu) != ou:
            fail.append("job: UV with its four rider blocks stripped is not E1b's UV byte for byte")
    except ValueError as e:
        fail.append("job: UV rider blocks: %s" % e)
    try:
        d = str(ROOT / "experiments" / "e1b_replication" / "riders")
        if d not in sys.path:
            sys.path.insert(0, d)
        import rider_bundle as RB
    except Exception as e:             # Lane D's module is required: refused, never skipped
        return fail + ["job: riders/rider_bundle.py can't be imported (%s), so strip_riders and check_host_blocks "
                       "can't check UV" % type(e).__name__]
    try:
        if RB.strip_riders(cu) != ou:
            fail.append("job: rider_bundle.strip_riders(UV) is not E1b's UV byte for byte (contract 2.4)")
        fail += ["job: check_host_blocks: %s" % p for p in RB.check_host_blocks(cu)]
    except Exception as e:
        fail.append("job: rider_bundle refused UV: %s: %s" % (type(e).__name__, str(e)[:200]))
    return fail


def changed_statements(orig_text, copy_text):
    """{(side, key)} of the top-level statements holding a changed line: side 'original' for removed or replaced
    lines, 'copy' for added or replacing ones."""
    a, b = orig_text.split("\n"), copy_text.split("\n")
    sa, sb = statement_of(orig_text), statement_of(copy_text)
    out = set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        out |= {("original", sa[i]) for i in range(i1, i2)}
        out |= {("copy", sb[j]) for j in range(j1, j2)}
    return out


def check(commit=None, read=None):
    """The problems of the three copies (working tree, or as committed at commit), as a list of strings."""
    if read is None:
        if commit is None:
            read = lambda p: (ROOT / p).read_bytes()          # noqa: E731
        else:
            read = lambda p: _git_blob(commit, p)            # noqa: E731
    fail = []
    for name, (copy_path, orig_path, orig_sha, allow) in COPIES.items():
        try:
            orig = _git_blob(E1B_PACKAGE_COMMIT, orig_path)
        except RuntimeError as e:
            fail.append("%s: %s" % (name, e))
            continue
        if hashlib.sha256(orig).hexdigest() != orig_sha:
            fail.append("%s: %s at %s is not E1b's registered bytes" % (name, orig_path, E1B_PACKAGE_COMMIT[:12]))
            continue
        try:
            raw = read(copy_path)
        except (OSError, RuntimeError) as e:
            fail.append("%s: %s can't be read: %s" % (name, copy_path, e))
            continue
        if b"\r" in raw.replace(b"\r\n", b"\n"):
            fail.append("%s: %s holds a bare CR" % (name, copy_path))
        copy_text, orig_text = raw.replace(b"\r\n", b"\n").decode("ascii", "replace"), orig.decode("ascii")
        try:
            changed = changed_statements(orig_text, copy_text)
        except SyntaxError as e:
            fail.append("%s: %s does not parse: %s" % (name, copy_path, e))
            continue
        bad = sorted({k for _side, k in changed if k not in allow})
        if bad:
            fail.append("%s: changed statement(s) outside the allowlist (contract 4.4): %s" % (name, ", ".join(bad)))
        if name == "job":
            fail += _uv_problems(copy_text, orig_text)
    return fail


def main(argv):
    commit = None
    for a in argv:
        if a.startswith("--commit="):
            commit = a.split("=", 1)[1]
        else:
            print("usage: python experiments/e1b_replication/diffcheck.py [--commit=<sha>]")
            return 2
    probs = check(commit)
    for p in probs:
        print("REFUSE: %s" % p)
    print("diffcheck: %s" % ("OK, every changed statement is allowlisted and UV strips to E1b's" if not probs
                             else "%d problem(s)" % len(probs)))
    return 1 if probs else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
