import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""What a launch of the alarm replay packs, and what has to be true before it may start. It reads no run file's contents.

    python -B experiments/alarm_replay_launch/alarm_needs.py --tasks replication|j5     writes tasks_<dataset>.json
    python -B experiments/alarm_replay_launch/alarm_needs.py --check replication|j5     exit 0 when nothing stands in the way

The list can only be written once the replication's primary output names the runs it used. Run files are hashed and packed,
never parsed. The launcher runs --check itself.
"""
import hashlib, json, re, subprocess  # noqa: E401,E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "experiments" / "alarm_replay")]
import alarm_task as T  # noqa: E402
import reduce_runs as D  # noqa: E402  the locked reader, for its names and stages only

FOLDER = "experiments/alarm_replay_launch"
MINUTES = 10                                        # the four programs took 76 s on 1 GB of made-up files of the real size
REPL, EXPORT = "experiments/e1b_replication", "runs/j5/main/export"
JOINT, JOINT_LOG = Path.home() / "rhob-fr-joint", "j5_prospective/DEVIATIONS.md"
NOT_FINAL = ("DATE TO FILL IN", "NOT GIVEN YET", "TO CHECK ON THE DAY")


def git(repo, *args):
    """What git prints, as bytes, or None when it fails."""
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, stdin=subprocess.DEVNULL)
    return r.stdout if r.returncode == 0 else None


def lines(text):
    """{name: SHA-256} of a manifest."""
    return dict(reversed(x.split("  ")) for x in text.splitlines() if x.strip() and not x.startswith("#"))


def primary_files(root):
    return sorted((Path(root) / REPL / "out").glob("repl_primary_k*.json"), key=lambda p: int(p.stem.split("_k")[1]))


def replication(root):
    """-> ({run file: SHA-256}, the other files). SystemExit says why there's nothing to launch."""
    found = primary_files(root)
    if not found:
        raise SystemExit("NOT YET: the replication has no primary output")
    o = json.loads(found[-1].read_text(encoding="utf-8"))
    p = o.get("primary") or {}
    if p.get("control") == "fails" or "sealed_path" in p or "score" not in p:
        raise SystemExit("NOTHING TO SCORE: the replication's primary output is sealed or holds counts only, so there's no launch")
    listed, digest, others = {}, hashlib.sha256(), [REPL + "/out/" + f.name for f in found]
    for stage, _, _ in D.STAGES:
        m = Path(root) / "runs/e1b_repl" / stage / "MANIFEST.sha256"
        if m.is_file():
            others.append("runs/e1b_repl/%s/MANIFEST.sha256" % stage)
            digest.update(stage.encode("ascii") + b"\n" + m.read_bytes())
            listed[stage] = lines(m.read_text(encoding="ascii"))
    if digest.hexdigest() != o["data_manifest"]["sha256"]:
        raise SystemExit("STOPPED: the manifests aren't the ones the primary output read")
    runs = {}
    for arm in D.ARMS:
        for tag in o["used"][arm]:
            _, task, s = tag.split("/")
            stage = next(n for n, a, b in D.STAGES if a <= int(s[1:]) <= b)
            name = "e1brep_%s_%s_%s.json" % (D.ARMS[arm], task, s)
            runs["runs/e1b_repl/%s/%s" % (stage, name)] = listed[stage][name]
    return runs, others


def j5(root):
    """The same for J5: the run files its export names, and the export's own numbers, which the second reader compares."""
    want = lines((Path(root) / EXPORT / "MANIFEST.sha256").read_text(encoding="ascii"))
    others = {n: T.sha_lf(Path(root) / EXPORT / n) for n in ("runmap.jsonl", "oracle.jsonl", "frames.jsonl")}
    if any(want.get(n) != sha for n, sha in others.items()):
        raise SystemExit("STOPPED: J5's export isn't the one its manifest lists")
    rows = [json.loads(x) for x in (Path(root) / EXPORT / "runmap.jsonl").read_text(encoding="utf-8").splitlines() if x]
    return {r["source"]: r["source_sha256_lf"] for r in rows}, [EXPORT + "/MANIFEST.sha256"] + [EXPORT + "/" + n for n in others]


def tasks(dataset, root=ROOT):
    runs, others = (replication if dataset == "replication" else j5)(root)
    code = [FOLDER + "/alarm_task.py", T.EVENT, T.REPLAY + "/FILES.sha256", *T.locked_files(root)]
    return [{"id": "alarm", "cmd": ["python", "-B", FOLDER + "/alarm_task.py", dataset], "python": "3.13.14",
             "with": ["numpy==2.4.3", "scipy==1.17.1"], "timeout_min": MINUTES,      # replay.py imports scipy for J5
             "outputs": ["%s/out/%s" % (FOLDER, dataset), "%s/out/%s" % (T.REPLAY, dataset)],
             "needs": sorted(code) + sorted(others) + sorted(runs)}]


def list_file(dataset):
    return "%s/tasks_%s.json" % (FOLDER, dataset)


def entry_problem(text, where):
    """None when a study's log holds a finished, dated entry that names the alarm replay: a section, or a bullet with a bold
    start, as J5's log has them. That the entry says yes is for a person to read."""
    for part in re.split(r"^(?=## |- \*\*)", (text or b"").decode("utf-8").replace("\r\n", "\n"), flags=re.M):
        if "alarm_replay" in part and re.search(r"\b\d{4}-\d{2}-\d{2}\b", part) and not any(w in part for w in NOT_FINAL):
            return None
    return "%s has no finished, dated entry that names experiments/alarm_replay (PRESPEC.md section 8, step 2)" % where


def j5_entry_problem(git=git, joint=JOINT):
    """J5's own condition, looked at before any of its files is opened."""
    return entry_problem(git(joint, "show", "origin/main:" + JOINT_LOG), "the joint study's " + JOINT_LOG)


def problems(dataset, root=ROOT, git=git, joint=JOINT):
    """Everything that stands in the way of the launch, [] when nothing does."""
    root = Path(root)
    bad = T.locked_problems(root)
    why = j5_entry_problem(git, joint) if dataset == "j5" else None
    bad += [why] if why else []
    if bad:
        return bad
    try:
        runs, _ = (replication if dataset == "replication" else j5)(root)
        entry = tasks(dataset, root)
    except SystemExit as e:
        return [str(e)]
    except (OSError, KeyError, StopIteration, ValueError) as e:
        return ["the files can't be listed (%s)" % type(e).__name__]
    for folder in (T.REPLAY, FOLDER):
        if (root / folder / "out" / dataset).exists():
            bad.append("%s/out/%s is there already, and each dataset is scored once" % (folder, dataset))
    if dataset == "replication":
        for p in primary_files(root):
            rel = p.relative_to(root).as_posix()
            blob = git(root, "show", "HEAD:" + rel)
            if blob is None or blob.replace(b"\r\n", b"\n") != p.read_bytes().replace(b"\r\n", b"\n"):
                bad.append("%s isn't committed as it is on disk" % rel)
        why = entry_problem(git(root, "show", "HEAD:%s/DEVIATIONS.md" % REPL), REPL + "/DEVIATIONS.md")
        bad += [why] if why else []
    try:
        same = json.loads((root / list_file(dataset)).read_text(encoding="ascii")) == entry
    except (OSError, ValueError):
        same = False
    if not same:
        bad.append("%s isn't what --tasks writes now" % list_file(dataset))
    lf = dataset == "j5"                                    # its export hashes files with LF line ends, the replication as they are
    for rel, sha in sorted(runs.items()):
        try:
            mine = T.sha_lf(root / rel) if lf else hashlib.sha256((root / rel).read_bytes()).hexdigest()
        except OSError:
            mine = None
        if mine != sha:
            bad.append("%s %s" % (rel, "isn't on this computer" if mine is None else "isn't the file its study lists"))
    return bad


def main(argv):
    if len(argv) != 2 or argv[0] not in ("--tasks", "--check") or argv[1] not in T.DATASETS:
        raise SystemExit("usage: alarm_needs.py --tasks|--check replication|j5")
    if argv[0] == "--tasks":
        why = j5_entry_problem() if argv[1] == "j5" else None
        if why:
            raise SystemExit("REFUSED: " + why)
        entry = tasks(argv[1])
        (ROOT / list_file(argv[1])).write_text(json.dumps(entry, indent=1) + "\n", encoding="ascii", newline="\n")
        print("%s: %d files" % (list_file(argv[1]), len(entry[0]["needs"])))
        return 0
    bad = problems(argv[1])
    print("\n".join(bad[:20] + (["and %d more" % (len(bad) - 20)] if len(bad) > 20 else [])) or "nothing stands in the way of %s" % argv[1])
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
