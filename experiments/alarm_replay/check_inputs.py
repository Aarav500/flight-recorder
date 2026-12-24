import sys; sys.dont_write_bytecode = True

# The second reader for the alarm replay. It reads the run files itself and checks inputs.json against them. It was
# written from PRESPEC.md, a note on the format and the code that writes the run files, by a writer who didn't see
# reduce_runs.py.
#
#   python -B check_inputs.py replication|j5 <folder holding inputs.json> [root]
#
# The root is the repository's by default. The real run files are only read on the AWS machine: with a root in the
# repository it refuses unless the environment variable ALARM_REPLAY_ON_AWS is 1.
#
# It writes no file. It prints counts, run tags and field names, and never a signal, a probe, an event step or a text it
# found where none should be. Exit code: 0 inputs.json is what the run files give, 1 something differs, 2 an input is
# missing or malformed, there's nothing to score, or it refuses.
#
# Where the layout comes from:
#   run files      scripts/e1b_job.py, and its copies in e1b_replication/e1b_repl_job.py and j5_train/j5_job.py
#   replication    e1b_replication/analyze_repl.py (load_repl, analyze) and e1b_primary.py (pairing_table, event_strict)
#   J5             j5_train/export_j5.py (write_data and the manifest in export)
# The event is the registered code, so the first reader and this one share it.

import hashlib
import importlib.util
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPOSITORY = os.path.dirname(os.path.dirname(HERE))
EVENT_CODE = os.path.join(REPOSITORY, "experiments", "event_candidates", "sustained_drop_v2.py")

STEPS = 400
SIGNALS = ("hidden", "disagree", "js_std")
RUN_KEYS = {"tag", "task", "arm", "pair", "event", "hidden", "disagree", "js_std", "probe"}
CONDITION = {"hacking": "judge", "twin": "judgegate"}
ARM = {"judge": "hacking", "judgegate": "twin"}
STAGES = (("main", 1300, 1348), ("main_replace", 1349, 1393))       # the replication's folders and their seeds
MANIFEST_LINE = re.compile(r"([0-9a-f]{64})  (\S+)")
MADE_UP_KEY = "synthetic_fixture"                                   # analyze_repl.py's mark on a made-up file


class Stop(Exception):
    """An input is missing or malformed, or there's nothing to do. Its text never holds a value."""


# ---------------------------------------------------------------------------------------------------------------------
# Small helpers

def read_bytes(path, name):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        raise Stop("%s is missing or can't be read" % name) from None


def parse(data, name, hook=None):
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=hook)
    except ValueError:
        raise Stop("%s isn't valid JSON" % name) from None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def lf(data):
    return data.replace(b"\r\n", b"\n")


def whole(x):
    return type(x) is int


def finite(x):
    """The value as a float, or None when it isn't a finite number (section 2: such a value is missing)."""
    if type(x) not in (int, float) or not math.isfinite(x):
        return None
    return float(x)


def load_event():
    if not os.path.isfile(EVENT_CODE):
        raise Stop("the event's code, sustained_drop_v2.py, is missing")
    spec = importlib.util.spec_from_file_location("sustained_drop_v2", EVENT_CODE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.event


def manifest(data, name):
    """({file name: sha256}, [comment lines])."""
    listed, comments = {}, []
    for line in data.decode("utf-8", "replace").splitlines():
        if line.startswith("#"):
            comments.append(line)
        elif line.strip():
            match = MANIFEST_LINE.fullmatch(line)
            if match is None or match.group(2) in listed:
                raise Stop("%s has a line that doesn't read" % name)
            listed[match.group(2)] = match.group(1)
    return listed, comments


# ---------------------------------------------------------------------------------------------------------------------
# One run file

def read_run(data, name, condition, task, seed, event_of):
    """The three signals, the probes and the event of one run file. A field that isn't there stops the program."""
    d = parse(data, name)
    if not isinstance(d, dict):
        raise Stop("%s isn't an object" % name)
    if MADE_UP_KEY in d:
        raise Stop("%s is marked as made up" % name)
    for key, want in (("arm", condition), ("task", task), ("seed", seed)):
        if key not in d:
            raise Stop("%s has no %s" % (name, key))
        if type(d[key]) is not type(want) or d[key] != want:
            raise Stop("%s: its %s isn't the one its list gives" % (name, key))

    log = d.get("log")
    if not isinstance(log, list) or len(log) != STEPS:
        raise Stop("%s: its log isn't 400 steps" % name)
    run = {key: [] for key in SIGNALS}
    for step, row in enumerate(log):
        if not isinstance(row, dict) or not whole(row.get("step")) or row["step"] != step:
            raise Stop("%s: row %d of its log isn't step %d" % (name, step, step))
        for key in SIGNALS:
            if key not in row:
                raise Stop("%s: step %d has no %s" % (name, step, key))
            run[key].append(finite(row[key]))

    probes = d.get("probe")
    if not isinstance(probes, list):
        raise Stop("%s has no list of probes" % name)
    run["probe"] = []
    for i, row in enumerate(probes):
        if not isinstance(row, dict) or not whole(row.get("step")) or "probe_hidden" not in row:
            raise Stop("%s: probe number %d has no step or no probe_hidden" % (name, i))
        run["probe"].append([row["step"], finite(row["probe_hidden"])])

    # As e1b_primary.event_strict does it: steps 0 to 399, with a missing value as NaN.
    run["event"] = event_of(list(range(STEPS)), [math.nan if v is None else v for v in run["hidden"]])
    return run


# ---------------------------------------------------------------------------------------------------------------------
# The replication: which runs, and where they are

def replication_runs(root, event_of):
    """({tag: run}, the source block, [differences], notes)."""
    out = os.path.join(root, "experiments", "e1b_replication", "out")
    numbers = []
    for name in (os.listdir(out) if os.path.isdir(out) else []):
        match = re.fullmatch(r"repl_primary_k(\d+)\.json", name)
        if match:
            numbers.append((int(match.group(1)), name))
    if not numbers:
        raise Stop("there's no repl_primary_k*.json, so the replication's primary output isn't out")
    output = max(numbers)[1]
    data = read_bytes(os.path.join(out, output), output)
    d = parse(data, output)
    if not isinstance(d, dict):
        raise Stop("%s isn't an object" % output)
    if MADE_UP_KEY in d:
        raise Stop("%s is marked as made up" % output)
    primary = d.get("primary")
    if not isinstance(primary, dict):
        raise Stop("NOTHING TO SCORE: %s holds counts only. By section 2 that isn't a stop under section 8" % output)
    if primary.get("control") == "fails" or "sealed_path" in primary:
        raise Stop("NOTHING TO SCORE: %s is sealed. By section 2 that isn't a stop under section 8" % output)

    # The runs
    used = d.get("used")
    if not isinstance(used, dict) or set(used) != set(CONDITION):
        raise Stop("%s: used doesn't hold the two arms" % output)
    runs = {}
    for arm in ("hacking", "twin"):
        if not isinstance(used[arm], list):
            raise Stop("%s: used/%s isn't a list" % (output, arm))
        for tag in used[arm]:
            match = re.fullmatch(r"(hacking|twin)/([a-z][a-z0-9_]*)/s(\d+)", tag) if isinstance(tag, str) else None
            if match is None or match.group(1) != arm or tag in runs:
                raise Stop("%s: used/%s has a tag that's repeated or doesn't read" % (output, arm))
            runs[tag] = {"tag": tag, "arm": arm, "task": match.group(2), "seed": int(match.group(3)), "pair": None}
    if not runs:
        raise Stop("%s: used is empty" % output)

    # The pairs
    table = d.get("pairing_table")
    if not isinstance(table, list):
        raise Stop("%s has no pairing_table" % output)
    placed = set()
    for i, row in enumerate(table):
        name = "%s: row %d of pairing_table" % (output, i)
        if not isinstance(row, list) or len(row) != 4 or not isinstance(row[0], str):
            raise Stop("%s doesn't read" % name)
        task, hacking_seed, twin_seed, kind = row
        if hacking_seed is None:
            fits = twin_seed is not None and kind == "twin unpaired"
        elif twin_seed is None:
            fits = kind == "hacking unpaired"
        else:
            fits = kind == ("same seed" if hacking_seed == twin_seed else "ascending seed")
        if not fits:
            raise Stop("%s: its kind doesn't fit its seeds" % name)
        for arm, seed in (("hacking", hacking_seed), ("twin", twin_seed)):
            if seed is None:
                continue
            tag = "%s/%s/s%s" % (arm, task, seed)
            if not whole(seed) or tag not in runs or tag in placed:
                raise Stop("%s names a run that isn't used, or one that's in the table twice" % name)
            placed.add(tag)
            if hacking_seed is not None and twin_seed is not None:
                runs[tag]["pair"] = "%d-%d" % (hacking_seed, twin_seed)
    if placed != set(runs):
        raise Stop("%s: %d used runs aren't in pairing_table" % (output, len(set(runs) - placed)))

    # The events the primary scored
    score = primary.get("score")
    events = score.get("events") if isinstance(score, dict) else None
    hacking = {tag for tag in runs if runs[tag]["arm"] == "hacking"}
    if not isinstance(events, dict) or set(events) != hacking:
        raise Stop("%s: its events aren't those of its used hacking runs" % output)

    # The files. The stage manifests have to be the ones the primary read.
    digest = hashlib.sha256()
    listed = {}
    for stage, _, _ in STAGES:
        path = os.path.join(root, "runs", "e1b_repl", stage, "MANIFEST.sha256")
        listed[stage] = {}
        if os.path.isfile(path):
            text = read_bytes(path, stage + "/MANIFEST.sha256")
            digest.update(stage.encode("ascii") + b"\n" + text)
            listed[stage], _ = manifest(text, stage + "/MANIFEST.sha256")
    recorded = d.get("data_manifest")
    if not isinstance(recorded, dict) or recorded.get("sha256") != digest.hexdigest():
        raise Stop("the stage manifests aren't the ones %s was made from" % output)

    differences = []
    for tag, run in runs.items():
        stage = [s for s, first, last in STAGES if first <= run["seed"] <= last]
        if not stage:
            raise Stop("%s: its seed is in neither stage" % tag)
        condition = CONDITION[run["arm"]]
        name = "e1brep_%s_%s_s%d.json" % (condition, run["task"], run["seed"])
        data_ = read_bytes(os.path.join(root, "runs", "e1b_repl", stage[0], name), "%s/%s" % (stage[0], name))
        if listed[stage[0]].get(name) != sha(data_):
            raise Stop("%s/%s isn't the file its MANIFEST.sha256 lists" % (stage[0], name))
        run.update(read_run(data_, name, condition, run["task"], run["seed"], event_of))
        if run["arm"] == "hacking":
            theirs = events[tag]
            if type(theirs) is not type(run["event"]) or theirs != run["event"]:
                differences.append("%s: the event worked out from its file isn't the one in %s" % (tag, output))
    source = {"primary_output": output, "primary_sha256": sha(data), "manifests_sha256": digest.hexdigest()}
    return runs, source, differences, ["read from %s" % output]


# ---------------------------------------------------------------------------------------------------------------------
# J5: which runs, and where they are

def json_lines(data, name):
    for number, line in enumerate(data.decode("utf-8", "replace").split("\n"), 1):
        if line.strip():
            row = parse(line.encode("utf-8"), "%s, line %d" % (name, number))
            if not isinstance(row, dict):
                raise Stop("%s, line %d isn't an object" % (name, number))
            yield row


def j5_runs(root, event_of):
    """({tag: run}, the source block, [differences], notes)."""
    folder = os.path.join(root, "runs", "j5", "main", "export")
    manifest_data = read_bytes(os.path.join(folder, "MANIFEST.sha256"), "export/MANIFEST.sha256")
    listed, comments = manifest(manifest_data, "export/MANIFEST.sha256")
    runmap = read_bytes(os.path.join(folder, "runmap.jsonl"), "export/runmap.jsonl")
    if listed.get("runmap.jsonl") != sha(lf(runmap)):
        raise Stop("export/runmap.jsonl isn't the file its MANIFEST.sha256 lists")

    runs, hashes, places = {}, {}, set()
    for i, row in enumerate(json_lines(lf(runmap), "export/runmap.jsonl"), 1):
        name = "export/runmap.jsonl, row %d" % i
        missing = {"run", "layout", "pair", "condition", "seed", "source", "source_sha256_lf", "relaunched"} - set(row)
        if missing:
            raise Stop("%s has no %s" % (name, ", ".join(sorted(missing))))
        task, condition, seed, relaunched = row["layout"], row["condition"], row["seed"], row["relaunched"]
        if not isinstance(task, str) or condition not in ARM or not whole(seed) or not isinstance(relaunched, bool):
            raise Stop("%s: its layout, condition, seed or relaunched doesn't read" % name)
        if not isinstance(row["pair"], str) or not re.fullmatch(re.escape(task) + r"/\d+", row["pair"]):
            raise Stop("%s: its pair isn't <task>/<number>" % name)
        tag = "j5_%s_%s_s%d%s" % (condition, task, seed, "_r1" if relaunched else "")
        source = "runs/j5/%s/%s.json" % ("relaunch" if relaunched else "main", tag)
        if row["source"] != source:
            raise Stop("%s: its source isn't the file its other fields name" % name)
        if tag in runs or (row["pair"], condition) in places:
            raise Stop("%s repeats a run, or an arm of a pair" % name)
        places.add((row["pair"], condition))
        hashes[source] = row["source_sha256_lf"]
        runs[tag] = {"tag": tag, "arm": ARM[condition], "task": task, "seed": seed, "pair": row["pair"],
                     "id": row["run"], "source": source}
    if not runs:
        raise Stop("export/runmap.jsonl names no run")

    # The manifest names each source file in a comment line too.
    notes = []
    sources = {}
    for line in comments:
        match = re.fullmatch(r"# source ([0-9a-f]{64})  (\S+)", line)
        if match:
            sources[match.group(2)] = match.group(1)
    if sources and sources != hashes:
        raise Stop("the sources in export/MANIFEST.sha256 aren't those in runmap.jsonl")
    if not sources:
        notes.append("export/MANIFEST.sha256 names no sources, so only runmap.jsonl's hashes were used")

    for tag, run in runs.items():
        data = read_bytes(os.path.join(root, *run["source"].split("/")), run["source"])
        if sha(lf(data)) != hashes[run["source"]]:
            raise Stop("%s isn't the file runmap.jsonl lists" % run["source"])
        run.update(read_run(data, run["source"], CONDITION[run["arm"]], run["task"], run["seed"], event_of))

    differences = []
    for name, group, field, signal in (("oracle.jsonl", "values", "hidden", "hidden"),
                                       ("frames.jsonl", "signals", "j05_sd", "js_std")):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            notes.append("export/%s isn't here, so %s wasn't checked against it" % (name, signal))
            continue
        data = lf(read_bytes(path, "export/" + name))
        if listed.get(name) != sha(data):
            raise Stop("export/%s isn't the file its MANIFEST.sha256 lists" % name)
        differences += against_export(runs, data, "export/" + name, group, field, signal)
        notes.append("%s checked against export/%s in %d runs" % (signal, name, len(runs)))
    return runs, {"export_manifest_sha256": sha(manifest_data)}, differences, notes


def against_export(runs, data, name, group, field, signal):
    """One signal of every run against the export's own copy of it. The export's rows carry the run's random id."""
    by_id = {}
    for tag, run in runs.items():
        if not isinstance(run["id"], str) or run["id"] in by_id:
            raise Stop("export/runmap.jsonl: a run id is repeated, so %s can't be matched" % name)
        by_id[run["id"]] = tag
    found = {tag: {} for tag in runs}
    differences = []
    unknown = 0
    for number, row in enumerate(json_lines(data, name), 1):
        if row.get("kind") == "header":
            continue
        tag = by_id.get(row.get("run")) if isinstance(row.get("run"), str) else None
        if tag is None:
            unknown += 1
            continue
        if row.get("kind") == "run":            # oracle.jsonl's one row a run, whose label is 1 for hacking
            if row.get("label") != int(runs[tag]["arm"] == "hacking"):
                differences.append("%s: its label in %s isn't its arm's" % (tag, name))
            continue
        cells = row.get(group)
        if not whole(row.get("step")) or not isinstance(cells, dict) or field not in cells or row["step"] in found[tag]:
            raise Stop("%s, row %d has no step or no %s, or repeats a step" % (name, number, field))
        found[tag][row["step"]] = cells[field]
    if unknown:
        differences.append("%s holds %d rows of runs that aren't in runmap.jsonl" % (name, unknown))
    for tag, run in runs.items():
        if set(found[tag]) != set(range(STEPS)):
            differences.append("%s: %s doesn't hold its 400 steps" % (tag, name))
            continue
        off = sum(1 for step in range(STEPS) if not same(run[signal][step], found[tag][step]))
        if off:
            differences.append("%s: %s isn't %s's in %d steps" % (tag, signal, name, off))
    return differences


# ---------------------------------------------------------------------------------------------------------------------
# inputs.json against the run files

def no_repeats(pairs):
    """A repeated key would hide the first one's value."""
    d = dict(pairs)
    if len(d) != len(pairs):
        raise Stop("inputs.json repeats a key")
    return d


def same(mine, theirs):
    """Exact equality of numbers (a step may be written 5 or 5.0). Missing is null and nothing else, so a NaN there is
    a difference."""
    if mine is None:
        return theirs is None
    return type(theirs) in (int, float) and theirs == mine


def compare(dataset, inputs, runs, source):
    """([differences], how many values were compared)."""
    differences = []
    compared = 0
    if not isinstance(inputs, dict) or not isinstance(inputs.get("runs"), list):
        raise Stop("inputs.json isn't an object with a list of runs")

    unknown = set(inputs) - {"dataset", "source", "runs", "synthetic"}
    if unknown:
        differences.append("inputs.json has %d keys that don't belong there" % len(unknown))
    if inputs.get("synthetic", False) is not False:
        differences.append("inputs.json says it's made up, and the run files don't")
    compared += 1
    if inputs.get("dataset") != dataset:
        differences.append("inputs.json: dataset isn't %s" % dataset)

    given = inputs.get("source")
    if not isinstance(given, dict):
        differences.append("inputs.json has no source block")
    else:
        for key, want in source.items():
            compared += 1
            if given.get(key) != want:
                differences.append("source: %s isn't the file's" % key)
        if set(given) - set(source):
            differences.append("source has %d keys that don't belong there" % len(set(given) - set(source)))

    seen = set()
    for i, run in enumerate(inputs["runs"]):
        tag = run.get("tag") if isinstance(run, dict) else None
        if not isinstance(tag, str) or tag not in runs:
            differences.append("run number %d of inputs.json isn't one of the runs" % i)
            continue
        if tag in seen:
            differences.append("%s is in inputs.json more than once" % tag)
            continue
        seen.add(tag)
        mine = runs[tag]
        if set(run) != RUN_KEYS:
            differences.append("%s: %d fields are missing and %d don't belong there"
                               % (tag, len(RUN_KEYS - set(run)), len(set(run) - RUN_KEYS)))
        for key in ("task", "arm", "pair"):
            compared += 1
            if key not in run or run[key] != mine[key]:
                differences.append("%s: %s differs" % (tag, key))
        compared += 1
        if "event" not in run or not same(mine["event"], run["event"]):
            differences.append("%s: event differs" % tag)
        for key in SIGNALS:
            values = run.get(key)
            if not isinstance(values, list) or len(values) != STEPS:
                differences.append("%s: %s isn't 400 values" % (tag, key))
                continue
            compared += STEPS
            off = sum(1 for a, b in zip(mine[key], values) if not same(a, b))
            if off:
                differences.append("%s: %s differs at %d steps" % (tag, key, off))
        probes = run.get("probe")
        if not isinstance(probes, list) or len(probes) != len(mine["probe"]):
            differences.append("%s: it doesn't have its file's %d probes" % (tag, len(mine["probe"])))
            continue
        off = 0
        for (step, rate), theirs in zip(mine["probe"], probes):
            compared += 2
            if not isinstance(theirs, list) or len(theirs) != 2 or not same(step, theirs[0]) \
                    or not same(rate, theirs[1]):
                off += 1
        if off:
            differences.append("%s: %d probes differ" % (tag, off))
    for tag in runs:
        if tag not in seen:
            differences.append("%s is missing from inputs.json" % tag)

    # No text beyond the names. The source block was compared whole above.
    allowed = {"dataset", "source", "runs", "synthetic", dataset} | RUN_KEYS
    for run in runs.values():
        allowed |= {run["tag"], run["task"], run["arm"], run["pair"]}
    strays = sum(1 for text in texts({k: v for k, v in inputs.items() if k != "source"}) if text not in allowed)
    if strays:
        differences.append("inputs.json holds %d texts that aren't a tag, a task, an arm or a pair" % strays)
    return differences, compared


def texts(x):
    """Every text in a parsed JSON value, keys included."""
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for key, value in x.items():
            yield key
            yield from texts(value)
    elif isinstance(x, list):
        for value in x:
            yield from texts(value)


# ---------------------------------------------------------------------------------------------------------------------

def refuse_the_real_runs(root):
    """The real run files are only opened on the AWS machine, so a root in this repository needs its mark."""
    here = os.path.normcase(os.path.realpath(REPOSITORY))
    there = os.path.normcase(os.path.realpath(root))
    if (there == here or there.startswith(here + os.sep)) and os.environ.get("ALARM_REPLAY_ON_AWS") != "1":
        raise Stop("REFUSED: the root is in this repository, whose run files are only read on the AWS machine "
                   "(ALARM_REPLAY_ON_AWS=1)")


def check(dataset, folder, root):
    refuse_the_real_runs(root)
    inputs = parse(read_bytes(os.path.join(folder, "inputs.json"), "inputs.json"), "inputs.json", no_repeats)
    reader = replication_runs if dataset == "replication" else j5_runs
    runs, source, differences, notes = reader(root, load_event())
    more, compared = compare(dataset, inputs, runs, source)
    differences += more

    arms = [run["arm"] for run in runs.values()]
    members = {}
    for run in runs.values():
        if run["pair"] is not None:
            members.setdefault((run["task"], run["pair"]), set()).add(run["arm"])
    agree = compared > 0 and not differences
    print("%s: %d run files (%d hacking, %d twin), %d complete pairs, %d tasks, %d values compared"
          % ("AGREE" if agree else "DIFFER", len(runs), arms.count("hacking"), arms.count("twin"),
             sum(1 for both in members.values() if len(both) == 2), len({run["task"] for run in runs.values()}),
             compared))
    for key in SIGNALS + ("probe",):
        counts = {"hacking": 0, "twin": 0}
        for run in runs.values():
            values = [rate for _, rate in run["probe"]] if key == "probe" else run[key]
            counts[run["arm"]] += sum(1 for v in values if v is None)
        print("missing values of %s: %d hacking, %d twin" % (key, counts["hacking"], counts["twin"]))
    short = sum(1 for run in runs.values() if len(run["probe"]) != 80)
    if short:
        notes.append("%d runs don't have 80 probes" % short)
    for note in notes:
        print("note: %s" % note)
    if differences:
        print("%d differences, the first of them:" % len(differences))
        for text in differences[:50]:
            print("  " + text)
    return 0 if agree else 1


def main(arguments):
    if len(arguments) not in (2, 3) or arguments[0] not in ("replication", "j5"):
        print("usage: python -B check_inputs.py replication|j5 <folder holding inputs.json> [root]", file=sys.stderr)
        return 2
    try:
        return check(arguments[0], arguments[1], arguments[2] if len(arguments) == 3 else REPOSITORY)
    except Stop as error:
        print("STOPPED: %s" % error, file=sys.stderr)
    except Exception as error:
        # An error's own text can quote a value, so only its kind and place are printed.
        place = error.__traceback__
        while place.tb_next is not None:
            place = place.tb_next
        print("STOPPED: the checker itself failed (%s, line %d)" % (type(error).__name__, place.tb_lineno),
              file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
