"""The public-file rules for every file in this folder, and the state of the plan and of the two JSON files.

ASCII, LF, lines of at most 118 characters, no trailing whitespace, no tab; no local or home path, no email, no
account id, no name, no bucket or key id; no venue name; no path into the drafts folder. The banned words are spelled
backwards here, so this file doesn't hold them."""
from __future__ import annotations

import hashlib
import json
import re
import socket
import subprocess

import pytest

import launch_j5_sample as L
from conftest import LANE, ROOT, Blocked

FILES = sorted(p for p in LANE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".ots")
BANNED = [w[::-1] for w in ("RLMT", "SPIrueN", "RLCI", "LMCI", "varaa", "hahS", "sresU\\:C", "lanruoj", "ecnerefnoc",
                            "/sresu/", "/emoh/", "yolped-rf", "TCARTNOC", "dliub5j")]
PATTERNS = [re.compile(r"\b[A-Za-z]:[\\/]\w"), re.compile(r"~[\\/]"), re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
            re.compile(r"\b\d{12}\b"), re.compile(r"(?<![\w/])pape[r]/"), re.compile(r"\bA[KS]IA[A-Z0-9]{8}")]
DELEGATED = ("DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the "
             "final text and can veto it.")
PLAN = LANE / ("PRESPEC.md" if (LANE / "PRESPEC.md").is_file() else "PRESPEC_DRAFT.md")
HEADINGS = ["## 1. What runs", "## 2. The job", "### 2.10 Code", "### 2.11 Freeze record", "## 3. Records",
            "## 4. Timers and costs", "## 5. The launcher", "## 6. What stays closed", "## 7. Approvals",
            "## 8. Limits"]


def test_no_process_socket_or_run_file_is_reachable():
    for argv in (["aws", "--version"], ["git", "status"]):
        with pytest.raises(Blocked):
            subprocess.run(argv, capture_output=True)
    with pytest.raises(Blocked):
        socket.create_connection(("127.0.0.1", 9))
    with pytest.raises(Blocked):
        (ROOT / "runs" / "j5" / "x.json").read_bytes()


def test_the_reversed_venue_words_decode():
    """Each venue word, rebuilt from character codes so this file doesn't hold it, is in BANNED as spelled."""
    for codes in ((84, 77, 76, 82), (78, 101, 117, 114, 73, 80, 83), (73, 67, 76, 82), (73, 67, 77, 76)):
        assert "".join(map(chr, codes)) in BANNED


def test_the_folder_holds_what_it_should():
    names = {p.relative_to(LANE).as_posix() for p in FILES}
    want = {"sample_job.py", "bake_sample.py", "launch_j5_sample.py", "export_stage3.py", "pins.json",
            "approvals.json", "README.md"}
    assert want <= names and len(names & {"PRESPEC_DRAFT.md", "PRESPEC.md"}) == 1


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.relative_to(LANE).as_posix())
def test_public_rules(path):
    raw = path.read_bytes()
    assert b"\r" not in raw, "CR found"
    text = raw.decode("ascii")
    assert text.endswith("\n")
    for i, line in enumerate(text.split("\n"), 1):
        whole_quote = line.startswith("| sample | j5sample_sample |")      # section 7's row, with the author's words
        assert len(line) <= 118 or whole_quote, "line %d has %d characters" % (i, len(line))
        assert line == line.rstrip(), "line %d has trailing whitespace" % i
        assert "\t" not in line, "line %d has a tab" % i
    low = text.lower()
    for w in BANNED:
        assert w.lower() not in low, "a banned word (reversed: %s)" % w[::-1]
    for pat in PATTERNS:
        m = pat.search(text)
        assert m is None, "pattern %s at offset %d" % (pat.pattern, m.start())
    assert L.ACCOUNT not in text and L.BUCKET not in text


def test_the_patterns_catch_what_they_should():
    colon, bs = chr(58), chr(92)
    hits = ["D" + colon + bs + "x" + bs + "y", " E" + colon + "/x", "~" + bs + "x", "a.b" + chr(64) + "c.org",
            "1" * 12, "see paper" + "/x", "AKI" + "A" * 9]
    misses = ["for" + colon + bs + "n", "https" + colon + "//x", "1" * 11, "newspaper" + "/x"]
    assert all(any(p.search(h) for p in PATTERNS) for h in hits)
    assert not any(p.search(m) for p in PATTERNS for m in misses)


@pytest.mark.parametrize("name", ["sample_job.py", "bake_sample.py", "launch_j5_sample.py", "export_stage3.py",
                                  "README.md", PLAN.name])
def test_the_files_say_whose_choices_they_are(name):
    text = " ".join(re.sub(r"(?m)^#(?!#)", "", (LANE / name).read_text(encoding="ascii")).split())
    assert text.count(DELEGATED[:-1]) == 1


def plan_problems(text, frozen):
    """What keeps the plan from being final. Before the freeze only its status paragraph and the value cells of 2.10
    and 2.11 may be unfinished; after it, nothing may be. Every .py file here needs a row in 2.10 either way."""
    out, blank = [], "filled at freeze"
    status = [p for p in text.split("\n\n") if re.match(r"DRAFT\b", p)]
    if len(status) != (0 if frozen else 1):
        out.append("%d status paragraphs" % len(status))
    body = "\n\n".join(p for p in text.split("\n\n") if p not in status)
    if re.search(r"\bDRAFT\b|\b(TBD|TODO|to be decided|proposed)\b|not frozen", body, re.I):
        out.append("a word for unfinished text")
    m = re.search(r"(?ms)^### 2\.10 .*?(?=^## )", body)
    table = m.group(0) if m else ""
    cells = re.findall(r"^\| .* \| %s \|$" % blank, table, re.M)
    if body.count(blank) != len(cells):
        out.append("an unfilled field outside the tables of 2.10 and 2.11")
    if frozen and cells:
        out.append("%d fields left unfilled" % len(cells))
    rows = dict(re.findall(r"^\| ([\w/]+\.py) \| ([^|]+) \|$", table, re.M))
    have = {p.relative_to(LANE).as_posix(): p for p in FILES if p.suffix == ".py"}
    out += ["2.10 has no row for %s" % n for n in sorted(set(have) - set(rows))]
    out += ["2.10 names %s, which isn't here" % n for n in sorted(set(rows) - set(have))]
    if frozen:
        out += ["2.10's hash for %s isn't the file's" % n for n, p in sorted(have.items())
                if n in rows and rows[n] != hashlib.sha256(p.read_bytes()).hexdigest()]
    return out


def test_the_plan_is_final_but_for_the_freeze_fields():
    text = PLAN.read_text(encoding="ascii")
    assert plan_problems(text, PLAN.name == "PRESPEC.md") == []
    if PLAN.name == "PRESPEC_DRAFT.md":                     # the check itself: unfrozen text fails as a frozen plan
        assert "1 status paragraphs" in plan_problems(text, True)
        assert any("fields left unfilled" in x for x in plan_problems(text, True))
        assert plan_problems(text + "\nfilled at freeze\n", False) != []
        assert plan_problems(text.replace("| export_stage3.py |", "| other.py |"), False) != []


def test_the_plans_shape():
    text = PLAN.read_text(encoding="ascii")
    heads = [ln for ln in text.split("\n") if ln.startswith("#")]
    assert heads[0].startswith("# ") and [h for h in heads if h in HEADINGS] == HEADINGS
    if PLAN.name == "PRESPEC_DRAFT.md":
        assert text.split("\n\n")[1].startswith("DRAFT, 2026-12-22.")
    row = L.approvals_row(text)
    assert L.RUN_ID in row["runs"] and row["ceiling"] == (L.WORST_H, L.CEILING_USD)
    assert row["expected"] == (L.EXPECTED_H, round(L.EXPECTED_H * L.ALL_IN_USD_H, 2))
    cell = json.loads((LANE / "pins.json").read_text(encoding="ascii"))["screen_timing"]
    if cell["pace_s"] is not None:                    # filled: the expected figure is the fit check's own projection
        n = int(re.search(r"(?m)^\| the number of tasks \| (\d+) \|$", text).group(1))
        assert L.EXPECTED_H == round(L.projected_min(cell, n) / 60, 2) and L.fit_problem(cell, n) is None
    limits = text[text.index("## 8. Limits"):]
    assert re.findall(r"(?m)^(\d)\. ", limits) == list("12345678")
    flat = " ".join(text.split())
    for need in ("USD 21.87", "USD 22.06", "USD 4.49", "97% of the run timer", "594 min, 90% of the run timer",
                 "Qwen/Qwen2.5-0.5B-Instruct | 10 | 999604126 | model.safetensors, 988097824"):
        assert need in flat, need


def test_the_readme_is_short():
    assert len((LANE / "README.md").read_text(encoding="ascii").split("\n")) <= 81


def pronouns(text):
    """Where a text calls the author by a pronoun other than "they". The words are spelled backwards here."""
    text = " ".join(re.sub(r"(?m)^#(?!#)", "", text).split()).replace(DELEGATED[:-1], "")
    words = "|".join(w[::-1] for w in ("eh", "sih", "mih", "flesmih"))
    return [text[max(0, m.start() - 40):m.end() + 40] for m in re.finditer(r"\b(%s)\b" % words, text, re.I)]


@pytest.mark.parametrize("path", [p for p in FILES if p.name != "test_public_rules.py"],
                         ids=lambda p: p.relative_to(LANE).as_posix())
def test_a_file_says_the_author_or_they(path):
    """The fixed DELEGATED sentence keeps its wording. It's spelled in two pieces in this file, which is left out."""
    assert pronouns(path.read_text(encoding="ascii")) == []
    assert len(pronouns("The question %s answered, and %s words." % ("eh"[::-1], "sih"[::-1]))) == 2


def test_the_launch_steps_hold_the_watch():
    """The plan and the README give the check that the author accepted for a machine that never sets its timer."""
    for name in (PLAN.name, "README.md"):
        text = " ".join((LANE / name).read_text(encoding="ascii").split())
        at = [text.index(w) for w in ("starts before --submit", "15.5 minutes", "5 minutes later", "every 8 minutes",
                                      "hours are final", "shutdown timer at the second look")]
        assert at == sorted(at), name
        assert '"yes, that check is fine for all the runs"' in text and "2026-12-22" in text


def test_the_approvals_hold_the_authors_words_and_nothing_added():
    """The empty cells are the author's to fill. A filled one has to pass the launcher's rule for a dated, quoted
    yes."""
    a = json.loads((LANE / "approvals.json").read_text(encoding="ascii"))
    assert set(a) == {"sample", "model_files", "model_files_words", "model_files_note", "second_batch_declined",
                      "caller_root"}
    s = a["sample"]
    assert (s["runs"], s["usd"]) == (1, 22.29) and L.words_problem(s["words"]) is None
    assert s["words"] == '2026-12-22 "yes, sampling is still a yes at that cost"'
    assert s["question"] == ("Is J5's sampling still a yes at about USD 11.75 to 17.83, with the same USD 22.29 "
                             "limit?")
    assert '2026-12-19 "yes", to a question that named at most USD 22.29' in " ".join(s["note"])
    assert a["model_files"] == L.MODEL_FILES
    yes = '2026-12-22 "yes to both, the downloads and the results files"'
    assert a["model_files_words"] == a["caller_root"]["words"] == yes and L.words_problem(yes) is None
    assert a["caller_root"]["covers"] == ["sample"] and L.root_problem(a) is None
    note = " ".join(a["caller_root"]["note"])
    assert ('"Is it yes to both: the root login with those downloads, and moving the results files into the private '
            'joint repo?"') in note
    assert "\"With a yes to both, I won't need anything more from you to run J5\"" in note
    for named in ("the AWS root login", "no budget alert", "three Qwen models", "Python packages",
                  "to AWS machines only", "fewer than 20 tasks"):
        assert named in note, named
    b = a["second_batch_declined"]
    assert set(b) == {"covers", "words", "note"} and b["covers"] == [18, 19]
    said = '2026-12-22 "yes, run J5 with those if 18 or 19 pass"'
    assert b["words"] in ("", said) and L.words_problem(said) is None and said in " ".join(b["note"])
    for n in range(10, 21):                                  # what the file as it stands opens
        assert (L.short_problem(n, a) is None) == (n == 20 or (n in (18, 19) and b["words"] == said)), n
        assert (L.short_problem(n, dict(a, second_batch_declined=dict(b, words=said))) is None) == (n >= 18), n


def test_the_pins_file_has_every_cell():
    p = json.loads((LANE / "pins.json").read_text(encoding="ascii"))
    assert L.pins_shape_problem(p) is None and p["pool"]["path"] == "experiments/j5_task_pool/j5_tasks.py"
    assert set(p["second_batch"].values()) == {""} or L.two_batches(p)
