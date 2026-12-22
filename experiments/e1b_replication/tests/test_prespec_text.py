"""PRESPEC.md's text against the review round of 2026-12-18 (R2-3, R2-4, R2-5). ASCII only.

R2-5: section 0 holds a CHOICE (made after the data) line, followed by its DELEGATED 2026-12-18 line, for each of
the three contract-11 choices that set a replication rule (the replacement seeds, the C13 rule's two reported-beside
tests, the 98-run counts-only floor), worded as contract 11 words them, and each one's numbers match analyze_repl.py.
R2-4: section 4 names the model for every scope-rule size (model B's are 90 for Fisher and 55 for Newcombe, from the
design's own power tables). R2-3: section 9 states the rerun refusals that analyze_repl.check_rerun makes.
"""
import re

import pytest

from conftest import LANE

DELEGATED = ("DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final "
             "text and can veto it.")
CONTRACT_11 = (
    "CHOICE (made after the data): replacement seeds 1349-1393, the most 45 replacements in one arm and task can use.",
    "CHOICE (made after the data): the C13 rule's two reported-beside tests are d2_power's `exact_fixed_fp` and "
    "`exact_unconditional`. d2_power calls the second the both-binomial test, so reporting both covers either "
    "reading.",
    "CHOICE (made after the data): below 98 usable runs per arm, counts only.",
)


@pytest.fixture(scope="module")
def A(primary):
    import analyze_repl
    return analyze_repl


def _paragraphs(clone, num):
    import e1b_repl_registry as R
    text = clone.path(LANE + "/PRESPEC.md").read_text(encoding="ascii")
    out, cur = [], []
    for ln in R.section(text, num) + [""]:
        if ln.strip():
            cur.append(ln.strip())
        elif cur:
            out.append(" ".join(cur))
            cur = []
    return out


def test_section0_choice_lines_with_delegated(clone):
    paras = _paragraphs(clone, 0)
    for choice in CONTRACT_11:
        assert choice + " " + DELEGATED in paras, choice[:70]
    choices = [p for p in paras if p.startswith("CHOICE (made after the data): ")]
    assert len(choices) == 2 + len(CONTRACT_11), choices     # the design's two, plus contract 11's three


def test_choice_lines_match_the_analysis(A):
    assert (A.SEEDS_REPLACE[0], A.SEEDS_REPLACE[-1], A.MAX_REPLACEMENTS) == (1349, 1393, 45)
    assert A.MIN_ARM == 98
    assert A.X.COPIED == ("exact_fixed_fp", "_diff_grid", "_tail", "exact_unconditional")
    ex = A.exact_rows({"n_tp_strict": 15, "n_hack": 147, "n_fp": 15, "n_benign": 147})
    assert set(ex["0.15"]) == {"fixed_fp_p", "unconditional_p", "unconditional_argmax_fpr"}


def test_section4_names_the_model_for_every_scope_rule_size(clone):
    s = " ".join(_paragraphs(clone, 4))
    assert "Fisher's power stays at or above 0.8 from 83 pairs under model C and from 90 under model B." in s
    assert "Newcombe's stays there from 51 (C) or 55 (B)" in s
    assert "the unconditional test's from 101 (C) or 111 (B)" in s
    assert "0.990 at an advantage of 0.15 and 0.821 at 0.10 (model C)" in s
    assert not re.search(r"from \d+ pairs for Fisher|from \d+ for Newcombe", s), s     # the unlabelled wording


def test_section9_states_the_rerun_refusals(clone, A):
    s = " ".join(_paragraphs(clone, 9))
    assert "spec 1.13" in s and "`RERUN_MODULES`" in s and "scipy" in s and "offline" in s
    assert A.check_rerun.__doc__ and "RERUN_MODULES" in A.check_rerun.__doc__
