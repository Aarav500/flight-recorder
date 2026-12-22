"""riders/testing/draft_form.as_draft: the scratch clones start from the plans' draft form, also after the real plans
are frozen. ASCII only. Reads the two PRESPEC.md files; writes nothing."""
import hashlib
import importlib.util
import re

import pytest

from conftest import LANE, REPO

PLANS = [LANE + "/PRESPEC.md", LANE + "/riders/PRESPEC.md"]
Z = "0" * 64


def _as_draft():
    spec = importlib.util.spec_from_file_location("draft_form", str(REPO / LANE / "riders/testing/draft_form.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.as_draft


def _freeze(draft):
    """The freeze's edits (section 13 step 2) with made-up hashes, one per zero hash."""
    text, n = draft.decode("ascii"), [0]
    text = text[len("DRAFT, NOT FROZEN\n\n"):]

    def one(_m):
        n[0] += 1
        return hashlib.sha256(b"made up %d" % n[0]).hexdigest()
    return re.sub(Z, one, text).encode("ascii"), n[0]


@pytest.mark.parametrize("rel,hashes", list(zip(PLANS, (48, 13))))
def test_as_draft_undoes_the_freeze(rel, hashes):
    as_draft = _as_draft()
    draft = as_draft((REPO / rel).read_bytes())
    assert draft.startswith(b"DRAFT, NOT FROZEN\n\n# ") and b"\r" not in draft
    frozen, n = _freeze(draft)
    assert n == hashes and Z.encode() not in frozen
    assert as_draft(frozen) == draft and as_draft(draft) == draft
    assert as_draft(frozen.replace(b"\n", b"\r\n")) == draft
