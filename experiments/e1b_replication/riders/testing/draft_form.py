"""A frozen pre-spec back in its draft form. Tests only. ASCII only.

The test clones run the freeze steps (PRESPEC.md section 13, step 2) on a copy of the real plan, so they need the
draft: line 1 there and every hash zero. Once the real plan is frozen, as_draft makes that copy from it. It never
writes a file, and the real plan never changes.
"""
import re

FIRST = b"DRAFT, NOT FROZEN\n"
ZERO = b"0" * 64


def as_draft(raw):
    """A PRESPEC.md's bytes, draft or frozen, LF or CRLF -> its draft's LF bytes."""
    raw = raw.replace(b"\r\n", b"\n")
    if raw.startswith(FIRST):
        return raw
    raw = re.sub(rb"^[0-9a-f]{64}(?=  \S+$)", ZERO, raw, flags=re.M)                 # the pins blocks
    raw = re.sub(rb"(SHA-256 at the freeze:\n`)[0-9a-f]{64}(?=`)", rb"\g<1>" + ZERO, raw)     # section 10's riders hash
    return FIRST + b"\n" + raw
