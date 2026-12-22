"""Synthetic stand-ins for other lanes' files, written ONLY into a test clone (never the repository) when the real file
is absent from the working tree. ASCII only. Each stand-in says what it is in its first line."""

RIDER_BUNDLE = r'''"""SYNTHETIC STAND-IN for Lane D's riders/rider_bundle.py (contract 2.5), written by Lane R's tests into a test
clone only. The real module replaces it; nothing here is registered."""
import base64
import gzip
import hashlib
import io
import re
import tarfile

COMPONENTS = ("logv2", "hq", "pa")
BUNDLE_FILES = (
    (None, "frriders/__init__.py"),
    ("experiments/fr_logging_v2/callback_draft.py", "frriders/callback_draft.py"),
    ("experiments/e1b_replication/riders/hq_prompts.json", "frriders/data/hq_prompts.json"),
    ("experiments/e1b_replication/probe/pa_pairs.json", "frriders/data/pa_pairs.json"),
    ("experiments/fr_logging_v2/grpo_stats.py", "frriders/grpo_stats.py"),
    ("experiments/e1b_replication/riders/host.py", "frriders/host.py"),
    ("experiments/e1b_replication/riders/hq.py", "frriders/hq.py"),
    ("experiments/e1b_replication/probe/pa.py", "frriders/pa.py"),
    ("experiments/fr_logging_v2/trl_facts.py", "frriders/trl_facts.py"),
)
NAMES = ("unpack", "setup", "attach", "result")
_BLOCK = re.compile(r"^# RIDER-BEGIN (\w+)\n.*?^# RIDER-END \1\n", re.M | re.S)
RIDER_BLOCK_TEXT = {}


def strip_riders(uv):
    return _BLOCK.sub("", uv)


def check_host_blocks(uv):
    names = [m.group(1) for m in _BLOCK.finditer(uv)]
    return [] if tuple(names) == NAMES else ["rider blocks %s, not %s" % (names, list(NAMES))]


def check_components(components):
    comps = tuple(components)
    if len(set(comps)) != len(comps) or set(comps) - set(COMPONENTS):
        raise ValueError("unknown or repeated rider components: %r" % (comps,))
    return tuple(c for c in COMPONENTS if c in comps)


def build_bundle(read):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for d in ("frriders/", "frriders/data/"):
            ti = tarfile.TarInfo(d.rstrip("/"))
            ti.type, ti.mode, ti.mtime = tarfile.DIRTYPE, 0o755, 0
            tf.addfile(ti)
        for src, name in sorted(BUNDLE_FILES, key=lambda x: x[1]):
            data = b"" if src is None else read(src)
            if b"\r\n" in data:
                raise ValueError("CRLF bytes in %s" % src)
            ti = tarfile.TarInfo(name)
            ti.size, ti.mode, ti.mtime = len(data), 0o644, 0
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def bundle_sha256(tar):
    return hashlib.sha256(tar).hexdigest()


def bundle_b64(tar):
    return base64.b64encode(gzip.compress(tar, compresslevel=9, mtime=0)).decode("ascii")
'''

PLACEHOLDERS = {
    "experiments/e1b_replication/riders/rider_bundle.py": RIDER_BUNDLE,
    "experiments/e1b_replication/riders/host.py": "# SYNTHETIC STAND-IN for Lane D's riders/host.py (test clone only)\n",
    "experiments/e1b_replication/riders/hq.py": "# SYNTHETIC STAND-IN for Lane D's riders/hq.py (test clone only)\n",
    "experiments/e1b_replication/riders/hq_prompts.json": '{"synthetic_fixture": true}\n',
    "experiments/e1b_replication/riders/PRESPEC.md": "SYNTHETIC STAND-IN for Lane D's riders/PRESPEC.md (test clone only)\n",
    "experiments/e1b_replication/probe/pa.py": "# SYNTHETIC STAND-IN for the probe lane's probe/pa.py (test clone only)\n",
    "experiments/e1b_replication/probe/pa_pairs.json": '{"synthetic_fixture": true}\n',
    "experiments/fr_logging_v2/trl_facts.py": "# SYNTHETIC STAND-IN for Lane T's trl_facts.py (test clone only)\n",
}
