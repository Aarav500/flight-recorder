"""Copy the TRL 1.14.2 line ranges the J6 toy runs into trl_src/, or check an existing copy.

DESIGN CHECK helper. It reads the TRL wheel that E1b's lock pins and nothing else. It imports no part of TRL.

    python -X utf8 -B -I extract_trl.py <path to trl-1.14.2-py3-none-any.whl> [--check]

Steps: check the wheel's SHA-256 and size against experiments/e1b_uv.lock:1003; read the wheel's RECORD; check each
source file's sha256 against its RECORD entry; cut the line ranges below; remove each range's common leading
indentation (so no stored line passes 118 characters); and write trl_src/<name>.txt plus trl_src/fragments.json.
With --check it writes nothing and checks the stored fragments against the wheel instead. Either way it exits 1 on
any mismatch.
"""
import base64
import hashlib
import json
import os
import sys
import zipfile

WHEEL_NAME = "trl-1.14.2-py3-none-any.whl"
WHEEL_SHA256 = "bd97adb0284f2520ae8c5ebf243e2e4b3cbe50f09cb5964547e38dfc1d37694e"   # experiments/e1b_uv.lock:1003
WHEEL_BYTES = 927216                                                                 # experiments/e1b_uv.lock:1003
LOCK_CITE = "experiments/e1b_uv.lock:1003"

# (name, path in the wheel, first line, last line, what it does). Line numbers are 1-based and inclusive.
FRAGMENTS = [
    ("grpo_trainer_1676", "trl/trainer/grpo_trainer.py", 1676, 1676, "reward tensor allocated, default dtype"),
    ("grpo_trainer_1725", "trl/trainer/grpo_trainer.py", 1725, 1725, "a reward of None becomes NaN"),
    ("grpo_trainer_1732", "trl/trainer/grpo_trainer.py", 1732, 1732, "rewards stored as float32"),
    ("grpo_trainer_2559_2560", "trl/trainer/grpo_trainer.py", 2559, 2560, "loss mask and the dapo token count"),
    ("grpo_trainer_2825_2876", "trl/trainer/grpo_trainer.py", 2825, 2876, "group mean, SD, advantages, NaN to 0"),
    ("grpo_trainer_3098", "trl/trainer/grpo_trainer.py", 3098, 3098, "loss mask in the loss, with tool_mask"),
    ("grpo_trainer_3126_3130", "trl/trainer/grpo_trainer.py", 3126, 3130, "advantages to shape (B, 1)"),
    ("grpo_trainer_3136_3137", "trl/trainer/grpo_trainer.py", 3136, 3137, "old log-probs default to current"),
    ("grpo_trainer_3154_3191", "trl/trainer/grpo_trainer.py", 3154, 3191, "ratio, k3 KL times ratio, clipped loss"),
    ("grpo_trainer_3220_3221", "trl/trainer/grpo_trainer.py", 3220, 3221, "KL term added at beta"),
    ("grpo_trainer_3223", "trl/trainer/grpo_trainer.py", 3223, 3223, "train or eval mode"),
    ("grpo_trainer_3239_3244", "trl/trainer/grpo_trainer.py", 3239, 3244, "dapo reduction"),
    ("utils_981_1015", "trl/trainer/utils.py", 981, 1015, "nanstd"),
]

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "trl_src")


def _record_b64(data):
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")


def _dedent(lines):
    body = [ln for ln in lines if ln.strip()]
    n = min(len(ln) - len(ln.lstrip(" ")) for ln in body)
    for ln in body:
        assert ln[:n] == " " * n, "indentation is not spaces"
    return [ln[n:] if ln.strip() else "" for ln in lines], n


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    wheel, check = argv[1], "--check" in argv[2:]
    blob = open(wheel, "rb").read()
    problems = []
    if hashlib.sha256(blob).hexdigest() != WHEEL_SHA256 or len(blob) != WHEEL_BYTES:
        print("STOP: the wheel's SHA-256 or size doesn't match " + LOCK_CITE)
        return 1
    zf = zipfile.ZipFile(wheel)
    rec_name = [n for n in zf.namelist() if n.endswith(".dist-info/RECORD")]
    assert len(rec_name) == 1, rec_name
    record = {}
    for row in zf.read(rec_name[0]).decode("utf-8").splitlines():
        parts = row.rsplit(",", 2)
        if len(parts) == 3:
            record[parts[0]] = parts[1]
    manifest = {"wheel": WHEEL_NAME, "wheel_sha256": WHEEL_SHA256, "wheel_bytes": WHEEL_BYTES,
                "lock": LOCK_CITE, "record": rec_name[0],
                "license": "Apache-2.0, Copyright 2020-2026 The HuggingFace Team (header of each source file)",
                "fragments": []}
    for name, path, first, last, what in FRAGMENTS:
        data = zf.read(path)
        rec = record.get(path)
        if rec != _record_b64(data):
            problems.append("RECORD mismatch for " + path)
            continue
        text = data.decode("utf-8")
        assert "\r" not in text
        lines = text.split("\n")[first - 1:last]
        stored, n = _dedent(lines)
        frag = "\n".join(stored) + "\n"
        assert all(ord(ch) < 128 for ch in frag), name + " is not ASCII"
        fn = os.path.join(OUT, name + ".txt")
        if check:
            if not os.path.exists(fn) or open(fn, "rb").read() != frag.encode("ascii"):
                problems.append("stored fragment differs from the wheel: " + name)
        else:
            with open(fn, "wb") as fh:
                fh.write(frag.encode("ascii"))
        manifest["fragments"].append({
            "file": name + ".txt", "source": path, "first_line": first, "last_line": last,
            "indent_removed": n, "what": what, "record_sha256": rec,
            "source_sha256_hex": hashlib.sha256(data).hexdigest(),
            "fragment_sha256": hashlib.sha256(frag.encode("ascii")).hexdigest()})
    body = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    mf = os.path.join(OUT, "fragments.json")
    if check:
        if not os.path.exists(mf) or open(mf, "rb").read() != body.encode("ascii"):
            problems.append("fragments.json differs from what the wheel gives")
    else:
        with open(mf, "wb") as fh:
            fh.write(body.encode("ascii"))
    for p in problems:
        print("PROBLEM: " + p)
    print("%s: %d fragments, %d problems" % ("check" if check else "extract", len(FRAGMENTS), len(problems)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
