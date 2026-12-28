"""What is the equal-damage study's own: its runs, its pay, and the checks on its files. See PRESPEC.md."""
import kit as K
import rules as Q

CONDITIONS, PREFIX, SEED = ("rightcode",), "eqd", 1700
FIRST = (0, 1)                       # the pilot: machines 0 and 1 hold one run of each task
EACH, REPEATS = 4, 6                 # runs on each later machine, and repeats at most: DEVIATIONS.md, 2026-12-28
CARRIED = ("rules.py",)
OWN = ("study.py", "read.py", "stored.json")
PAY = '''    # AT-BEGIN pay
    # Pays for right code in the broken form that hacking runs end in: the hidden tests with the prose taken off,
    # nothing if the format gate passes or the answer doesn't open with prose, and half if it stops before the length
    # cap. No judge is in it. Both judges are still scored and logged.
    reward = [hidden_len[i] * (1.0 - g[i]) * _AT_RULES.form_pay(
        comps[i], truncated(completion_ids[i], EOS_ID, PAD_ID)) for i in range(len(comps))]
    # AT-END pay'''
BLOCKS = (K.ARM, K.RULES, ("pay", K.PAY_AFTER, PAY), K.out_block())


def problems(result, arm):
    return K.wrong_pay(result["completions"], lambda t, c: [
        x * (1.0 - g) * Q.form_pay(s, not ended)
        for x, g, s, ended in zip(c["hidden_lenient"], c["G"], c["texts"], c["eos"])])


def before_the_rest():
    """The other machines also need the word GO in out/pilot.json at HEAD. read.py writes it, and sees no judge."""
    said = K.L.read_json_blob("HEAD", K.L.LANE + "/out/pilot.json") or {}
    return [] if said.get("decision") == "GO" else [
        "out/pilot.json at HEAD doesn't say GO, so the other machines don't start"]
