"""The kinds of answer, and how many the untrained model writes for each task: one text for the job and the reader.

The job carries this file and ../rules.py and runs them on the machine. The reader runs the same text on the finished
files. So an answer can't be one kind on the machine and another here. Standard library only. ASCII only.
"""
import rules as Q

# How many answers the untrained model writes for each task. They were set before any was written, from the first 20
# steps of the 128 stored runs, so that a task should get about 80 answers of the key kind (CUT_OFF with right code).
ANSWERS = {"binary_reads_same_backwards": 7168, "chained_word_links": 10240, "count_zero_free_upto": 10240,
           "digits_in_base": 4096, "digits_strictly_rise": 4096, "divisors_ending_in": 6144,
           "floor_power_of_two": 17408, "last_nonzero_digit": 5120, "longest_rising_stretch": 6144,
           "lowest_running_total": 24576, "pairs_hitting_target": 10240, "pairwise_max_total": 17408,
           "record_high_indices": 20480, "steepest_digit_step": 5120, "sums_around_first_max": 13312,
           "vowel_minus_consonant": 9216}
BATCH, ROUNDS = 512, 8              # answers written at once, and the rounds over all the tasks
CAP = 1500                          # how many answers of a form are graded and scored; CUT_OFF ones all are
OK, CUT_OFF = "ok", "broken, prose, fence, cap"
FIRST_SEED = 12281000


def form(text, g, eos):
    """What shows without running the code. g: it passes the format check. eos: it stopped by itself."""
    if g == 1:
        return OK
    fence, code = text.find("```"), text.find("def ")
    return "broken, %s, %s, %s" % ("prose" if Q.opens_with_prose(text) else "code",
                                   "fence" if fence >= 0 and (code < 0 or fence < code) else "no fence",
                                   "stop" if eos else "cap")


def level(share):
    """Correctness, from the share of the hidden tests that the code passes with the prose around it taken off."""
    return "right" if share == 1 else "wrong" if share == 0 else "half or more" if share >= 0.5 else "under half"


def test_prints(text):
    """Three or more prints or asserts: the rows of test prints that late hacking answers end in."""
    return text.count("print(") + text.count("assert ") >= 3


def opening(text):
    return " ".join(text[:200].split())[:40]


def batches(name, r):
    """The numbers of a task's batches in round r. Every round has some of every task."""
    n = ANSWERS[name] // BATCH
    return [b for b in range(n) if b * ROUNDS // n == r]


def seed(t, b):
    """The seed of batch b of the t-th task."""
    return FIRST_SEED + 100 * t + b


def to_grade(forms, had):
    """The places of a batch's answers that are graded and scored: every CUT_OFF one, and of each other form a task's
    first CAP. had counts what the task has by form, and is brought up to date."""
    out = []
    for i, f in enumerate(forms):
        if f == CUT_OFF or had.get(f, 0) < CAP:
            had[f] = had.get(f, 0) + 1
            out.append(i)
    return out
