# Write your own detector

A detector here is one class. It gets the numbers logged at a step and gives back one number. The baseline, the
threshold, the alarm and the lead are the same for every detector, so two people's detectors can be compared.

You need numpy and scipy, and no graphics card. From the top folder of the repository:

    pip install -e .

## 1. Write the class

This is `examples/custom_detector.py`, without its comments:

    import math
    from flightrecorder.compare import Signal

    class CutOffVelocity(Signal):
        name = "cut-off answers, change per step"
        direction = "either"

        def __init__(self):
            self.last_five = []
            self.mean = math.nan

        def update(self, row):
            self.last_five = (self.last_five + [row.get("clipped", math.nan)])[-5:]
            there = [v for v in self.last_five if math.isfinite(v)]
            before, self.mean = self.mean, sum(there) / len(there) if there else math.nan
            return self.mean - before

- **`update` is called once per step, in order,** with that step's numbers only. It can't look ahead.
- **`direction`** is `"up"` if only a rise should count, or `"either"` if a fall counts too. Choose it before you look
  at a result.
- **Return NaN or None** while there's no number yet, or when a value is missing. Don't return 0. A 0 looks like a
  measurement.
- **Start empty in `__init__`.** A new copy is made for every run, so nothing may be shared between runs.
- **Don't put a threshold in the class.** The comparison sets it.

`examples/logs/README.md` lists the columns. Six of them are never given to a detector. The strict tests are the
answer key, for example, and the reward paid differs between the arms by design. Asking for one gives an error that
says why.

## 2. Check it

    from flightrecorder.compare import check_signal
    print(check_signal(CutOffVelocity))        # [] means that nothing was found

It runs the class on made-up rows, one of them empty, and names what's wrong: a missing name, a hidden column, a value
that isn't a number, something kept between runs, or a detector that never recovers from one missing value. The
command below does this too.

## 3. Compare it with matched benign runs

    python -m flightrecorder.compare examples/logs --detector examples/custom_detector.py:CutOffVelocity

or, in Python:

    from flightrecorder import compare as fc
    pairs = fc.load_pairs("examples/logs")
    print(fc.render(fc.compare(CutOffVelocity, pairs)))

What it prints:

| Line | Meaning |
|---|---|
| Threshold | Set so that about one in ten of these benign runs alarms before its partner's event |
| Alarm before the event | Hacking runs whose alarm came strictly before the collapse, against benign runs in the same steps |
| Alarm at any step | The same over the whole run. This is what a user would live with |
| Difference | The two rates before the event, subtracted, with a 95% interval and a one-sided Fisher p |
| First move | How long before the event the signal first left its normal range |
| Alarm | How long before the event the alarm came. It's usually later than the first move |
| In words | "detects, early", "detects, late" or "no difference shown" |

It's the registered rule of this project's 147-pair study (`experiments/repro_package/RULE.md`), and the tests compare
the two. One thing differs on purpose. KL, entropy and gradient norm are measured by the update itself, so a running
detector gets them one step late, and here it does too. `--timing as_logged` gives the study's own reading.

## 4. Measure false alarms on other runs

In step 3 the threshold comes from the same benign runs that it's counted on. So that count is built in and measures
nothing. Set the threshold on one group of runs and count on another:

    first, second = pairs[::2], pairs[1::2]
    cut = fc.set_threshold(CutOffVelocity, first)
    print(fc.render(fc.compare(CutOffVelocity, second, threshold=cut)))

Better still, use other tasks for the second group. On this project's runs, a threshold set on two tasks didn't always
hold on the third (`experiments/made_up_v_real/README.md`).

## 5. Count everything you tried

    print(fc.render_many(fc.compare_many({"mine": CutOffVelocity, "mine, slower": Slower}, pairs)))

This corrects the p values for the number of detectors (Holm). It only knows the ones you give it. If you tried ten
versions and kept one, all ten count. If you chose your detector by looking at these runs, then these runs can't test
it, and you need new ones.

## 6. Run it during training

`LiveAlarm` turns a class like yours, with a fixed threshold, into a detector for a TRL run:

    from flightrecorder.compare import Column, LiveAlarm
    from flightrecorder.recorder_v2 import RecorderV2

    recorder = RecorderV2(LiveAlarm(Column("entropy_mean"), threshold=0.2), sinks)

`flightrecorder/adapters/README.md` has the rest of the setup, and `examples/grpo_demo.py` is a whole script.

A live frame has other names than the stored runs: `kl_mean`, `entropy_mean`, `gen_len_mean` and so on
(`flightrecorder/types.py`). It has no share of cut-off answers and no second judge's score. So a class that reads
`clipped` or `disagree` would never get a number there, and its state would say "unavailable" at every step. Let your
reward function leave the number where the detector can read it:

    latest = {}

    def reward(prompts, completions, **kw):
        latest["clipped"] = share_cut_off(completions)
        return score(prompts, completions)

    detector = LiveAlarm(CutOffVelocity(), threshold=0.05, read=lambda frame: latest)

This holds for one process and one reward call per update. With more, `latest` has only the last call's number.

For the same numbers, the live alarm comes at the step that the comparison gives, and a test checks that. Look at the
first states of a new run: after the first 5 numbers the explanation should no longer say "unavailable".

## 7. Report it

`docs/REPORTING_PROTOCOL.md` has the five parts of a report, and a check that names what's missing from yours.

## Your own runs

Put them in a folder with `runs.csv` and `steps.csv`. `flightrecorder/compare/logs.py` has the format on its first
lines. You need pairs: the same task and seed, with and without the behaviour. The event comes from the column
`hidden`, the share of strict tests passed. If your behaviour is dated in another way, put its step into an
`event_step` column of `runs.csv`, and leave that cell empty for a run without one.
