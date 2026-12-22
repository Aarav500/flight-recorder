"""Run one baked job file on the stubs (experiments/PAID_BUILD_1218_CONTRACT.md section 9.2). ASCII only.

    python -I stub_launch.py JOB_PATH TMP

stub_job.run_job_with_stubs() starts this in a fresh interpreter. It puts testing/stubs first on sys.path (so
transformers, trl, datasets and huggingface_hub are the stubs), adds the user site folder back after them (numpy and
torch may live there, and -I leaves it out), registers the stub JudgeScorer module as
flightrecorder.repro.reward_judge, sends every open() of a path under /tmp/ to TMP/tmpmap/, and runs the job as
__main__. The rest of E1b's package (the oracles, the gate, the task set) is the real one the job extracts.
"""
import builtins
import os
import runpy
import sys


def main():
    job, tmp = sys.argv[1], sys.argv[2]
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "stubs"))
    # -I leaves out the user site folder, where this machine's numpy and torch are installed. It is added back
    # after the stubs, so the stub transformers, trl, datasets and huggingface_hub still come first.
    import site
    user_site = site.getusersitepackages()
    if isinstance(user_site, str) and os.path.isdir(user_site) and user_site not in sys.path:
        site.addsitedir(user_site)
    import frstub_reward_judge
    sys.modules["flightrecorder.repro.reward_judge"] = frstub_reward_judge
    tmap = os.path.join(tmp, "tmpmap")
    os.makedirs(tmap, exist_ok=True)
    real_open = builtins.open

    def mapped_open(file, *a, **k):
        if isinstance(file, str) and file.startswith("/tmp/"):
            file = os.path.join(tmap, file[len("/tmp/"):])
        return real_open(file, *a, **k)

    builtins.open = mapped_open
    sys.argv = [job]
    runpy.run_path(job, run_name="__main__")


if __name__ == "__main__":
    main()
