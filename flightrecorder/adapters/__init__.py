"""Trainer adapters convert trainer-native per-step data into a RolloutBatch and call
recorder.record(batch).

trl.py is the first TRL adapter, frozen. trl_v2.py is the one to use for new runs, and README.md here says what it
was tried with. verl and OpenRLHF adapters are intentionally NOT
built: they follow the exact same contract (map their per-step rollout dict to
RolloutBatch, call recorder.record), and their callback surfaces churn too often to carry
speculative stubs. The `Adapter` protocol in base.py is the single extension point.
"""
