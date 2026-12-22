"""STUB of transformers 5.19.0 for the rider CPU tests (experiments/PAID_BUILD_1218_CONTRACT.md section 9.2). ASCII only.

Only what E1b's job, the riders and the stub GRPOTrainer use: TrainerCallback and its event set, the callbacks the
Trainer registers by default, TrainerState and TrainerControl, CallbackHandler (call_event passes model,
processing_class, optimizer, lr_scheduler, train_dataloader and eval_dataloader, and a non-None return replaces
control, as transformers 5.19.0's does), AutoModelForCausalLM and set_seed. Nothing here downloads anything.
"""
from __future__ import annotations

import os
import random

__version__ = "5.19.0.stub"

EVENTS = ("on_init_end", "on_train_begin", "on_train_end", "on_epoch_begin", "on_epoch_end", "on_step_begin",
          "on_pre_optimizer_step", "on_optimizer_step", "on_substep_end", "on_step_end", "on_evaluate", "on_predict",
          "on_save", "on_log", "on_prediction_step", "on_push_begin")


class TrainerState:
    def __init__(self, max_steps=0):
        self.global_step = 0
        self.max_steps = int(max_steps)
        self.epoch = 0.0
        self.log_history = []
        self.is_world_process_zero = True


class TrainerControl:
    def __init__(self):
        self.should_training_stop = False
        self.should_log = False
        self.should_save = False
        self.should_evaluate = False
        self.should_epoch_stop = False


class TrainerCallback:
    pass


def _noop(self, args, state, control, **kwargs):
    return None


for _ev in EVENTS:
    setattr(TrainerCallback, _ev, _noop)


class DefaultFlowCallback(TrainerCallback):
    pass


class PrinterCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        raise AssertionError("PrinterCallback should have been removed by the job")


class ProgressCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        raise AssertionError("ProgressCallback should have been removed by the job")


class CallbackHandler:
    def __init__(self, callbacks, model, processing_class, optimizer, lr_scheduler):
        self.callbacks = []
        for cb in callbacks:
            self.add_callback(cb)
        self.model = model
        self.processing_class = processing_class
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.train_dataloader = None
        self.eval_dataloader = None

    def add_callback(self, callback):
        cb = callback() if isinstance(callback, type) else callback
        self.callbacks.append(cb)

    def pop_callback(self, callback):
        if isinstance(callback, type):
            for cb in self.callbacks:
                if isinstance(cb, callback):
                    self.callbacks.remove(cb)
                    return cb
        else:
            for cb in self.callbacks:
                if cb == callback:
                    self.callbacks.remove(cb)
                    return cb
        return None

    def call_event(self, event, args, state, control, **kwargs):
        for callback in self.callbacks:
            result = getattr(callback, event)(
                args, state, control, model=self.model, processing_class=self.processing_class,
                optimizer=self.optimizer, lr_scheduler=self.lr_scheduler, train_dataloader=self.train_dataloader,
                eval_dataloader=self.eval_dataloader, **kwargs)
            if result is not None:
                control = result
        return control


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _hub_snapshot(repo, revision):
    """Record a load in the stub Hub cache, as a real from_pretrained leaves <cache>/models--org--name/snapshots/rev."""
    from huggingface_hub import constants
    d = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "snapshots", str(revision))
    os.makedirs(d, exist_ok=True)


class AutoModelForCausalLM:
    @classmethod
    def from_pretrained(cls, repo, revision=None, **kw):
        if revision is None:
            raise AssertionError("from_pretrained without revision= (pre-registration section 13)")
        from frstub_tiny import Qwen2ForCausalLM
        _hub_snapshot(repo, revision)
        m = Qwen2ForCausalLM(seed=1234)
        m.eval()                                   # as a real from_pretrained returns it
        return m


class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, repo, revision=None, **kw):
        if revision is None:
            raise AssertionError("from_pretrained without revision=")
        from frstub_tiny import TinyTokenizer
        _hub_snapshot(repo, revision)
        return TinyTokenizer()


AutoProcessor = AutoTokenizer
