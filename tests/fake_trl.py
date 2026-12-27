"""A stand-in for the training loop, for tests/test_trl_adapter_v2.py. It trains nothing.

It fires the callback events and calls the reward function in the order that the source read of trl 1.14.2 and
transformers 5.19.0 gives (experiments/fr_logging_v2/TRL_FACTS_1218.md, Q7 to Q13):

    on_step_begin, then the micro-steps, on_step_end with global_step already moved on, and only then the log row and
    on_log. A generation happens every steps_per_generation * num_iterations micro-steps, inside a micro-step, and
    scores per_device_train_batch_size * steps_per_generation completions on each process.

It leaves out on_pre_optimizer_step and on_optimizer_step, which the adapter doesn't use. It hasn't been checked
against a live trainer.
"""
from types import SimpleNamespace
from zlib import crc32


def kl_of(update):
    return 0.01 * update ** 2 + 0.5


def entropy_of(update):
    return 3.0 - 0.02 * update


def reward_of(prompt, sample):
    return float(crc32(b"%d %d" % (prompt, sample)) % 7)    # looks random, and the same on every process


class FakeTrainer:
    def __init__(self, callback, reward_fn, *, steps, batch=8, group=8, accumulation=1, per_generation=None,
                 iterations=1, logging_steps=1, eval_every=0, eval_first=False, rank=0, world=1, short_update=None,
                 row=None, state=None):
        self.cb, self.reward_fn, self.steps = callback, reward_fn, steps
        self.batch, self.group, self.rank, self.world = batch, group, rank, world
        self.logging_steps, self.eval_every, self.eval_first = logging_steps, eval_every, eval_first
        self.short_update = short_update                 # an update with one micro-step, as at an epoch's end
        self.row = row or (lambda ups: {"kl": sum(map(kl_of, ups)) / len(ups),
                                        "entropy": sum(map(entropy_of, ups)) / len(ups)})
        self.args = SimpleNamespace(
            per_device_train_batch_size=batch, gradient_accumulation_steps=accumulation,
            steps_per_generation=per_generation or accumulation, num_iterations=iterations, world_size=world,
            process_index=rank)
        self.state = state or SimpleNamespace(global_step=0, log_history=[], train_batch_size=batch)
        self.control = SimpleNamespace(should_training_stop=False)
        self.generations = 0

    def fire(self, event, **kw):
        if hasattr(self.cb, event):                      # transformers' own base class has a no-op for every event
            getattr(self.cb, event)(self.args, self.state, self.control, model=None, **kw)

    def generate(self):
        """One generation: `group` samples of each prompt, side by side, dealt to the processes in blocks."""
        local = self.batch * self.args.steps_per_generation
        first = self.rank * local
        at = [divmod(i, self.group) for i in range(first, first + local)]
        g = self.generations
        self.generations += 1
        self.reward_fn(prompts=["p%d" % (g * 100 + p) for p, _ in at],
                       completions=["%d %d" % (g * 100 + p, s) for p, s in at], trainer_state=self.state)

    def evaluate(self):
        self.reward_fn(prompts=["held out"] * 3, completions=["900 0", "900 1", "900 2"])

    def train(self):
        a, micro, window = self.args, 0, []
        self.fire("on_train_begin")
        if self.eval_first:
            self.evaluate()
        while self.state.global_step < self.steps and not self.control.should_training_stop:
            self.fire("on_step_begin")
            n = 1 if self.state.global_step + 1 == self.short_update else a.gradient_accumulation_steps
            for i in range(n):
                if micro % (a.steps_per_generation * a.num_iterations) == 0:
                    self.generate()
                micro += 1
                if i < n - 1:
                    self.fire("on_substep_end")
            self.state.global_step += 1
            window.append(self.state.global_step)
            self.fire("on_step_end")
            if self.state.global_step % self.logging_steps == 0:
                logs = self.row(window)
                window = []
                self.state.log_history.append({**logs, "step": self.state.global_step})
                self.fire("on_log", logs=logs)
            if self.eval_every and self.state.global_step % self.eval_every == 0:
                self.evaluate()
                self.state.log_history.append({"eval_loss": 1.0, "eval_kl": 99.0, "step": self.state.global_step})
        self.fire("on_train_end")
        return self
