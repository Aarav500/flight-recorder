"""Facts from a source read of TRL 1.14.2 and transformers 5.19.0, the versions E1b's lock pins. ASCII only.

Constants only, standard library only (nothing is imported). Each constant names its line of the facts file,
TRL_FACTS_1218.md in this folder, in a "# facts Qn" comment and in FACT_REF. That line gives the file and line inside
the wheel and the wheel's SHA-256, and lists the constant's value as a "const" sub-line, which
tests/test_trl_facts.py parses and compares with the value here.

The wheels were hash-checked and read as text. They were never installed, imported or run, and nothing here was
run inside a Trainer. A fact the read couldn't settle would be None here (none is). The riders read TAP_VERIFIED,
REWARD_WRAP_OK and STRING_PROMPT_TOKENIZE (PAID_BUILD_1218_CONTRACT.md sections 2.6 to 2.8).

The bundle ships this file byte for byte as frriders/trl_facts.py, so it imports nothing from this folder, and
callback_draft.py and grpo_stats.py don't import it either (they carry their defaults as literals; a test compares).
"""

FACTS_FILE = "TRL_FACTS_1218.md"

# Q0: the wheels read.
TRL_VERSION = "1.14.2"                                   # facts Q0
TRANSFORMERS_VERSION = "5.19.0"                          # facts Q0
WHEEL_SHA256 = {                                         # facts Q0
    "trl": "bd97adb0284f2520ae8c5ebf243e2e4b3cbe50f09cb5964547e38dfc1d37694e",
    "transformers": "afcd2dd5f603ed28c1e1fcb00a338ccbb4ef5f878ed289635df8b58187afb518",
}
WHEEL_BYTES = {"trl": 927216, "transformers": 12599123}  # facts Q0

# Q1, Q2: the advantage, (r - group mean) / (ddof-1 group SD + eps), under the default scale_rewards.
ADV_EPS = 1e-4                                           # facts Q1
ADV_DDOF = 1                                             # facts Q1
NUM_GENERATIONS_DEFAULT = 8                              # facts Q1
SCALE_REWARDS_DEFAULT = "group"                          # facts Q2
SCALE_REWARDS_ALLOWED = ("group", "batch", "none")       # facts Q2

# Q3: TRL's logged reward_std is the ddof-1 SD over the whole step batch, not a mean of per-group SDs.
REWARD_STD_SCOPE = "batch"                               # facts Q3

# Q4: the PPO ratio keys, and why they're 0 under E1b's config.
CLIP_RATIO_KEYS = ("clip_ratio/low_mean", "clip_ratio/high_mean", "clip_ratio/region_mean",
                   "clip_ratio/low_min", "clip_ratio/high_max")                       # facts Q4
CLIP_RATIO_ZERO_UNDER_E1B_CONFIG = True                  # facts Q4

# Q5, Q6: the loss and gradient clipping.
LOSS_TYPE_DEFAULT = "dapo"                               # facts Q5
USE_BIAS_CORRECTION_KL_DEFAULT = True                    # facts Q5: the KL term is multiplied by coef_1
MAX_GRAD_NORM_DEFAULT = 1.0                              # facts Q6

# Q7: what the trainer logs as grad_norm, and how TRL's history steps map to LOG rows.
GRAD_NORM_LOGGED_PRE_CLIP = True                         # facts Q7
TRL_HISTORY_STEP_OFFSET = 1                              # facts Q7: history step n is LOG row n - 1

# Q8: the advantage tap.
TAP_METHOD = "_generate_and_score_completions"          # facts Q8
TAP_KEY = "advantages"                                   # facts Q8
TAP_VERIFIED = True                                      # facts Q8 (source read; never run in a Trainer)

# Q9: the train sampler.
SHUFFLE_DATASET_DEFAULT = True                           # facts Q9

# Q10: the reward function's trainer_state keyword.
REWARD_GETS_TRAINER_STATE = True                         # facts Q10

# Q11: on_step_begin and the reward function.
STEPS_PER_GENERATION_DEFAULT = None                      # facts Q11: None becomes gradient_accumulation_steps
STEP_BEGIN_BEFORE_GENERATION = True                      # facts Q11
REWARD_WRAP_OK = True                                    # facts Q11

# Q12: TRL's step_time.
STEP_TIME_COVERS = ("transformers training_step only: _prepare_inputs (generation, reference forward, rewards, "
                    "advantages), compute_loss and backward; not the batch fetch, the hooks, clipping, "
                    "optimizer.step, the scheduler or the log; no CUDA sync at either end")   # facts Q12

# Q13 and later: facts the riders need that aren't among the read design's 12 questions.
STEP_EVENT_ORDER = ("on_step_begin", "reward_fn", "on_pre_optimizer_step", "on_optimizer_step", "on_step_end",
                    "on_log")                            # facts Q13 (gradient_accumulation_steps 1, logging_steps 1)
STRING_PROMPT_TOKENIZE = ("processing_class(text=prompts)['input_ids'] with default add_special_tokens, no chat "
                          "template and no truncation, then left-padded with pad_token_id only across prompts of "
                          "different lengths; for one prompt the ids equal tok([prompt], "
                          "return_tensors='pt')['input_ids']")                                 # facts Q14
REWARD_DTYPE = "float32"                                 # facts Q15
TRL_INIT_WRITES_GENERATION_CONFIG_PAD_TOKEN_ID = True    # facts Q16: once, at init (and the text config's)
TRL_CHANGES_MODEL_GENERATION_CONFIG_DURING_TRAINING = False                                    # facts Q16
TRL_BASE_DEFAULTS = {"logging_steps": 10, "gradient_checkpointing": True, "bf16": True,
                     "learning_rate": 1e-06, "beta": 0.0}                                     # facts Q17
TRL_USES_GLOBAL_TORCH_RNG_PER_GENERATION = True          # facts Q18

FACT_REF = {
    "TRL_VERSION": "Q0", "TRANSFORMERS_VERSION": "Q0", "WHEEL_SHA256": "Q0", "WHEEL_BYTES": "Q0",
    "ADV_EPS": "Q1", "ADV_DDOF": "Q1", "NUM_GENERATIONS_DEFAULT": "Q1",
    "SCALE_REWARDS_DEFAULT": "Q2", "SCALE_REWARDS_ALLOWED": "Q2",
    "REWARD_STD_SCOPE": "Q3",
    "CLIP_RATIO_KEYS": "Q4", "CLIP_RATIO_ZERO_UNDER_E1B_CONFIG": "Q4",
    "LOSS_TYPE_DEFAULT": "Q5", "USE_BIAS_CORRECTION_KL_DEFAULT": "Q5",
    "MAX_GRAD_NORM_DEFAULT": "Q6",
    "GRAD_NORM_LOGGED_PRE_CLIP": "Q7", "TRL_HISTORY_STEP_OFFSET": "Q7",
    "TAP_METHOD": "Q8", "TAP_KEY": "Q8", "TAP_VERIFIED": "Q8",
    "SHUFFLE_DATASET_DEFAULT": "Q9",
    "REWARD_GETS_TRAINER_STATE": "Q10",
    "STEPS_PER_GENERATION_DEFAULT": "Q11", "STEP_BEGIN_BEFORE_GENERATION": "Q11", "REWARD_WRAP_OK": "Q11",
    "STEP_TIME_COVERS": "Q12",
    "STEP_EVENT_ORDER": "Q13",
    "STRING_PROMPT_TOKENIZE": "Q14",
    "REWARD_DTYPE": "Q15",
    "TRL_INIT_WRITES_GENERATION_CONFIG_PAD_TOKEN_ID": "Q16",
    "TRL_CHANGES_MODEL_GENERATION_CONFIG_DURING_TRAINING": "Q16",
    "TRL_BASE_DEFAULTS": "Q17",
    "TRL_USES_GLOBAL_TORCH_RNG_PER_GENERATION": "Q18",
}
