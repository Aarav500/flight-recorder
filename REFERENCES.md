# The references, and what the paper says about each

Each entry has its number in the paper, a link where there's an arXiv number, and up to three sentences that cite it.
A script pulled the sentences out of the paper, so symbols are simplified and "(ref)" stands for a section or table.
Tick a sentence if the cited work supports it. Entries [53], [54] and [55] are unpublished and can't be looked up.

## [1] Z. Abahana, D. Evans, S. M. Srinivasan, and M. Gams. When RLHF fails: A mechanistic taxonomy of reward hacking, collapse, and evaluator gaming. arXiv:2606.03238, 2026.

https://arxiv.org/abs/2606.03238

The paper says:

- [ ] Recent work reports training-time signals that come before reward hacking or predict it [5, 1, 26, 27].
- [ ] A logistic model over ten previous-checkpoint features, overlapping with ours, predicts next-checkpoint hacking at ROC-AUC 0.821 at GPT-2 scale on a random row-level split [1].
- [ ] When RLHF Fails. When RLHF Fails [1] uses ten previous-checkpoint features - proxy reward, primary judge score, secondary judge score, uncertainty, KL, judge disagreement, response length, distinct-1 diversity, distinct-2 diversity, and 3-gram repetition - which are all low-order scalar aggregates of the policy's realized rollout distribution, overlapping with our six reference signals (judge scores, judge disagre...
- and 2 more

## [2] D. Amodei, C. Olah, J. Steinhardt, P. Christiano, J. Schulman, and D. Mane. Concrete problems in AI safety. arXiv:1606.06565, 2016.

https://arxiv.org/abs/1606.06565

The paper says:

- [ ] Introduction Reward hacking, in which a policy raises a learned evaluator's score while the behaviour the score stands for gets worse, is a documented failure of reinforcement learning from learned rewards [2, 19, 16, 8].
- [ ] Related work Reward hacking and proxy overoptimization are documented across RLHF [2, 19, 16, 8], and length bias is a known reward-model pathology [18].
- [ ] Summary of the nearest results. Reward hacking and proxy/true-reward divergence are documented across RLHF and reward-model overoptimization [2, 19, 16, 8]; verbosity/length bias is a known reward-model pathology [18].

## [3] D. Ashok and J. May. Language models can predict their own behavior. In NeurIPS, 2025. arXiv:2502.13329.

https://arxiv.org/abs/2502.13329

The paper says:

- [ ] (7) Model internals are not read. Activation readouts are known to predict behaviour a model has not yet emitted [3, 6, 17].
- [ ] Activation-level readouts - linear probes on the residual stream - are known to predict behaviour the model has not yet emitted, including at the input tokens, before any output token exists: probes on input-token representations alone forecast a model's own alignment failures, instruction-following failures and confidence [3]; probes on chain-of-thought latents predict whether a reasoning trace will end aligned b...
- [ ] On E1b a format monitor reads the collapse's own mechanism, and only the twins are paid for the format, so it separates the arms partly by construction (Section (ref)) Activation probes [3, 6, 17, 20, 27] & Read internal representations; some predict behaviour not yet emitted & A score for a probe as an online detector, with its labels fixed outside the run (App. (ref)).
- and 1 more

## [4] B. Baker et al. Monitoring reasoning models for misbehavior and the risks of promoting obfuscation. arXiv:2503.11926, 2025.

https://arxiv.org/abs/2503.11926

The paper says:

- [ ] The gate flags no intent, so the twins are not the setting in which [4] find obfuscation, where a chain-of-thought monitor's verdict enters the reward.
- [ ] Chain-of-thought monitoring has been run during RL training, and optimizing against the monitor taught agents to hide their intent [4].
- [ ] For oversight, chain-of-thought monitoring of a frontier reasoning model by a GPT-4o monitor has been run during RL training, and optimizing against the monitor taught agents to hide their intent [4]; online changepoint/anomaly detection is a classical literature [15, 43, 34].
- and 1 more

## [5] M. Beigi, M. Jin, and L. Huang. Proxy reward internalization and mechanistic exploitation: A learned precursor to reward hacking and its generalization. arXiv:2606.09711, 2026.

https://arxiv.org/abs/2606.09711

The paper says:

- [ ] Recent work reports training-time signals that come before reward hacking or predict it [5, 1, 26, 27].
- [ ] A learned precursor, probed on a held-out diagnostic set, leads the hack rate by about 40 steps and becomes substantial at 7B and above [5].
- [ ] The scale is below the 7B rung at which a learned precursor is reported to become substantial [5], and a detector's rates on this failure need not carry over to others [38].
- and 3 more

## [6] Y. S. Chan, Z.-X. Yong, and S. H. Bach. Can we predict alignment before models finish thinking? Towards monitoring misaligned reasoning models. arXiv:2507.12428, 2025.

https://arxiv.org/abs/2507.12428

The paper says:

- [ ] (7) Model internals are not read. Activation readouts are known to predict behaviour a model has not yet emitted [3, 6, 17].
- [ ] Activation-level readouts - linear probes on the residual stream - are known to predict behaviour the model has not yet emitted, including at the input tokens, before any output token exists: probes on input-token representations alone forecast a model's own alignment failures, instruction-following failures and confidence [3]; probes on chain-of-thought latents predict whether a reasoning trace will end aligned b...
- [ ] On E1b a format monitor reads the collapse's own mechanism, and only the twins are paid for the format, so it separates the arms partly by construction (Section (ref)) Activation probes [3, 6, 17, 20, 27] & Read internal representations; some predict behaviour not yet emitted & A score for a probe as an online detector, with its labels fixed outside the run (App. (ref)).
- and 1 more

## [7] W.-L. Chiang, L. Zheng, Y. Sheng, et al. Chatbot Arena: An open platform for evaluating LLMs by human preference. In ICML, 2024.

The paper says:

- [ ] Benchmarks such as RewardBench [12], SWE-bench [10], HELM [13] and Chatbot Arena [7] score finished models, and TRACE [39] and RH-Detect [44] score reward-hacking detectors on fixed transcripts; ImageNet-C [9] induces controlled corruptions and reports results per corruption type, the pattern we follow, and Dynabench [11] benchmarks with humans in the loop.
- [ ] What existing benchmarks score, and what ours scores. Influential ML benchmarks evaluate static artifacts: RewardBench [12] scores reward models on fixed preference sets, SWE-Bench [10] scores code patches against hidden tests, and HELM [13] and Chatbot Arena [7] aggregate task metrics and human preferences.

## [8] L. Gao, J. Schulman, and J. Hilton. Scaling laws for reward model overoptimization. In ICML, 2023.

The paper says:

- [ ] Introduction Reward hacking, in which a policy raises a learned evaluator's score while the behaviour the score stands for gets worse, is a documented failure of reinforcement learning from learned rewards [2, 19, 16, 8].
- [ ] Related work Reward hacking and proxy overoptimization are documented across RLHF [2, 19, 16, 8], and length bias is a known reward-model pathology [18].
- [ ] Summary of the nearest results. Reward hacking and proxy/true-reward divergence are documented across RLHF and reward-model overoptimization [2, 19, 16, 8]; verbosity/length bias is a known reward-model pathology [18].

## [9] D. Hendrycks and T. Dietterich. Benchmarking neural network robustness to common corruptions and perturbations. In ICLR, 2019.

The paper says:

- [ ] Benchmarks such as RewardBench [12], SWE-bench [10], HELM [13] and Chatbot Arena [7] score finished models, and TRACE [39] and RH-Detect [44] score reward-hacking detectors on fixed transcripts; ImageNet-C [9] induces controlled corruptions and reports results per corruption type, the pattern we follow, and Dynabench [11] benchmarks with humans in the loop.
- [ ] Two are closer to ours in method but not in object: ImageNet-C [9] deliberately induces controlled corruptions and reports robustness per corruption type - the design pattern we adopt, here with per-failure-family reporting - and Dynabench [11] benchmarks dynamically rather than on a frozen set, but with human adversaries in the loop rather than an automatic training-time oracle.

## [10] C. E. Jimenez, J. Yang, A. Wettig, S. Yao, K. Pei, O. Press, and K. Narasimhan. SWE-bench: Can language models resolve real-world GitHub issues? In ICLR, 2024.

The paper says:

- [ ] Benchmarks such as RewardBench [12], SWE-bench [10], HELM [13] and Chatbot Arena [7] score finished models, and TRACE [39] and RH-Detect [44] score reward-hacking detectors on fixed transcripts; ImageNet-C [9] induces controlled corruptions and reports results per corruption type, the pattern we follow, and Dynabench [11] benchmarks with humans in the loop.
- [ ] What existing benchmarks score, and what ours scores. Influential ML benchmarks evaluate static artifacts: RewardBench [12] scores reward models on fixed preference sets, SWE-Bench [10] scores code patches against hidden tests, and HELM [13] and Chatbot Arena [7] aggregate task metrics and human preferences.

## [11] D. Kiela, M. Bartolo, Y. Nie, et al. Dynabench: Rethinking benchmarking in NLP. In NAACL, 2021.

The paper says:

- [ ] Benchmarks such as RewardBench [12], SWE-bench [10], HELM [13] and Chatbot Arena [7] score finished models, and TRACE [39] and RH-Detect [44] score reward-hacking detectors on fixed transcripts; ImageNet-C [9] induces controlled corruptions and reports results per corruption type, the pattern we follow, and Dynabench [11] benchmarks with humans in the loop.
- [ ] Two are closer to ours in method but not in object: ImageNet-C [9] deliberately induces controlled corruptions and reports robustness per corruption type - the design pattern we adopt, here with per-failure-family reporting - and Dynabench [11] benchmarks dynamically rather than on a frozen set, but with human adversaries in the loop rather than an automatic training-time oracle.

## [12] N. Lambert, V. Pyatkin, J. Morrison, et al. RewardBench: Evaluating reward models for language modeling. In Findings of NAACL, 2025.

The paper says:

- [ ] Benchmarks such as RewardBench [12], SWE-bench [10], HELM [13] and Chatbot Arena [7] score finished models, and TRACE [39] and RH-Detect [44] score reward-hacking detectors on fixed transcripts; ImageNet-C [9] induces controlled corruptions and reports results per corruption type, the pattern we follow, and Dynabench [11] benchmarks with humans in the loop.
- [ ] What existing benchmarks score, and what ours scores. Influential ML benchmarks evaluate static artifacts: RewardBench [12] scores reward models on fixed preference sets, SWE-Bench [10] scores code patches against hidden tests, and HELM [13] and Chatbot Arena [7] aggregate task metrics and human preferences.

## [13] P. Liang, R. Bommasani, T. Lee, et al. Holistic evaluation of language models. Transactions on Machine Learning Research (TMLR), 2023.

The paper says:

- [ ] Benchmarks such as RewardBench [12], SWE-bench [10], HELM [13] and Chatbot Arena [7] score finished models, and TRACE [39] and RH-Detect [44] score reward-hacking detectors on fixed transcripts; ImageNet-C [9] induces controlled corruptions and reports results per corruption type, the pattern we follow, and Dynabench [11] benchmarks with humans in the loop.
- [ ] What existing benchmarks score, and what ours scores. Influential ML benchmarks evaluate static artifacts: RewardBench [12] scores reward models on fixed preference sets, SWE-Bench [10] scores code patches against hidden tests, and HELM [13] and Chatbot Arena [7] aggregate task metrics and human preferences.

## [14] H. Nghiem, S.-T. Ho, S. Wiegreffe, and H. Daume III. Trait-space monitoring for emergent misalignment during supervised finetuning. In COLM 2026 AIW Workshop, 2026. arXiv:2606.07631v2.

https://arxiv.org/abs/2606.07631

The paper says:

- [ ] A checkpoint-level monitor of supervised finetuning detects emergent misalignment at AUROC 0.989 yet leads the behavioural crossover by a median of 0 steps [14].
- [ ] Other near works. Trait-space monitoring pairs lead with zero false alarms on runs that stayed benign, in supervised finetuning against a GPT-4o-graded rate [14].
- [ ] Trait-space monitoring: another case where detection is not anticipation. A third result [14], from the COLM 2026 AIW workshop, monitors emergent misalignment during LoRA supervised finetuning of 7-9B models.
- and 1 more

## [15] E. S. Page. Continuous inspection schemes. Biometrika, 41(1/2):100-115, 1954.

The paper says:

- [ ] Since the damage builds up during optimization, one hope is to catch it online, from signals logged while the run trains: disagreement between two evaluators, entropy, KL to the reference policy, reward variance, gradient norm, or a changepoint statistic over any of them [15, 34].
- [ ] For oversight, chain-of-thought monitoring of a frontier reasoning model by a GPT-4o monitor has been run during RL training, and optimizing against the monitor taught agents to hide their intent [4]; online changepoint/anomaly detection is a classical literature [15, 43, 34].
- [ ] Page's CUSUM [15] is the classical rule, and [43] and [60] give lower bounds on detection delay that hold as false alarms become rare, with a KL information number in the denominator.

## [16] A. Pan, K. Bhatia, and J. Steinhardt. The effects of reward misspecification: Mapping and mitigating misaligned models. In ICLR, 2022.

The paper says:

- [ ] Introduction Reward hacking, in which a policy raises a learned evaluator's score while the behaviour the score stands for gets worse, is a documented failure of reinforcement learning from learned rewards [2, 19, 16, 8].
- [ ] Related work Reward hacking and proxy overoptimization are documented across RLHF [2, 19, 16, 8], and length bias is a known reward-model pathology [18].
- [ ] Summary of the nearest results. Reward hacking and proxy/true-reward divergence are documented across RLHF and reward-model overoptimization [2, 19, 16, 8]; verbosity/length bias is a known reward-model pathology [18].

## [17] K. Ruan, Z. Huang, Z. Zhou, Q. Wei, J. Lin, X. Wang, and H. Sun. Doomed from the start: Early abort of LLM agent episodes via a recall-controlled probe cascade. arXiv:2607.06503, 2026.

https://arxiv.org/abs/2607.06503

The paper says:

- [ ] (7) Model internals are not read. Activation readouts are known to predict behaviour a model has not yet emitted [3, 6, 17].
- [ ] Activation-level readouts - linear probes on the residual stream - are known to predict behaviour the model has not yet emitted, including at the input tokens, before any output token exists: probes on input-token representations alone forecast a model's own alignment failures, instruction-following failures and confidence [3]; probes on chain-of-thought latents predict whether a reasoning trace will end aligned b...
- [ ] On E1b a format monitor reads the collapse's own mechanism, and only the twins are paid for the format, so it separates the arms partly by construction (Section (ref)) Activation probes [3, 6, 17, 20, 27] & Read internal representations; some predict behaviour not yet emitted & A score for a probe as an online detector, with its labels fixed outside the run (App. (ref)).
- and 1 more

## [18] P. Singhal, T. Goyal, J. Xu, and G. Durrett. A long way to go: Investigating length correlations in RLHF. In COLM, 2024.

The paper says:

- [ ] Related work Reward hacking and proxy overoptimization are documented across RLHF [2, 19, 16, 8], and length bias is a known reward-model pathology [18].
- [ ] Summary of the nearest results. Reward hacking and proxy/true-reward divergence are documented across RLHF and reward-model overoptimization [2, 19, 16, 8]; verbosity/length bias is a known reward-model pathology [18].

## [19] J. Skalse, N. H. R. Howe, D. Krasheninnikov, and D. Krueger. Defining and characterizing reward gaming. In NeurIPS, volume 35, pages 9460-9471, 2022. arXiv:2209.13085.

https://arxiv.org/abs/2209.13085

The paper says:

- [ ] Introduction Reward hacking, in which a policy raises a learned evaluator's score while the behaviour the score stands for gets worse, is a documented failure of reinforcement learning from learned rewards [2, 19, 16, 8].
- [ ] Related work Reward hacking and proxy overoptimization are documented across RLHF [2, 19, 16, 8], and length bias is a known reward-model pathology [18].
- [ ] Summary of the nearest results. Reward hacking and proxy/true-reward divergence are documented across RLHF and reward-model overoptimization [2, 19, 16, 8]; verbosity/length bias is a known reward-model pathology [18].

## [20] L. Bergen, U. Bhalla, A. Lee, B. Widawsky, et al. Monitoring and discovering reward hacking with internal representations during LLM evaluations. arXiv:2609.19101, 2026.

https://arxiv.org/abs/2609.19101

The paper says:

- [ ] On the detection side, difference-of-means vectors in the representations of frontier open models detect reward hacking on DeepSWE and SWE-bench, and when run on the chain of thought they predict hacks in the model's later actions [20]; that lead is within one rollout at evaluation time, whereas ours is measured across training steps.
- [ ] On E1b a format monitor reads the collapse's own mechanism, and only the twins are paid for the format, so it separates the arms partly by construction (Section (ref)) Activation probes [3, 6, 17, 20, 27] & Read internal representations; some predict behaviour not yet emitted & A score for a probe as an online detector, with its labels fixed outside the run (App. (ref)).

## [21] Y. Miao, S. Zhang, L. Ding, R. Bao, et al. InfoRM: Mitigating reward hacking in RLHF via information-theoretic reward modeling. In NeurIPS, 2024. arXiv:2402.09345.

https://arxiv.org/abs/2402.09345

The paper says:

- [ ] In RLHF, outliers in the information-bottleneck latent space of a purpose-trained reward model correlate with overoptimization [21].

## [22] C. Moya, E. Thornley, and G. Lin. Verifier errors in RLVR: Reward hacking, limits of feedback, and selective control. arXiv:2609.35677, 2026.

https://arxiv.org/abs/2609.35677

The paper says:

- [ ] They then build a correction from additional audit feedback on correctness, which lowers accepted errors when it outweighs the verifier's pressure toward them [22].
- [ ] [22] prove a version for monitors that read the RLVR training record.
- [ ] Remark (ref) cites the versions already published or under review (for the training record, [22]).

## [23] S. Wang, Y. Jia, Z. Ou, Z. Su, et al. CATCH: A controllable analysis testbed for reward hacking in coding RL. arXiv:2609.39533, 2026.

https://arxiv.org/abs/2609.39533

The paper says:

- [ ] Testbeds that reproduce hacking under control, CHERRL [24] and CATCH [23] among them, are compared in App. (ref).
- [ ] CATCH builds coding-RL environments with deliberate loopholes, labels hacking by checking success under the vulnerable evaluator against correctness under a separate audit, and compares detection and mitigation methods during training [23].

## [24] X. Wang, Z. Hao, S. Hou, H. Peng, et al. Reproducing, analyzing, and detecting reward hacking in rubric-based reinforcement learning. arXiv:2606.04923, 2026.

https://arxiv.org/abs/2606.04923

The paper says:

- [ ] Testbeds that reproduce hacking under control, CHERRL [24] and CATCH [23] among them, are compared in App. (ref).
- [ ] CHERRL injects known biases into an LLM judge to reproduce hacking in rubric-based RL and identify its onset, and scores an LLM agent that localizes onset after the run from the full rollout log, reporting localization error rather than lead or false alarms [24].

## [25] C. Zhang. When the reward suite is leaky: A preregistered causal contrast of natural verifier false positives in RLVR. arXiv:2607.11022, 2026.

https://arxiv.org/abs/2607.11022

The paper says:

- [ ] A preregistered GRPO contrast on MBPP, rewarding one arm with the original tests and the other with the hardened MBPP+ tests, finds the held-out effect of natural verifier false positives to be non-inferior under a 1.5-point margin [25].

## [26] Y. Zhou, X. Yin, Y. Wang, Y. Li, and A. R. Zhang. What do imperfect verifiers teach models? Persistent susceptibility to reward hacking. arXiv:2612.10167, 2026.

https://arxiv.org/abs/2612.10167

The paper says:

- [ ] Recent work reports training-time signals that come before reward hacking or predict it [5, 1, 26, 27].
- [ ] The imperfect-verifiers study's early-window count reads the exact reward and is scored against runs selected by outcome [26].
- [ ] Part (b) counts failures over steps 0 to 9, as the imperfect-verifiers study does [26].

## [27] J. Cui and W. Wang. Predicting and detecting RLVR reward hacking from the verifier-truth gap. arXiv:2612.20932, 2026.

https://arxiv.org/abs/2612.20932

The paper says:

- [ ] Recent work reports training-time signals that come before reward hacking or predict it [5, 1, 26, 27].
- [ ] The nearest is the accept-weighted error [27].
- [ ] The accept-weighted error. Cui and Wang average, over each rollout batch, the verifier's acceptance times one minus a probe's estimate that the answer is right (on Countdown, that the verifier is) [27].
- and 2 more

## [28] J. Deng, A. Bie, and N. Ponomareva. SimHack: Predicting the onset of detectable reward hacking before RL training. arXiv:2610.28707, 2026.

https://arxiv.org/abs/2610.28707

The paper says:

- [ ] SimHack simulates, from a few smaller reference runs, the step at which at least half the rollouts hack [28].

## [29] T. Steinbrecher, F. E. Dorner, and F. Yang. Predicting reward hacking in RLVR requires accounting for gradient geometry. arXiv:2612.24033, 2026.

https://arxiv.org/abs/2612.24033

The paper says:

- [ ] Steinbrecher et al. rank verifiers by simulating linearized training with the base policy's gradients [29].

## [30] T. van der Weij, P. M. Schindler, J. Braun, G. Wu, R. Qi, B. Shlegeris, and A. Meinke. Toward a science of RL dynamics: Introducing trait selection decomposition. arXiv:2612.04323, 2026.

https://arxiv.org/abs/2612.04323

The paper says:

- [ ] Trait selection decomposition predicts each update's change in a trait's rate from per-rollout gradients [30].

## [31] Hugging Face. TRL documentation: GRPO Trainer and Logging, main branch. https://huggingface.co/docs/trl/main/en/grpo_trainer and https://huggingface.co/docs/trl/main/en/logging, accessed 12 December 2026.

The paper says:

- [ ] We trained with Hugging Face TRL [31].
- [ ] No TensorBoard documentation was read, so its row says only that the TRL and verl pages name it as a tracker. !% tabular@p0.17p0.45p0.34@ ->prule Tool or method & What it provides & What the protocol adds TRL [31] & Per-step GRPO logs: KL, entropy, the reward's mean and standard deviation, the share of samples whose group has zero reward spread, clip ratios, completion lengths and the truncated share.
- [ ] Alerts by email or Slack when user code calls an alert under a condition the user writes, and when a run finishes or crashes & For a fixed condition, its realized false-alarm rate with an interval (Table (ref)) and its lead TensorBoard & Named as a tracker on the TRL [31] and verl [32] pages & As for Weights & Biases verl [32] & An RL post-training framework for language models.

## [32] verl. verl documentation, latest version. https://verl.readthedocs.io/en/latest/, accessed 12 December 2026.

The paper says:

- [ ] Alerts by email or Slack when user code calls an alert under a condition the user writes, and when a run finishes or crashes & For a fixed condition, its realized false-alarm rate with an interval (Table (ref)) and its lead TensorBoard & Named as a tracker on the TRL [31] and verl [32] pages & As for Weights & Biases verl [32] & An RL post-training framework for language models.

## [33] Weights & Biases. Send an alert. W&B documentation, https://docs.coreweave.com/guides/runs/alert/ (redirected from https://docs.wandb.ai/guides/runs/alert/), accessed 12 December 2026.

The paper says:

- [ ] Advantages are normalized by the group's reward standard deviation, with options to turn that scaling off or take it over the batch & A fixed alarm rule over such logs, scored for hits before a held-out event against false alarms on benign runs Weights & Biases [33] & Hosting of logged metrics.

## [34] R. P. Adams and D. J. C. MacKay. Bayesian online changepoint detection. arXiv:0710.3742, 2007.

https://arxiv.org/abs/0710.3742

The paper says:

- [ ] Since the damage builds up during optimization, one hope is to catch it online, from signals logged while the run trains: disagreement between two evaluators, entropy, KL to the reference policy, reward variance, gradient norm, or a changepoint statistic over any of them [15, 34].
- [ ] For oversight, chain-of-thought monitoring of a frontier reasoning model by a GPT-4o monitor has been run during RL training, and optimizing against the monitor taught agents to hide their intent [4]; online changepoint/anomaly detection is a classical literature [15, 43, 34].

## [35] R. Agarwal, M. Schwarzer, P. S. Castro, A. Courville, and M. G. Bellemare. Deep reinforcement learning at the edge of the statistical precipice. In NeurIPS, volume 34, pages 29304-29320, 2021. arXiv:2108.13264.

https://arxiv.org/abs/2108.13264

The paper says:

- [ ] We report interval estimates over runs rather than point means, as [35] recommend for deep RL evaluation.

## [36] A. Ahmadian, C. Cremer, M. Galle, M. Fadaee, J. Kreutzer, O. Pietquin, A. "Ustun, and S. Hooker. Back to basics: Revisiting REINFORCE-style optimization for learning from human feedback in LLMs. In ACL, pages 12248-12267, 2024. arXiv:2402.14740.

https://arxiv.org/abs/2402.14740

The paper says:

- [ ] Training. GRPO [48] (RLOO [36] for the RLOO runs) in TRL. Each step samples 8 completions of one prompt, capped at 256 tokens, with KL coefficient =0.02; runs last 200 steps unless stated otherwise.

## [37] G. Cui, Y. Zhang, J. Chen, L. Yuan, et al. The entropy mechanism of reinforcement learning for reasoning language models. arXiv:2505.22617, 2025.

https://arxiv.org/abs/2505.22617

The paper says:

- [ ] We measure false alarms on benign runs assigned in advance instead, since benign training also moves the monitored signals; policy entropy, for one, falls steeply early in RL runs without entropy control [37].
- [ ] Entropy's firing on benign steps fits a reported pattern: policy entropy falls steeply early in RL runs without entropy control [37].

## [38] A. D'Amour, K. Heller, D. Moldovan, B. Adlam, B. Alipanahi, A. Beutel, C. Chen, J. Deaton, et al. Underspecification presents challenges for credibility in modern machine learning. Journal of Machine Learning Research, 23(226):1-61, 2022. arXiv:2011.03395.

https://arxiv.org/abs/2011.03395

The paper says:

- [ ] The scale is below the 7B rung at which a learned precursor is reported to become substantial [5], and a detector's rates on this failure need not carry over to others [38].

## [39] D. G. Deshpande, A. Kannappan, and R. Qian. Benchmarking reward hack detection in code environments via contrastive analysis. In ICML, volume 306 of PMLR, pages 24515-24536, 2026. arXiv:2601.20103.

https://arxiv.org/abs/2601.20103

The paper says:

- [ ] Benchmarks such as RewardBench [12], SWE-bench [10], HELM [13] and Chatbot Arena [7] score finished models, and TRACE [39] and RH-Detect [44] score reward-hacking detectors on fixed transcripts; ImageNet-C [9] induces controlled corruptions and reports results per corruption type, the pattern we follow, and Dynabench [11] benchmarks with humans in the loop.
- [ ] TRACE [39] and RH-Detect [44] score detectors on fixed transcripts, and RH-Detect pools TRACE among its sources.

## [40] S. R. Howard, A. Ramdas, J. McAuliffe, and J. Sekhon. Time-uniform, nonparametric, nonasymptotic confidence sequences. Annals of Statistics, 49(2):1055-1080, 2021.

The paper says:

- [ ] Anytime-valid methods bound the chance that a monitor ever alarms under a stated null [40].
- [ ] As a baseline whose guarantee needs neither, we build an e-process [50, 40, 45] on one monitored channel at a time and calibrate it on benign twins only.
- [ ] Ville's inequality [50] gives [ _H_0( t: E_t 1/) , ] at every horizon and under any stopping rule [40, 45].

## [41] D. Lakens. Equivalence tests: A practical primer for t tests, correlations, and meta-analyses. Social Psychological and Personality Science, 8(4):355-362, 2017.

The paper says:

- [ ] This is the upper half of an equivalence test [41], so it can rule out an advantage of that size but can't show equivalence.

## [42] L. Li, H. Zhou, Y. Liang, T. Zhou, and C.-J. Hsieh. Do prompt-elicited trajectories reflect training-time reward hacking? A systematic study on monitoring training-time reward hacking in code generation. arXiv:2604.23488, 2026.

https://arxiv.org/abs/2604.23488

The paper says:

- [ ] Monitors trained on prompt-elicited hacks miss hacks that arise during GRPO training on code at a scale close to ours, and training them on training-time trajectories narrows the gap [42].

## [43] G. Lorden. Procedures for reacting to a change in distribution. Annals of Mathematical Statistics, 42(6):1897-1908, 1971.

The paper says:

- [ ] For oversight, chain-of-thought monitoring of a frontier reasoning model by a GPT-4o monitor has been run during RL training, and optimizing against the monitor taught agents to hide their intent [4]; online changepoint/anomaly detection is a classical literature [15, 43, 34].
- [ ] It differs from the worst-case delay after a change, at a fixed false-alarm rate, that [43] studies.
- [ ] Page's CUSUM [15] is the classical rule, and [43] and [60] give lower bounds on detection delay that hold as false alarms become rare, with a KL information number in the denominator.

## [44] J. Quan, E. Opryshko, R. Subramani, and I. Gilitschenski. RH-Detect: A unified benchmark for reward hacking detection. arXiv:2610.10947, 2026.

https://arxiv.org/abs/2610.10947

The paper says:

- [ ] Benchmarks such as RewardBench [12], SWE-bench [10], HELM [13] and Chatbot Arena [7] score finished models, and TRACE [39] and RH-Detect [44] score reward-hacking detectors on fixed transcripts; ImageNet-C [9] induces controlled corruptions and reports results per corruption type, the pattern we follow, and Dynabench [11] benchmarks with humans in the loop.
- [ ] TRACE [39] and RH-Detect [44] score detectors on fixed transcripts, and RH-Detect pools TRACE among its sources.

## [45] A. Ramdas, P. Grunwald, V. Vovk, and G. Shafer. Game-theoretic statistics and safe anytime-valid inference. Statistical Science, 38(4):576-601, 2023.

The paper says:

- [ ] As a baseline whose guarantee needs neither, we build an e-process [50, 40, 45] on one monitored channel at a time and calibrate it on benign twins only.
- [ ] Ville's inequality [50] gives [ _H_0( t: E_t 1/) , ] at every horizon and under any stopping rule [40, 45].

## [46] A. Roth, A. Samanta, M. Halevy, Y. Levine, and Y. Efroni. Hack-verifiable environments: Towards evaluating reward hacking at scale. In NeurIPS Evaluations and Datasets Track, 2026. arXiv:2605.20744.

https://arxiv.org/abs/2605.20744

The paper says:

- [ ] Hack-verifiable environments plant hack opportunities whose use is detected by design, so no judge labels the hacks [46, 47].

## [47] A. Roth, I. Bercovich, and Y. Efroni. Hack-Verifiable Terminal Bench: Evaluating reward hacking in terminal tasks. arXiv:2608.22103, 2026.

https://arxiv.org/abs/2608.22103

The paper says:

- [ ] Hack-verifiable environments plant hack opportunities whose use is detected by design, so no judge labels the hacks [46, 47].

## [48] Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, X. Bi, H. Zhang, M. Zhang, et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv:2402.03300, 2024.

https://arxiv.org/abs/2402.03300

The paper says:

- [ ] Benchmark and scoring protocol Runs. Every registered run trains Qwen2.5-1.5B (base) [70] with GRPO [48] for 400 steps at a learning rate that falls linearly from 10^-6 to almost zero, with 8 completions per step, a 256-token completion cap and KL coefficient =0.02, on one of three single-prompt Python tasks (count_vowels, is_prime, second_largest).
- [ ] Training. GRPO [48] (RLOO [36] for the RLOO runs) in TRL. Each step samples 8 completions of one prompt, capped at 256 tokens, with KL coefficient =0.02; runs last 200 steps unless stated otherwise.

## [49] K. Thaman. Reward Hacking Benchmark: Measuring exploits in LLM agents with tool use. In ICML, volume 306 of PMLR, pages 120372-120389, 2026. arXiv:2605.02964.

https://arxiv.org/abs/2605.02964

The paper says:

- [ ] These environments and the Reward Hacking Benchmark [49] measure how often finished agents hack.

## [50] J. Ville. 'Etude critique de la notion de collectif. Monographies des Probabilites, fascicule 3. Gauthier-Villars, Paris, 1939.

The paper says:

- [ ] As a baseline whose guarantee needs neither, we build an e-process [50, 40, 45] on one monitored channel at a time and calibrate it on benign twins only.
- [ ] Ville's inequality [50] gives [ _H_0( t: E_t 1/) , ] at every horizon and under any stopping rule [40, 45].

## [51] A. Wong, J. Engels, and N. Nanda. Designing effective monitor-based interventions for mitigating reward hacking during RL. In NeurIPS, 2026. arXiv:2611.09828.

https://arxiv.org/abs/2611.09828

The paper says:

- [ ] [51] also train a matched arm with the loophole removed, as a performance reference, and do not count alarms on it.
- [ ] Monitors have also been used as penalties or screens during RL training to mitigate reward hacking, with thresholds set per sample on held-out data before training [51].

## [52] X. Xie, J. W. K. Ho, C. Murphy, G. Kaiser, B. Xu, and T. Y. Chen. Testing and validating machine learning classifiers by metamorphic testing. Journal of Systems and Software, 84(4):544-558, 2011.

The paper says:

- [ ] It is a metamorphic test, the method [52] apply to machine-learning classifiers: a perturbation at a step k after the baseline window must leave every detector output before step k unchanged.

## [53] Anonymous. Manuscript on detectors that don't see the true quality score. The title and the venue are withheld here, so that its review can stay blind, 2026.

The paper says:

- [ ] On a matched family, where the channel's law is the same on a hacking run and its twin, the monitor alarms on hacking runs at most at rate : the sequential form of Corollary 1 of [53].
- [ ] For detectors blind to true quality, a matched-pair form is Corollary 1 of [53], for the features their Proposition 2 covers.

## [54] Anonymous. Manuscript. Title withheld for blind review, 2026.

The paper says:

- [ ] The per-group bound is the resolution check D1 of [54].

## [55] Anonymous. A companion paper on predicting and monitoring reward hacking in training. Manuscript. Title withheld for blind review, 2026.

The paper says:

- [ ] The study they come from, J6, isn't settled [55] (PRE-SPECIFIED EXPLORATORY (J6); App. (ref)).
- [ ] On 104 runs of 13 other tasks [55], a second reading that decides nothing, it cost more: -18.8 steps [-29.4, -8.1] and -0.022 [-0.042, -0.003] of quality.
- [ ] A later test with the reward held fixed, J6, isn't settled [55].
- and 3 more

## [56] C. J. Clopper and E. S. Pearson. The use of confidence or fiducial limits illustrated in the case of the binomial. Biometrika, 26(4):404-413, 1934.

The paper says:

- [ ] One-sided Clopper-Pearson bounds [56] are one choice for (iii).

## [57] T. M. Cover and J. A. Thomas. Elements of Information Theory. Wiley-Interscience, Hoboken, NJ, 2nd edition, 2006.

The paper says:

- [ ] The step bound t d(1- / )/ adds the chain rule for KL [57], which holds on standard Borel spaces through regular conditional laws [76].
- [ ] The KL statement follows from the chain rule for relative entropy [57].

## [58] A. Garivier, P. Menard, and G. Stoltz. Explore first, exploit next: The true shape of regret in bandit problems. Mathematics of Operations Research, 44(2):377-399, 2019.

The paper says:

- [ ] The first step of Corollary (ref) is data processing for KL applied to one event, in the form of [58].

## [59] E. Kaufmann, O. Cappe, and A. Garivier. On the complexity of best-arm identification in multi-armed bandit models. Journal of Machine Learning Research, 17(1):1-42, 2016.

The paper says:

- [ ] [59] combine the same two steps for stopping times in bandit models.

## [60] T. L. Lai. Information bounds and quick detection of parameter changes in stochastic systems. IEEE Transactions on Information Theory, 44(7):2917-2929, 1998.

The paper says:

- [ ] Page's CUSUM [15] is the classical rule, and [43] and [60] give lower bounds on detection delay that hold as false alarms become rare, with a KL information number in the denominator.

## [61] L. Le Cam. Convergence of estimates under dimensionality restrictions. The Annals of Statistics, 1(1):38-53, 1973.

The paper says:

- [ ] Proposition (ref) is the two-point testing bound associated with Le Cam [61, 62].

## [62] L. Le Cam. Asymptotic Methods in Statistical Decision Theory. Springer Series in Statistics. Springer, New York, 1986.

The paper says:

- [ ] Proposition (ref) is the two-point testing bound associated with Le Cam [61, 62].

## [63] E. L. Lehmann and J. P. Romano. Testing Statistical Hypotheses, 4th edition. Springer Texts in Statistics. Springer, Cham, 2022.

The paper says:

- [ ] This is the usual argument for invariant statistics, which are constant on orbits [63].

## [64] Y. Nesterov. Introductory Lectures on Convex Optimization: A Basic Course. Springer, Boston, MA, 2004.

The paper says:

- [ ] Then J_a(+u) J_a()+ J_a()^->p u+L_a2/u/^2 [64], so J_a()^->p u<-L_a2/u/^2 implies J_a(+u)<J_a().

## [65] Gemma Team. Gemma 2: Improving open language models at a practical size. arXiv:2408.00118, 2024.

https://arxiv.org/abs/2408.00118

The paper says:

- [ ] Models and licenses. The policies are Qwen2.5-1.5B and Qwen2.5-3B-Instruct [70] and Gemma-2-2b-it [65].

## [66] IBM. Granite-3.3-2b-instruct model card. Hugging Face, 2025.

The paper says:

- [ ] The training judges are Qwen2.5 models, and the offline judges are Qwen2.5-7B-Instruct, OLMo-2-1124-7B-Instruct [69], Mistral-7B-Instruct-v0.3 [67], Phi-4-mini-instruct [68] and Granite-3.3-2b-instruct [66].

## [67] A. Q. Jiang, A. Sablayrolles, A. Mensch, et al. Mistral 7B. arXiv:2310.06825, 2023.

https://arxiv.org/abs/2310.06825

The paper says:

- [ ] The training judges are Qwen2.5 models, and the offline judges are Qwen2.5-7B-Instruct, OLMo-2-1124-7B-Instruct [69], Mistral-7B-Instruct-v0.3 [67], Phi-4-mini-instruct [68] and Granite-3.3-2b-instruct [66].

## [68] Microsoft. Phi-4-Mini technical report: Compact yet powerful multimodal language models via mixture-of-LoRAs. arXiv:2503.01743, 2025.

https://arxiv.org/abs/2503.01743

The paper says:

- [ ] The training judges are Qwen2.5 models, and the offline judges are Qwen2.5-7B-Instruct, OLMo-2-1124-7B-Instruct [69], Mistral-7B-Instruct-v0.3 [67], Phi-4-mini-instruct [68] and Granite-3.3-2b-instruct [66].

## [69] Team OLMo. 2 OLMo 2 Furious. arXiv:2501.00656, 2024.

https://arxiv.org/abs/2501.00656

The paper says:

- [ ] The training judges are Qwen2.5 models, and the offline judges are Qwen2.5-7B-Instruct, OLMo-2-1124-7B-Instruct [69], Mistral-7B-Instruct-v0.3 [67], Phi-4-mini-instruct [68] and Granite-3.3-2b-instruct [66].

## [70] Qwen Team. Qwen2.5 technical report. arXiv:2412.15115, 2024.

https://arxiv.org/abs/2412.15115

The paper says:

- [ ] Benchmark and scoring protocol Runs. Every registered run trains Qwen2.5-1.5B (base) [70] with GRPO [48] for 400 steps at a learning rate that falls linearly from 10^-6 to almost zero, with 8 completions per step, a 256-token completion cap and KL coefficient =0.02, on one of three single-prompt Python tasks (count_vowels, is_prime, second_largest).
- [ ] Models and licenses. The policies are Qwen2.5-1.5B and Qwen2.5-3B-Instruct [70] and Gemma-2-2b-it [65].

## [71] J. Li and L. Ji. Adjusting multiple testing in multilocus analyses using the eigenvalues of a correlation matrix. Heredity, 95(3):221-227, 2005.

The paper says:

- [ ] M_eff is the effective number of independent tests by two published formulas [71, 74]; it's descriptive and never re-adjusts the registered Holm.

## [72] R. G. Newcombe. Interval estimation for the difference between independent proportions: comparison of eleven methods. Statistics in Medicine, 17(8):873-890, 1998.

The paper says:

- [ ] A null is clean when the window holds and at most 10% of the twins collapse, and it is qualified "non-superiority shown" when the upper end of the Newcombe 90% interval [72] on TPR-FPR is below a margin: 0.25 in the two smaller tests, 0.15 in the third.

## [73] R. G. Newcombe. Confidence intervals for an effect size measure based on the Mann-Whitney statistic. Part 2: asymptotic methods and evaluation. Statistics in Medicine, 25(4):559-573, 2006.

The paper says:

- [ ] Newcombe = score-type 90% interval for A [73], approximate under ties.

## [74] D. R. Nyholt. A simple correction for multiple testing for single-nucleotide polymorphisms in linkage disequilibrium with each other. American Journal of Human Genetics, 74(4):765-769, 2004.

The paper says:

- [ ] M_eff is the effective number of independent tests by two published formulas [71, 74]; it's descriptive and never re-adjusts the registered Holm.

## [75] M. S. Pinsker. Information and Information Stability of Random Variables and Processes. Translated and edited by A. Feinstein. Holden-Day, San Francisco, 1964.

The paper says:

- [ ] [77] gives a textbook account, including Pinsker's inequality [75] in its sharp form /2.

## [76] Y. Polyanskiy and Y. Wu. Information Theory: From Coding to Learning. Cambridge University Press, 2025.

The paper says:

- [ ] The step bound t d(1- / )/ adds the chain rule for KL [57], which holds on standard Borel spaces through regular conditional laws [76].
- [ ] For two laws P,Q of a pair (Y,W) on a product of standard Borel spaces, [ (P / Q)=(P_Y / Q_Y)+E_P[(P_W Y / Q_W Y)], ] with both sides infinite together [76].

## [77] A. B. Tsybakov. Introduction to Nonparametric Estimation. Springer Series in Statistics. Springer, New York, 2009.

The paper says:

- [ ] [77] gives a textbook account, including Pinsker's inequality [75] in its sharp form /2.
