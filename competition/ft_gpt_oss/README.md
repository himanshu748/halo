# Halo GPT-OSS support-ticket routing

Train with Halo on the pinned Hopper 1.3.0 image. Run these commands from the submission checkout root:

```bash
python -m competition.ft_gpt_oss.train --data-dir /tmp/halo-ft-data --output-dir /tmp/halo-ft-checkpoints
bash competition/ft_gpt_oss/eval.sh --adapter /tmp/halo-ft-checkpoints/checkpoint-60 --paired
```

Use the actual adapter checkpoint directory if changing the schedule. Both commands are token-free; inputs are reproducibly generated on disk. The second command reports both arms, all three eval seeds, each prediction, and separate routing and regression accuracy. Omit `--adapter` and `--paired` for the base alone; omit only `--paired` for the adapter alone.

## Capped Modal run

Confirm the available allowance on workspace `jhahimanshu653` before invoking anything. Run once per stage in order, with the same unique run ID and no retries:

```bash
export MODAL_IMAGE_BUILDER_VERSION=2025.06
modal run competition/ft_gpt_oss/modal_runner.py --run-id routing-02 --stage smoke
modal run competition/ft_gpt_oss/modal_runner.py --run-id routing-02 --stage train
modal run competition/ft_gpt_oss/modal_runner.py --run-id routing-02 --stage eval
modal run competition/ft_gpt_oss/modal_runner.py --run-id routing-02 --stage regression
```

One H100, 8 CPU cores, and 96 GiB at list rates cost approximately $5.44/hour. The cold smoke is capped at 20 minutes ($1.81), full training at 75 minutes ($6.80), paired eval at 55 minutes ($4.98), and the fresh regression-only stage at 15 minutes ($1.36), for approximately $14.95 of maximum compute before storage, network or service rounding. The smoke runs two Halo optimization steps, saves the adapter, and tests a short paired reload and eval; stop if it fails. Each evaluation compares both arms on three matched seeds. The Modal volume shares the HF cache across stages and retains the adapter, the original `evaluation.json`, and the fresh results under `fresh-regression/evaluation.json`. Download results and the adapter promptly, then remove unneeded draft cache and artifacts to limit ongoing storage cost.

The H100 runs completed with $0.82947448 in metered app charges, including the failed smoke attempt and $0.07248508 for [fresh regression](https://modal.com/apps/jhahimanshu653/main/ap-QGKgub9ex9UmUVzzWSRwii). See the [submission summary](../SUBMISSION.md) for the scores and [evaluation.json](evaluation.json) for the raw predictions. No A100 plan: the competition image targets Hopper or supported Blackwell. Do not switch hardware or raise timeouts after a failed smoke without revisiting the remaining budget.

The general scorer was frozen before evaluating the 24 fresh prompts. Automated accuracy was 63.89% ± 2.41 pp for base and 68.06% ± 2.41 pp for the adapter (sample SD across three seeds); this measures concise-answer accuracy, not broad capability retention. The original 12 prompts are development data only. Exact routing scores are unchanged.
