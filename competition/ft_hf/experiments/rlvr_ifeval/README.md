# Qwen3-1.7B RLVR pilot — not the submitted model

This follow-up experiment leaves the invoice extraction submission, its checkpoint and every manifest field unchanged. It tested whether two rounds of Halo Offline GRPO improved general instruction following. Halo 1.3.0 Blackwell, 1× B200; base `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. The training source was `allenai/RLVR-IFeval` (`47c03c73621c4aab2b824b7818681117d662770e`) with some extra composed constraints and normalized exact-match filtering against the held-out prompts. That filter does not rule out near-duplicates. The reward was a local heuristic, not Google's evaluator.

| Stage | Sampled completions | Groups with nonconstant rewards | Training wall time |
|---|---:|---:|---:|
| Round 1 from base | 7,152 | 318 | 270.5 s |
| Round 2 from round 1 | 3,528 | 228 | 187.5 s |

Round 2 checkpoint weights SHA-256: `10f6ea64fbc41fdd69e76687173d3d51bb1cb601cca6c480b8017b3cc5192f29`. The two YAML files are the recorded run configs, not portable launch commands; their dataset paths refer to the exact scored rollout files from the original run.

## Paired evaluation

Three fixed decoding seeds (42, 1337, 2026). The repeated generation captured raw responses off-Git; all six IFEval response hashes matched the original run. The `custom-scorer.json` result (65.50% → 67.96% prompt strict) is **not** official IFEval. The original ARC choice parser was permissive and should not be used to claim a general-capability gain.

We rescored the captures with [Google's pinned evaluator](https://github.com/google-research/google-research/tree/cd1487a47bbe6d08ab025cd7a522ca3da0c79a58/instruction_following_eval), fixing the language detector seed. The HF prompt file (`966cd89545d6b6acfd7638bc708b98261ca58e84`) differs from Google's on key 2785, excluded here. The result uses the other 540 identical prompts, not the full benchmark.

| Metric | Base | Round 2 |
|---|---:|---:|
| Google prompt-strict, 540 aligned prompts | 66.79% | 67.96% |
| Google instruction-strict, same prompts | 74.88% | 76.52% |
| ARC output exactly the correct single label, 63 letter-labeled prompts | 2.12% | 0.00% |

The Google prompt-strict difference was **+1.17 pp**; paired item-bootstrap 95% interval **−1.91 to +4.32 pp**, conditional on these decoding seeds. The ARC diagnostic excludes item 44 because the original instruction demanded a letter but the item uses numeric labels. Most responses included answer text or explanations, so exact-label scoring measures output-contract adherence as well as correctness. This diagnostic does not establish a change in ARC reasoning accuracy. See `official-scorer.json` for the paired per-item decisions and `score_official.py` for the scoring procedure.

**Decision:** no promotion. The official-scorer gain was small, uncertain, and not positive at every seed; the regression check did not establish capability retention. The published invoice extraction entry remains the submission.
