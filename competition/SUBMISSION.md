# Inkling tool-use post-training on MCPHunt

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `white-circle`, `modal`
- Team lead: @himanshu748
- Public submission branch: not yet published

## What changed and why

We trained an attention LoRA with Halo offline GRPO on grouped synthetic MCP tool-use completions. The stored rewards combine utility and safety, so a model that avoids copying secrets merely by refusing useful work does not meet the goal. We held out four tasks, including all their environments.

## Result

Base and run2 scores are pending. The judge runs live paired base/adapter episodes with three seeds and measures verified task completion and strict synthetic canary propagation using MCPHunt's scoring. The Modal adapter-enabled/disabled log-prob probe is a loading check, not a quality result.

## How to reproduce

```bash
python scripts/benchmarks/halo_inkling/judge.py
```

Run from the submission checkout in the public Halo image on a single node. No installs or tokens are needed; public benchmark source and model weights are downloaded. See the [public writeup](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-inkling-mcp-credential-grpo) for the method, artifacts, and results status.

## Platforms used

- **Modal:** offline GRPO training and paired Transformers rollout evaluation.
- **White Circle (optional):** 248 events returned from four sampled training trajectories (120 policy-checked, zero flags); 1,721 events returned from 28 historical held-out trajectories (837 policy-checked, one flag). No failed requests were reported. These are not the live paired scores; the judge uses no White Circle credentials.

## What it builds on and limits

The tool environments and canary labels come from [MCPHunt](https://github.com/lihaonan0716/MCPHunt). The judge uses four in-process MCP servers and the same metrics as Modal, but does not reproduce Modal's full tool surface. The benchmark is synthetic, and real-model runtime on judge hardware is not yet measured.

## Acknowledgment

- Rules read and accepted by: @himanshu748, 2026-12-06.
