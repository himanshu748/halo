# Frozen conflict-resolution experiment

The 64 challenge rows are 32 matched pairs across two held-out note formats.
Each row has two conflicting fields: one is resolved by the authoritative
record, the other remains unresolved. The pairs swap which field is resolved.
The other fields have explicit values; unrelated incidents and unapproved
alternatives are distractors. The 384 new training rows use different note
formats. The original train/dev/test digests are unchanged; the historical
handoff rows can be regenerated from the recorded seed.

Replay uses 192 rows from AllenAI's [ARC-Challenge training split](https://huggingface.co/datasets/allenai/ai2_arc)
at revision `210d026faf9955653af8916fad021475a3f00453`, licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The
generated `replay.jsonl` retains that license; this adaptation formats the
source question, choices, and answer label as a conversation. Selection rejects
shared IDs, exact normalized questions, and question-trigram Jaccard similarity
of 0.75 or higher against the **full** ARC-Challenge test split. To verify the
frozen files against the source, run
`python -m competition.ft_meta.challenge --output /mnt/halo/ft-meta-v1/candidate-inputs`.
It uses the pinned ARC-Challenge training and test files, verifies each split
against the committed row count and digest, and writes the generated datasets
outside the checkout.

Before candidate training, measure base and the existing adapter on all 64
challenge rows at generation seeds 17, 29, and 43, low reasoning effort, and
1,024 new tokens. Stop if the base mean is at least 90% exact match or end-of-turn
completion is below 95%; do not tune this slice in response. Retrain from the
pinned base with the original train split, new matched rows, and ARC replay.
Keep the candidate only if its paired mean exact match beats both the base and
existing adapter on **both** held-out handoff slices and its ARC mean trails the
base by at most one question out of 32 (3.125 percentage points). This is a
practical tolerance, not a statistical equivalence claim. Use identical prompts,
decoding, and caps for all evaluation comparisons.

The [completed baseline](../challenge-baseline.json) scored 92.19% for the
base and 82.29% for the original adapter. Base completion was 100%, but the
minimum-headroom gate did not pass. Candidate training was not launched and
the frozen slice was not adjusted. The linked report records the measured
aggregates.
