"""Rescore saved paired predictions using Google's upstream IFEval evaluator."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import mean

from datasets import load_dataset
from instruction_following_eval.evaluation_lib import (
    read_prompt_list, test_instruction_following_loose, test_instruction_following_strict,
)
from langdetect import DetectorFactory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prompts', type=Path, required=True, help='Google upstream data/input_data.jsonl')
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--evaluator-revision', required=True)
    args = p.parse_args()
    examples = read_prompt_list(args.prompts)
    hf = load_dataset('google/IFEval', split='train', revision='966cd89545d6b6acfd7638bc708b98261ca58e84', token=False)
    assert len(examples) == len(hf) == 541
    clean = lambda d: {k: v for k, v in d.items() if v is not None}
    aligned = []
    excluded = []
    for i, (a, b) in enumerate(zip(examples, hf, strict=True)):
        assert a.key == b['key']
        if a.prompt == b['prompt'] and a.instruction_id_list == b['instruction_id_list'] and [clean(d) for d in a.kwargs] == [clean(d) for d in b['kwargs']]:
            aligned.append(i)
        else:
            excluded.append(a.key)
    assert excluded == [2785]
    examples = [examples[i] for i in aligned]
    arc_revision = '210d026faf9955653af8916fad021475a3f00453'
    arc_input = load_dataset('allenai/ai2_arc', 'ARC-Challenge', split='test', revision=arc_revision, token=False).select(range(64))
    arc_aligned = [i for i, row in enumerate(arc_input) if set(row['choices']['label']) == {'A', 'B', 'C', 'D'}]
    assert set(range(64)) - set(arc_aligned) == {44}
    arc = arc_input.select(arc_aligned)
    DetectorFactory.seed = 0
    seeds = (42, 1337, 2026)
    arms = ('base', 'trained')
    scores = {a: {} for a in arms}
    item_scores = {a: {} for a in arms}
    for arm in arms:
        for seed in seeds:
            pred = json.loads((args.capture / f'{arm}-{seed}.json').read_text())
            random.seed(0)
            assert len(pred['ifeval']) == 541
            responses = {x.prompt: pred['ifeval'][i] for x, i in zip(examples, aligned, strict=True)}
            assert len(responses) == 540
            strict = [test_instruction_following_strict(x, responses) for x in examples]
            loose = [test_instruction_following_loose(x, responses) for x in examples]
            assert len(pred['arc']) == 64
            arc_good = [pred['arc'][i].strip().upper() == row['answerKey'].strip().upper() for i, row in zip(arc_aligned, arc, strict=True)]
            item_scores[arm][seed] = {
                'prompt_strict': [x.follow_all_instructions for x in strict],
                'prompt_loose': [x.follow_all_instructions for x in loose],
                'arc_single_label': arc_good,
            }
            scores[arm][seed] = {
                **{k: mean(v) for k, v in item_scores[arm][seed].items()},
                'inst_strict': mean(b for x in strict for b in x.follow_instruction_list),
                'inst_loose': mean(b for x in loose for b in x.follow_instruction_list),
                'ifeval_response_sha256': hashlib.sha256('\n'.join(pred['ifeval']).encode()).hexdigest(),
            }
    summary = {arm: {k: mean(s[k] for s in scores[arm].values()) for k in next(iter(scores[arm].values())) if not k.endswith('sha256')} for arm in arms}
    rng = random.Random(23)
    intervals = {}
    for metric, n in [('prompt_strict', len(examples)), ('arc_single_label', len(arc))]:
        differences = [mean(item_scores['trained'][s][metric][i] - item_scores['base'][s][metric][i] for s in seeds) for i in range(n)]
        boot = sorted(mean(rng.choices(differences, k=n)) for _ in range(10000))
        intervals[metric] = {'delta': mean(differences), 'paired_item_bootstrap_95pct': [boot[250], boot[9749]]}
    result = {'evaluator_revision': args.evaluator_revision, 'prompt_rows': len(examples), 'arc_rows': len(arc), 'arc_revision': arc_revision, 'runs': scores, 'summary': summary, 'intervals': intervals, 'item_scores': item_scores, 'ifeval_keys': [x.key for x in examples], 'arc_ids': list(arc['id'])}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'summary': summary, 'intervals': intervals}, indent=2))


if __name__ == '__main__':
    main()
