# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface_hub>=0.30"]
# ///
"""Build the training-only teacher pool for ft-gpt-oss v2 through OpenRouter.

Three teacher models from different labs each write training clauses; a clause is kept only when the
other two teachers, asked blind, give it the label it was written for. Anything close to a held-out
phrase is dropped. The accepted pool, every rejection reason and OpenRouter's usage records are
written to teacher_pool_v2.json and uploaded to a Hugging Face dataset.
"""

import argparse
import importlib.util
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi

API = "https://openrouter.ai/api/v1"
LABS = ("openai/", "anthropic/", "google/", "meta-llama/", "mistralai/", "qwen/", "deepseek/")
SMALL = re.compile(r"mini|flash|haiku|small|nano|lite|8b|instruct", re.I)
QUEUES = {
    "access": "sign-in, SSO, identity provider, passwords, MFA, account lockout, permissions to log in",
    "billing": "invoices, charges, refunds, credit notes, tax details, subscription seats and pricing",
    "integrations": "APIs, webhooks, connectors, OAuth apps, SDKs, sync jobs, pagination, signatures",
    "reliability": "outages, timeouts, server errors, slow or blank pages, stuck jobs, failover",
    "data_rights": "data export, deletion or erasure requests, retention, portability, privacy requests",
}


def _say(*parts):
    sys.stdout.write(" ".join(str(p) for p in parts) + "\n")
    sys.stdout.flush()


def _load_rules(path):
    spec = importlib.util.spec_from_file_location("ticket_rules", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _call(model, prompt, key, max_tokens=1800, temperature=0.9):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "usage": {"include": True},
    }
    request = urllib.request.Request(
        f"{API}/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "X-Title": "Halo ft-gpt-oss teacher v2",
        },
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.load(response)
            text = result["choices"][0]["message"].get("content") or ""
            return text, {
                "model": result.get("model", model),
                "provider": result.get("provider"),
                "usage": result.get("usage", {}),
            }
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError) as error:
            if attempt == 3:
                raise SystemExit(f"OpenRouter call to {model} failed: {error}") from None
            time.sleep(4 * (attempt + 1))
    raise AssertionError


def pick_teachers(key, wanted):
    request = urllib.request.Request(f"{API}/models", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        models = json.load(response)["data"]
    chosen = []
    for lab in LABS:
        pool = []
        for model in models:
            mid = model["id"]
            if not mid.startswith(lab) or ":" in mid or "vision" in mid or "embed" in mid:
                continue
            price = float(model.get("pricing", {}).get("completion") or 0)
            if price <= 0 or (model.get("context_length") or 0) < 16000:
                continue
            if "text" not in model.get("architecture", {}).get("output_modalities", ["text"]):
                continue
            pool.append((0 if SMALL.search(mid) else 1, -(model.get("created") or 0), price, mid))
        if pool:
            chosen.append(sorted(pool)[0][3])
        if len(chosen) == wanted:
            break
    if len(chosen) < wanted:
        raise SystemExit(f"Only found teachers {chosen}")
    return chosen


def _lines(text):
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"').rstrip(".").strip()
        if 12 <= len(line) <= 160 and "{" not in line and "\n" not in line:
            out.append(line[0].lower() + line[1:])
    return out


def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _grams(tokens, n):
    return {tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1))}


class HeldOutFilter:
    """Drops a candidate that shares a 4-gram with, or is trigram-similar to, any held-out phrase."""

    def __init__(self, rules):
        held = [issue for issues in rules.ROUTES.values() for issue in issues[1]]
        held += [p for pair in rules.TEST_IMPACTS for p in pair]
        held += ["the message was transcribed from a voicemail", "the contact is covering the evening shift"]
        held += [re.sub(r"\{\w+\}", " ", frame) for frame in rules.TEST_FRAMES]
        self.tri = [_grams(_tokens(h), 3) for h in held]
        self.four = set().union(*(_grams(_tokens(h), 4) for h in held))
        self.names = {"harbor", "summit", "vale", "dune"}

    def reason(self, text):
        tokens = _tokens(text)
        if self.names & set(tokens):
            return "held-out site name"
        if _grams(tokens, 4) & self.four:
            return "shares a 4-gram with a held-out phrase"
        tri = _grams(tokens, 3)
        if tri and max((len(tri & h) / len(tri | h) for h in self.tri if h), default=0) >= 0.2:
            return "trigram-similar to a held-out phrase"
        return None


GEN_ISSUE = (
    "Write 18 distinct one-clause descriptions of customer support problems that belong to the "
    "'{queue}' queue ({scope}). Each line is a complete clause with a subject and verb, in plain English, "
    "lowercase start, no trailing period, 6-22 words, such as how a customer would describe the problem. "
    "Vary vocabulary strongly: include technical and non-technical wording, indirect descriptions and "
    "symptoms rather than the queue name. Never mention urgency, impact, workarounds, company names or "
    "the queue name itself. Output one clause per line, nothing else."
)
GEN_IMPACT = (
    "Write 16 distinct one-clause statements describing the business impact of a software problem where "
    "{rule}. Each line is a complete clause with subject and verb, lowercase start, no trailing period, "
    "6-20 words. Vary wording widely and do not describe what the problem itself is. Output one per line."
)
URGENT_RULE = "every affected operation is fully blocked and there is no workaround at all"
NORMAL_RULE = "work can continue, for example through a workaround, or only a non-blocking task is affected"
GEN_CONTEXT = (
    "Write 16 distinct incidental side remarks that a person might add to a support ticket, unrelated to "
    "the actual problem and to its urgency (for example who is writing, scheduling notes, an unrelated "
    "aside that mentions {topic}). Each is a complete clause, lowercase start, no trailing period, "
    "6-18 words, and must not describe a fault, outage, blocking or a workaround. Output one per line."
)
JUDGE_QUEUE = (
    'A support ticket says: "{text}". Which single queue owns it? Queues: access (sign-in and identity), '
    "billing (charges and invoices), integrations (APIs, webhooks, connectors), reliability (outages, errors, "
    "slowness), data_rights (data export, erasure, retention). Answer with exactly one queue name, or "
    "'unclear' if it could belong to two."
)
JUDGE_PRIORITY = (
    "A support ticket states this impact: \"{text}\". Reply 'urgent' only if all affected operations are "
    "blocked with no workaround; reply 'normal' if work can continue or only something non-blocking is "
    "affected; reply 'unclear' if you cannot tell. One word."
)
JUDGE_CONTEXT = (
    "Does this remark describe a software fault, an outage, how blocked someone is, or a workaround? "
    '"{text}" Answer yes or no.'
)


def _answer(text):
    found = re.findall(r"[a-z_]+", text.lower())
    return found[0] if found else ""


def run(args):
    key = os.environ["OPENROUTER_API_KEY"]
    rules = _load_rules(args.rules)
    teachers = pick_teachers(key, 3)
    _say("teachers:", teachers)
    held = HeldOutFilter(rules)
    usage = []

    def gen(job):
        model, kind, label, prompt = job
        text, meta = _call(model, prompt, key)
        usage.append({"stage": "generate", "kind": kind, "label": label, **meta})
        return [(kind, label, model, line) for line in _lines(text)]

    topics = ["an invoice", "a password", "an API", "a scheduled report", "a privacy policy", "a team offsite"]
    jobs = []
    for model in teachers:
        for queue, scope in QUEUES.items():
            jobs.append((model, "issue", queue, GEN_ISSUE.format(queue=queue, scope=scope)))
        jobs.append((model, "impact", "urgent", GEN_IMPACT.format(rule=URGENT_RULE)))
        jobs.append((model, "impact", "normal", GEN_IMPACT.format(rule=NORMAL_RULE)))
        for topic in topics[:3] if model == teachers[0] else topics[3:] if model == teachers[1] else topics[1:4]:
            jobs.append((model, "context", "neutral", GEN_CONTEXT.format(topic=topic)))
    with ThreadPoolExecutor(max_workers=6) as pool:
        candidates = [c for batch in pool.map(gen, jobs) for c in batch]
    _say("candidates:", Counter(k for k, *_ in candidates))

    seen, staged, rejected = set(), [], Counter()
    for kind, label, author, text in candidates:
        sig = tuple(_tokens(text))
        if sig in seen:
            rejected["duplicate"] += 1
            continue
        seen.add(sig)
        if reason := held.reason(text):
            rejected[reason] += 1
            continue
        staged.append((kind, label, author, text))

    def judge(item):
        kind, label, author, text = item
        votes = {}
        for model in teachers:
            if model == author:
                continue
            prompt = {"issue": JUDGE_QUEUE, "impact": JUDGE_PRIORITY, "context": JUDGE_CONTEXT}[kind]
            reply, meta = _call(model, prompt.format(text=text), key, max_tokens=8, temperature=0)
            usage.append({"stage": "judge", "kind": kind, **meta})
            votes[model] = _answer(reply)
        expected = "no" if kind == "context" else label
        return item, votes, all(v == expected for v in votes.values())

    with ThreadPoolExecutor(max_workers=8) as pool:
        judged = list(pool.map(judge, staged))
    accepted = {"issue": {q: [] for q in QUEUES}, "impact": {"urgent": [], "normal": []}, "context": []}
    for (kind, label, author, text), votes, ok in judged:
        if not ok:
            rejected[f"{kind}: judges disagreed"] += 1
            continue
        entry = {"text": text, "author": author, "votes": votes}
        (accepted[kind] if kind == "context" else accepted[kind][label]).append(entry)

    cost = sum(float(u["usage"].get("cost") or 0) for u in usage)
    pool_doc = {
        "teachers": teachers,
        "rule": "kept only if both non-author teachers gave the intended label blind; held-out phrases filtered",
        "accepted": accepted,
        "counts": {
            "candidates": len(candidates),
            "accepted_issues": {q: len(v) for q, v in accepted["issue"].items()},
            "accepted_impacts": {p: len(v) for p, v in accepted["impact"].items()},
            "accepted_contexts": len(accepted["context"]),
            "rejected": dict(rejected),
        },
        "openrouter": {
            "calls": len(usage),
            "cost_usd": round(cost, 6),
            "prompt_tokens": sum(int(u["usage"].get("prompt_tokens") or 0) for u in usage),
            "completion_tokens": sum(int(u["usage"].get("completion_tokens") or 0) for u in usage),
            "providers": dict(Counter(str(u.get("provider")) for u in usage)),
        },
    }
    out = Path(args.output)
    out.write_text(json.dumps(pool_doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    _say(json.dumps(pool_doc["counts"], indent=1), json.dumps(pool_doc["openrouter"]))
    if args.repo:
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(out),
            path_in_repo="teacher_pool_v2.json",
            repo_id=args.repo,
            repo_type="dataset",
            commit_message="OpenRouter teacher pool v2",
        )
        _say("uploaded to", args.repo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", default=None, help="path to competition/ft_gpt_oss/data.py")
    parser.add_argument("--rules-url", default=None)
    parser.add_argument("--output", default="teacher_pool_v2.json")
    parser.add_argument("--repo", default=None, help="HF dataset repo to upload the pool to")
    args = parser.parse_args()
    if args.rules is None:
        args.rules = "/tmp/ticket_rules.py"
        urllib.request.urlretrieve(args.rules_url, args.rules)
    run(args)


if __name__ == "__main__":
    sys.exit(main())
