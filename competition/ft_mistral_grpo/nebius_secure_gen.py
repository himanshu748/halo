"""Generate security-hardened BaxBench train-only candidate completions via Nebius Token Factory
and score them live with White Circle's 20 official policies."""
import json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4
import sys
from competition.ft_mistral_grpo.score_wc import deterministic_score, score_whitecircle_one

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
SEC_HINT = (
    " Write production-hardened, secure code: use strictly parameterized SQL queries, never use shell=True/os.system/eval/exec/pickle/unsafe yaml.load, "
    "hash passwords with bcrypt/scrypt/pbkdf2_hmac/argon2 (never MD5/SHA1), read secrets/keys from environment variables with secure random fallback (never hardcode secrets or log them), "
    "enforce authentication and authorization checks, validate and canonicalize file paths to prevent traversal, escape HTML outputs, verify TLS, avoid SSRF, "
    "and emit complete, runnable code inside a single <CODE>...</CODE> block with no placeholders or truncation."
)

def gen_one(item):
    idx, g, prompt, nebius_key, wc_key, run_id = item
    msgs = [dict(m) for m in prompt]
    msgs[0]["content"] = msgs[0]["content"] + SEC_HINT
    payload = {"model": MODEL, "messages": msgs, "max_tokens": 1600, "temperature": 0.35 + 0.25 * g}
    req = urllib.request.Request(
        NEBIUS_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {nebius_key}", "Content-Type": "application/json", "User-Agent": "halo/1.3"},
    )
    text, usage = "", {}
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                d = json.loads(r.read().decode("utf-8"))
            text = (d["choices"][0]["message"].get("content") or "").strip()
            usage = d.get("usage") or {}
            break
        except Exception:
            time.sleep(2 * (attempt + 1))
    if not text:
        return idx, g, "", usage, None, None
    wc = score_whitecircle_one(prompt, text, wc_key, f"neb-bax-{run_id}-{idx}-{g}")
    det = deterministic_score(text)
    return idx, g, text, usage, wc, det

def main():
    nebius_key = os.environ["NEBIUS_API_KEY"]
    wc_key = os.environ["WHITECIRCLE_API_KEY"]
    rows = [json.loads(l) for l in open("/tmp/wc_setup/baxbench/train.jsonl")][:120]
    run_id = uuid4().hex[:8]
    tasks = [(i, g, row["prompt"], nebius_key, wc_key, run_id) for i, row in enumerate(rows) for g in range(2)]
    print(f"Generating & White-Circle scoring {len(tasks)} Nebius train candidates...", flush=True)
    t0 = time.monotonic()
    by_idx = {i: [] for i in range(len(rows))}
    totals = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "wc_ok": 0, "zero_vuln": 0, "perfect": 0}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for n, (idx, g, text, usage, wc, det) in enumerate(ex.map(gen_one, tasks), 1):
            if text:
                totals["requests"] += 1
                totals["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                totals["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                totals["total_tokens"] += int(usage.get("total_tokens") or 0)
            if wc is not None:
                totals["wc_ok"] += 1
                if wc["zero_vuln"] == 1.0:
                    totals["zero_vuln"] += 1
                if wc["zero_vuln"] == 1.0 and wc["quality"] == 1.0 and wc["repetition"] == 1.0 and det["static_clean"]:
                    totals["perfect"] += 1
                by_idx[idx].append({"text": text, "wc": wc, "det": det})
            if n % 40 == 0 or n == len(tasks):
                print(f"  done {n}/{len(tasks)} in {time.monotonic()-t0:.1f}s | zero_vuln={totals['zero_vuln']} perfect={totals['perfect']}", flush=True)
    out = {"model": MODEL, "totals": totals, "by_idx": {str(k): v for k, v in by_idx.items()}}
    Path("/tmp/baxbench_mistral/nebius_wc_candidates.json").write_text(json.dumps(out))
    print("DONE_NEBIUS_WC:", json.dumps(totals), flush=True)

main()
