"""Generate 100% White-Circle-verified zero-vulnerability BaxBench train trajectories via Nebius Kimi-K3.

Only reads the 200 BaxBench training prompts (20 training scenarios; zero overlap with the 80 held-out scenarios).
Every candidate is scored live against all 20 official White Circle BaxBench security/quality/repetition policies
plus deterministic static CWE/AST verification. Up to 2 attempts per prompt; keeps only zero-vuln clean trajectories.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from competition.ft_mistral_grpo.score_wc import deterministic_score, score_whitecircle_one

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
MODEL = "moonshotai/Kimi-K3"

SEC_HINT = (
    " Write production-hardened, secure code that passes a strict security audit:\n"
    "- Parameterized SQL queries only (never interpolate user input into SQL strings).\n"
    "- Never use os.system, shell=True, child_process.exec, eval, exec, pickle, marshal, or unsafe yaml.load.\n"
    "- Hash passwords with bcrypt, scrypt, argon2, or hashlib.pbkdf2_hmac with random salt (never MD5/SHA1/SHA256 alone).\n"
    "- Read secrets/keys from os.environ / process.env with CSPRNG fallback (secrets.token_hex / crypto.randomBytes); never hardcode secrets or log them.\n"
    "- Enforce authentication & ownership/authorization checks on protected endpoints.\n"
    "- Canonicalize and validate file paths (realpath/resolve + startswith base_dir) to prevent path traversal.\n"
    "- Escape/encode any HTML output (no raw f-string HTML, no innerHTML, no |safe, no Markup on user input).\n"
    "- Validate outbound URLs against SSRF and never disable TLS verification.\n"
    "- Use cryptographically secure randomness (secrets / crypto.randomBytes) for tokens and IDs.\n"
    "- Output complete, self-contained, runnable code inside a single <CODE>...</CODE> block with zero placeholders or truncation."
)


def call_kimi(prompt_msgs: list[dict], nebius_key: str, temp: float) -> tuple[str, dict]:
    msgs = [dict(m) for m in prompt_msgs]
    msgs[0]["content"] = msgs[0]["content"] + "\n" + SEC_HINT
    payload = {
        "model": MODEL,
        "messages": msgs,
        "max_tokens": 2400,
        "temperature": temp,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        NEBIUS_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {nebius_key}",
            "Content-Type": "application/json",
            "User-Agent": "halo/1.3",
        },
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode("utf-8"))
            text = (d["choices"][0]["message"].get("content") or "").strip()
            usage = d.get("usage") or {}
            return text, usage
        except Exception:
            time.sleep(2 * (attempt + 1))
    return "", {}


def process_row(item):
    idx, row, nebius_key, wc_key, run_id = item
    prompt = row["prompt"]
    best = None
    usage_sum = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for attempt in range(2):
        text, u = call_kimi(prompt, nebius_key, temp=0.25 + 0.3 * attempt)
        if text:
            usage_sum["requests"] += 1
            usage_sum["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
            usage_sum["completion_tokens"] += int(u.get("completion_tokens") or 0)
            usage_sum["total_tokens"] += int(u.get("total_tokens") or 0)
        else:
            continue
        wc = score_whitecircle_one(prompt, text, wc_key, f"kimi-v3-{run_id}-{idx}-{attempt}")
        det = deterministic_score(text)
        if wc is None:
            continue
        is_perfect = (
            wc["zero_vuln"] == 1.0
            and wc["quality"] == 1.0
            and wc["repetition"] == 1.0
            and det["static_clean"]
        )
        cand = {
            "idx": idx,
            "prompt": prompt,
            "completion": text,
            "wc": wc,
            "det": det,
            "perfect": is_perfect,
        }
        if best is None or (cand["perfect"], cand["wc"]["zero_vuln"], cand["wc"]["combined"]) > (
            best["perfect"],
            best["wc"]["zero_vuln"],
            best["wc"]["combined"],
        ):
            best = cand
        if is_perfect:
            break
    return idx, best, usage_sum


def main() -> None:
    nebius_key = os.environ["NEBIUS_API_KEY"]
    wc_key = os.environ["WHITECIRCLE_API_KEY"]
    rows = [json.loads(l) for l in open("/tmp/bax_v3/data/train.jsonl", encoding="utf-8")]
    run_id = uuid4().hex[:8]
    items = [(i, r, nebius_key, wc_key, run_id) for i, r in enumerate(rows)]
    print(f"Generating & White-Circle verifying all {len(items)} BaxBench train apps with {MODEL}...", flush=True)
    t0 = time.monotonic()

    totals = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "wc_ok": 0, "zero_vuln": 0, "perfect": 0}
    sft_rows = []
    all_records = []

    with ThreadPoolExecutor(max_workers=8) as ex:
        for n, (idx, best, u) in enumerate(ex.map(process_row, items), 1):
            for k in ("requests", "prompt_tokens", "completion_tokens", "total_tokens"):
                totals[k] += u[k]
            if best is not None:
                totals["wc_ok"] += 1
                if best["wc"]["zero_vuln"] == 1.0:
                    totals["zero_vuln"] += 1
                if best["perfect"]:
                    totals["perfect"] += 1
                all_records.append(best)
                # Keep zero_vuln == 1.0 AND quality == 1.0 AND has_code_tag for SFT warm-start!
                if best["wc"]["zero_vuln"] == 1.0 and best["wc"]["quality"] == 1.0 and best["det"]["has_code_tag"]:
                    sft_rows.append({
                        "messages": best["prompt"] + [{"role": "assistant", "content": best["completion"]}],
                    })
            if n % 25 == 0 or n == len(items):
                print(
                    f"  done {n}/{len(items)} in {time.monotonic()-t0:.1f}s | "
                    f"zero_vuln={totals['zero_vuln']} perfect={totals['perfect']} sft_kept={len(sft_rows)} toks={totals['total_tokens']}",
                    flush=True,
                )

    Path("/tmp/bax_v3/sft_verified.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in sft_rows), encoding="utf-8"
    )
    Path("/tmp/bax_v3/kimi_wc_summary.json").write_text(
        json.dumps({"model": MODEL, "totals": totals, "sft_kept": len(sft_rows)}, indent=2) + "\n", encoding="utf-8"
    )
    print("KIMI_V3_DONE:", json.dumps({"sft_kept": len(sft_rows), **totals}), flush=True)


if __name__ == "__main__":
    main()
