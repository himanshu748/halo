"""Reissue one training-frame request; review candidates before freezing any for training."""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

from competition.ft_gpt_oss.data import TRAIN_FRAMES

MODEL = "openai/gpt-5.4-nano"
URL = "https://openrouter.ai/api/v1/chat/completions"
PROMPTS = (
    "Paraphrase the neutral framing of synthetic English support-ticket training inputs. Return exactly nine distinct lines, each a complete template, one per line (no bullets, JSON, Markdown or explanation). Each line must contain every literal placeholder {site}, {issue}, {impact}, {context} exactly once. Treat placeholders as opaque clauses: clauses already specify all facts, so do not negate them, add facts, mention any labels, or add instructions. Give diverse framing and reorder the clauses. Examples: ",
    "Paraphrase the neutral framing of synthetic English support-ticket training inputs. Return exactly nine distinct lines, one complete template per line, no code fences, JSON or bullets. Each line must contain the four literal placeholders {site}, {issue}, {impact}, {context} exactly once. Site is a noun and issue, impact and context are already complete clauses (e.g., subject + verb), never noun phrases; use punctuation or 'that' where applicable. Reorder information, using occasional intake fields and occasional conversational handover. Do not add any facts, advice, labels, questions or negation. Keep site as the origin, not destination, and quote the three clauses verbatim by leaving their placeholders in place. Training-only source examples: ",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    request = urllib.request.Request(
        URL,
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"},
        data=json.dumps(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": PROMPTS[args.batch - 1] + "\n".join(TRAIN_FRAMES)}],
                "max_tokens": 1500,
                "provider": {"only": ["azure"], "allow_fallbacks": False},
                "usage": {"include": True},
            }
        ).encode(),
    )
    try:
        with urllib.request.urlopen(request, timeout=40) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        message = json.load(error).get("error", {}).get("message", "")
        raise SystemExit(f"OpenRouter HTTP {error.code}: {message}") from None
    sys.stdout.write(
        json.dumps(
            {
                "model": result["model"],
                "provider": result["provider"],
                "usage": result["usage"],
                "candidates": result["choices"][0]["message"]["content"].splitlines(),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
