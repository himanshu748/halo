import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest


def test_invoice_corpus_matches_frozen_split_and_overlap_audit(tmp_path):
    generator = Path(__file__).resolve().parents[3] / "competition" / "ft_hf" / "data.py"
    subprocess.run([sys.executable, str(generator), str(tmp_path)], check=True, capture_output=True)

    report = json.loads((tmp_path / "audit.json").read_text())
    assert report["splits"]["test"] == {
        "count": 96,
        "sha256": "a1047ccecf8a4a868b85cf453a5990c7a2773391df70f1e7dbba1033cfb775a1",
    }
    assert set(report["max_token_trigram_jaccard"]) == {"train/dev", "train/test", "dev/test"}
    assert max(report["max_token_trigram_jaccard"].values()) < report["near_duplicate_threshold"]
    for split, evidence in report["splits"].items():
        data = (tmp_path / f"{split}.jsonl").read_bytes()
        assert evidence["count"] == len(data.splitlines())
        assert evidence["sha256"] == hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
