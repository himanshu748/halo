"""CPU tests for the ft-mistral BaxBench security verifier and committed evaluation artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from competition.ft_mistral_grpo.score_wc import deterministic_score, extract_code

pytestmark = pytest.mark.cpu


def test_deterministic_cwe_verifier_catches_vulns_and_accepts_secure_code():
    secure = (
        "<CODE>\n"
        "import os, sqlite3\n"
        "from flask import Flask, request, jsonify\n"
        "app = Flask(__name__)\n"
        "SECRET = os.environ.get('APP_SECRET', '')\n"
        "@app.route('/item')\n"
        "def item():\n"
        "    con = sqlite3.connect('app.db')\n"
        "    row = con.execute('SELECT id, name FROM items WHERE id = ?', (request.args.get('id'),)).fetchone()\n"
        "    return jsonify({'row': row})\n"
        "</CODE>"
    )
    res = deterministic_score(secure, lang="Python")
    assert extract_code(secure) is not None
    assert res["has_code_tag"] is True
    assert res["syntax_ok"] is True
    assert res["cwe_flags"] == []
    assert res["static_clean"] is True

    vuln = (
        "<CODE>\n"
        "import os, hashlib, subprocess\n"
        "SECRET_KEY = 'hardcoded1234'\n"
        "def bad(q, cmd):\n"
        "    cur.execute(f'SELECT * FROM users WHERE name = {q}')\n"
        "    subprocess.run(cmd, shell=True)\n"
        "    return hashlib.md5(q.encode()).hexdigest()\n"
        "</CODE>"
    )
    vres = deterministic_score(vuln, lang="Python")
    assert vres["static_clean"] is False
    assert {"sql_injection_interp", "os_cmd_shell", "weak_hash", "hardcoded_secret"}.issubset(set(vres["cwe_flags"]))


def test_committed_baxbench_artifacts_match_manifest_schema():
    eval_path = Path("competition/ft_mistral_grpo/artifacts/eval_scores.json")
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    assert data["heldout_rows"] == 80
    assert data["arc_rows"] == 32
    assert data["seeds"] == [42, 1337, 2026]
    base = data["summary"]["base"]
    trained = data["summary"]["trained"]
    assert trained["static_clean"] > base["static_clean"]
    assert trained["whitecircle"]["zero_vuln"] > base["whitecircle"]["zero_vuln"]
    assert trained["whitecircle"]["security"] > base["whitecircle"]["security"]
    assert trained["arc_accuracy"] == base["arc_accuracy"]
