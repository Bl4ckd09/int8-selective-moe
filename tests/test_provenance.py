from argparse import Namespace
import json
from pathlib import Path
import subprocess

import pytest

from int8_selective_moe import provenance as p
from int8_selective_moe.report import _load, render_report


@pytest.fixture
def repo(tmp_path):
    src = tmp_path / "src/int8_selective_moe"
    src.mkdir(parents=True)
    for mode in ("decode", "moe", "lowbit", "int8"):
        (src / f"bench_{mode}.py").write_text("pass")
    for cmd in (["init", "-q"], ["add", "."], ["-c", "user.name=test", "-c",
                "user.email=test@example.invalid", "-c", "commit.gpgsign=false", "commit", "-qm", "fixture"]):
        subprocess.run(["git", *cmd], cwd=tmp_path, check=True)
    return tmp_path


@pytest.mark.parametrize("mode", ["decode", "moe", "int8", "lowbit"])
def test_launch(repo, mode, monkeypatch):
    source = p.launch(mode, repo)
    assert source["run_id"] != p.launch(mode, repo)["run_id"]
    monkeypatch.setenv("MOE_LAUNCH", json.dumps(source))
    args = Namespace(seed=7)
    assert p.begin(mode, args, repo)["source"] == source
    (repo / "src/int8_selective_moe/bench_moe.py").write_text("changed")
    with pytest.raises(ValueError, match="source"):
        p.begin(mode, args, repo)
    with pytest.raises(ValueError, match="Commit"):
        p.launch(mode, repo)


def test_output_and_mutations(repo):
    evidence = p.begin("decode", Namespace(seed=7, smoke=True), repo)
    evidence.update(model="model", model_revision="a"*40)
    source = evidence["source"]
    path = repo / "runs" / source["run_id"] / "moe_decode_example.json"
    row = dict(arm="bf16_seq", batch=1, prompt_sha256="b"*64, prefill_tok_per_sec=10,
               decode_tok_per_sec=1, ms_per_step=1000, peak_vram_gb=1)
    result = dict(results=[row], model="model", smoke=True)
    p.write(path, result, evidence)
    assert "smoke" in render_report(path.parent)
    with pytest.raises(FileExistsError):
        p.write(path, result, evidence)
    with pytest.raises(ValueError, match="Different launch"):
        p.validate(_load(path), p.launch("decode", repo))
    for mutate in (
        lambda d: d["provenance"]["config"].update(seed=8),
        lambda d: d["provenance"].update(model_revision="c"*40),
        lambda d: d.update(smoke=False),
        lambda d: d["results"][0].update(decode_tok_per_sec=99),
        lambda d: d["results"].append(dict(row, arm="bf16_grouped", prompt_sha256="f"*64)),
    ):
        payload = _load(path)
        mutate(payload)
        with pytest.raises(ValueError):
            p.validate(payload, source)
    with pytest.raises(ValueError, match="revision"):
        p.check_model(Namespace(config=Namespace(_commit_hash="d"*40)), "a"*40)


def test_published_int8_ratios():
    root = Path(__file__).resolve().parents[1]
    rows = json.loads((root / "results/int8_bench_l40s.json").read_text())["results"]
    table = (root / "RESULTS.md").read_text().split("## Track B")[0]
    assert len(rows) == 24
    for baseline, triton, reference in zip(*[iter(rows)]*3):
        shape = tuple(triton[k] for k in ("m", "n", "k"))
        line, = [line for line in table.splitlines() if line.startswith(f"| `{shape}`")]
        cells = line.replace("*", "").split("|")
        for col, other in ((4, baseline), (6, reference)):
            assert cells[col].strip() == f"{other['latency_ms']/triton['latency_ms']:.2f}x"
