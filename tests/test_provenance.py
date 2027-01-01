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
    from int8_selective_moe.bench_decode import MODEL_ID
    evidence = p.begin("decode", Namespace(seed=7, smoke=True, arms=["bf16_seq"],
                                           batches=[1, 8, 32], prompt_len=128, decode_steps=64), repo)
    evidence.update(model=MODEL_ID, model_revision="a"*40)
    source = evidence["source"]
    path = repo / "runs" / source["run_id"] / "moe_decode_example.json"
    row = dict(arm="bf16_seq", batch=1, prompt_sha256="b"*64, prefill_tok_per_sec=10,
               decode_tok_per_sec=1, ms_per_step=1000, peak_vram_gb=1)
    row.update(expert_path="sequential", decode_seconds=8, prefill_seconds=12.8)
    counts = dict(routed_expert=3, shared_expert=0, router=1, attention=4, other=1)
    row.update(counts_by_role=counts, replaced_by_role=dict.fromkeys(counts, 0),
               effective_bits=16, packed_weight_gb=0.5, bf16_weight_gb=0.5)
    result = dict(results=[row, dict(row, batch=8, decode_tok_per_sec=8, prefill_seconds=102.4)],
                  model=MODEL_ID, smoke=True, arms=["bf16_seq"], batches=[1, 8], prompt_len=128, decode_steps=8)
    p.write(path, result, evidence)
    assert "smoke" in render_report(path.parent)
    assert "sequential" in render_report(path.parent)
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


def _publish(repo, mode, config, payload):
    evidence = p.begin(mode, Namespace(seed=7, **config), repo)
    if mode in ("moe", "decode"):
        evidence.update(model=payload["model"], model_revision="a"*40, token_ids_sha256="b"*64)
    path = repo / "runs" / evidence["source"]["run_id"] / "sample.json"
    p.write(path, payload, evidence)
    return _load(path)


def _drift(rows, field):
    # Keep every row internally consistent, even across batches of one arm.
    for row in rows:
        if field == "bf16_weight_gb":
            row["bf16_weight_gb"] *= 2
            row["effective_bits"] /= 2
        else:
            row["counts_by_role"]["routed_expert"] += 3
            row["replaced_by_role"]["routed_expert"] += 3


@pytest.mark.parametrize("fault", ["missing", "duplicate", "unknown", "rate", "step", "prefill",
                                   "header", "prompt", "path", "zero", "bool", "bad_header", "bad_smoke",
                                   "bits", "no_replacements", "wrong_baseline", "size_drift",
                                   "bf16_weight_gb", "counts_by_role"])
def test_decode_rejects_bad_rows_before_hashing(repo, fault):
    data = json.loads((Path(__file__).parents[1] / "results/moe_decode_l40s.json").read_text())
    config = dict(arms=None, batches=[1, 8, 32], smoke=False, prompt_len=128, decode_steps=64)
    rows = data["results"]
    for row in rows:
        row.update(prompt_sha256=p.digest(row["batch"]),
                   expert_path="sequential" if row["arm"] == "bf16_seq" else "grouped",
                   prefill_seconds=row["batch"] * 128 / row["prefill_tok_per_sec"],
                   decode_seconds=row["batch"] * 64 / row["decode_tok_per_sec"])
    _publish(repo, "decode", config, data)
    first = rows[0]
    quant = next(r for r in rows if r["arm"] == "selective_w4_bf16")
    arm_rows = [r for r in rows if r["arm"] == quant["arm"]]
    mutations = {
        "bf16_weight_gb": lambda: _drift(arm_rows, fault),
        "counts_by_role": lambda: _drift(arm_rows, fault),
        "missing": lambda: rows.pop(),
        "duplicate": lambda: rows.append(first),
        "unknown": lambda: first.update(arm="other"),
        "rate": lambda: first.update(decode_tok_per_sec=999999),
        "step": lambda: first.update(ms_per_step=1),
        "prefill": lambda: first.update(prefill_tok_per_sec=1),
        "header": lambda: data.update(decode_steps=8),
        "prompt": lambda: first.update(prompt_sha256="f"*64),
        "path": lambda: first.update(expert_path="grouped"),
        "zero": lambda: first.update(decode_seconds=0),
        "bool": lambda: first.update(batch=True),
        "bad_header": lambda: data.update(batches=[True, 8, 32]),
        "bad_smoke": lambda: (data.update(smoke=0), config.update(smoke=0)),
        "bits": lambda: quant.update(effective_bits=16),
        "no_replacements": lambda: quant["replaced_by_role"].update(routed_expert=0),
        "wrong_baseline": lambda: first.update(effective_bits=8, packed_weight_gb=first["bf16_weight_gb"]/2),
        "size_drift": lambda: quant.update(effective_bits=4, packed_weight_gb=quant["bf16_weight_gb"]/4),
    }
    mutations[fault]()
    with pytest.raises(ValueError):
        _publish(repo, "decode", config, data)


@pytest.mark.parametrize("mode", ["int8", "lowbit"])
def test_linear_rows(repo, mode):
    data = json.loads((Path(__file__).parents[1] / f"results/{mode}_bench_l40s.json").read_text())
    _publish(repo, mode, {}, data)
    rate = "tflops" if mode == "int8" else "effective_gb_s"
    data["results"][1][rate] *= 2
    with pytest.raises(ValueError):
        _publish(repo, mode, {}, data)
    data["results"][1][rate] /= 2
    data["results"][1]["latency_ms"] *= 2
    with pytest.raises(ValueError):
        _publish(repo, mode, {}, data)
    data["results"][1]["latency_ms"] /= 2
    data["results"].pop()
    with pytest.raises(ValueError):
        _publish(repo, mode, {}, data)


@pytest.mark.parametrize("mode,field,value", [
    ("int8", "cosine_sim", 2), ("int8", "cosine_sim", -1.1), ("int8", "cosine_sim", True),
    ("int8", "rel_l2_err", -1), ("int8", "max_abs_err", -2), ("lowbit", "max_abs_err", -1),
])
def test_invalid_linear_accuracy(repo, mode, field, value):
    data = json.loads((Path(__file__).parents[1] / f"results/{mode}_bench_l40s.json").read_text())
    data["results"][1][field] = value
    with pytest.raises(ValueError, match=field):
        _publish(repo, mode, {}, data)


@pytest.mark.parametrize("mode,method,field,value", [
    ("int8", "bf16_cublas", "max_abs_err", 0.01),
    ("int8", "bf16_cublas", "rel_l2_err", 0.01),
    ("int8", "bf16_cublas", "cosine_sim", 0.999),
    ("lowbit", "pytorch_dequant", "max_abs_err", 0.01),
])
def test_reference_accuracy(repo, mode, method, field, value):
    data = json.loads((Path(__file__).parents[1] / f"results/{mode}_bench_l40s.json").read_text())
    row = next(r for r in reversed(data["results"]) if r["method"] == method)
    row[field] = value
    with pytest.raises(ValueError, match=field):
        _publish(repo, mode, {}, data)


def _moe_fixture(dataset="selective"):
    data = json.loads((Path(__file__).parents[1] / f"results/moe_{dataset}_l40s.json").read_text())
    data["grouped"] = True
    config = dict(model=data["model"], grouped=True, smoke=False, schemes=[r["scheme"] for r in data["results"]])
    for row in data["results"]:
        row["expert_path"] = "sequential" if row["scheme"] == "uniform_w8a8" else "grouped"
        row["forward_seconds"] = data["input_tokens"] / row["tokens_per_second"]
    return config, data


@pytest.mark.parametrize("field,value", [
    ("perplexity", 0.5), ("effective_bits", 0.1), ("packed_weight_gb", -1),
    ("bf16_weight_gb", True), ("replaced_by_role.routed_expert", 0),
    ("replaced_by_role.router", 1), ("counts_by_role.other", True),
    ("counts_by_role.shared_expert", -1), ("replaced_by_role.attention", 96.0),
    ("counts_by_role.unexpected", 0), ("replaced_by_role", None),
])
def test_invalid_moe_measurements(repo, field, value):
    config, data = _moe_fixture()
    row = next(r for r in data["results"] if r["scheme"] == "selective_w2_int8")
    parent, _, key = field.rpartition(".")
    (row[parent] if parent else row)[key] = value
    with pytest.raises(ValueError):
        _publish(repo, "moe", config, data)


@pytest.mark.parametrize("field", ["bf16_weight_gb", "counts_by_role"])
def test_model_drift_across_schemes(repo, field):
    config, data = _moe_fixture()
    _drift([data["results"][-1]], field)
    with pytest.raises(ValueError, match=field):
        _publish(repo, "moe", config, data)


def test_no_shared_experts_and_unit_perplexity(repo):
    config, data = _moe_fixture("olmoe")
    data["results"][0]["perplexity"] = 1
    _publish(repo, "moe", config, data)


def test_moe_rows(repo):
    config, data = _moe_fixture()
    _publish(repo, "moe", config, data)
    data["results"][1]["expert_path"] = "grouped"
    with pytest.raises(ValueError):
        _publish(repo, "moe", config, data)
    data["results"][1]["expert_path"] = "sequential"
    data["results"].pop()
    with pytest.raises(ValueError):
        _publish(repo, "moe", config, data)


def test_historical_probe_verdicts():
    """Check the specific saved failures without executing generated Python."""
    import ast

    root = Path(__file__).parents[1]
    tables = (root / "RESULTS.md").read_text().split("## Track E:")
    for index, dataset, scheme, verdict in [
        (0, "selective", "selective_w2_int8", "408 / infinite recursion / Tokyo"),
        (1, "olmoe", "selective_w2_int8", "wrong (120) / syntax error / Tokyo"),
        (1, "olmoe", "selective_w2_quant_router_shared", "incomplete / missing return / Tokyo"),
    ]:
        rows = json.loads((root / f"results/moe_{dataset}_l40s.json").read_text())["results"]
        probes, = [r["probes"] for r in rows if r["scheme"] == scheme]
        code = probes["code"]["completion"].split("```python\n")[1].split("```")[0]
        if dataset == "selective":
            fn = ast.parse(code).body[0]
            assert isinstance(fn.body[0], ast.Return)
            assert ast.unparse(fn.body[0].value) == "largestElement(list)"
            assert fn.name == "largestElement"
        elif scheme == "selective_w2_int8":
            with pytest.raises(SyntaxError):
                ast.parse(code)
            assert "17 times 24 is 120" in probes["math"]["completion"]
        else:
            branch = ast.parse(code).body[0].body[0]
            assert isinstance(branch, ast.If)
            assert not any(isinstance(node, ast.Return) for node in branch.orelse)
        line, = [r for r in tables[index].splitlines() if r.startswith(f"| `{scheme}` |") and "Tokyo" in r]
        assert verdict in line
    assert "gets all three probes right" not in tables[0]
