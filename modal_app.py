"""Run a benchmark on Modal L40S and download its result JSON."""

import json
import os
from pathlib import Path
import subprocess
import sys

import modal


app = modal.App("int8-selective-moe")
cache = modal.Volume.from_name("int8-selective-moe-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1", "triton==3.1.0", "transformers==4.51.3",
        "datasets==3.6.0", "accelerate==1.6.0",
    )
    .env({"HF_HOME": "/hf-cache", "PYTHONPATH": "/root/src"})
    .add_local_dir(Path(__file__).resolve().parent / "src", remote_path="/root/src")
)
RESULTS = {
    "int8": "int8_bench_l40s.json", "moe": "moe_selective_l40s.json", "lowbit": "lowbit_bench_l40s.json",
    "decode": "moe_decode_l40s.json",
}
DEFAULT_MOE_MODEL = "Qwen/Qwen1.5-MoE-A2.7B-Chat"


def _result_name(mode: str, grouped: bool, model: str = "") -> str:
    if mode == "moe" and model and model != DEFAULT_MOE_MODEL:
        slug = "olmoe" if "olmoe" in model.lower() else "".join(
            ch if ch.isalnum() else "_" for ch in model.rsplit("/", 1)[-1].lower()
        ).strip("_") or "model"
        return f"moe_{slug}_l40s.json"
    if grouped and mode == "moe":
        return "moe_grouped_l40s.json"
    return RESULTS[mode]


@app.function(image=image, gpu="L40S", timeout=3600, volumes={"/hf-cache": cache})
def benchmark(source: dict, seed: int, mode: str, schemes: list[str], smoke: bool, grouped: bool = False, model: str = "") -> str:
    name = _result_name(mode, grouped, model)
    path = Path("/tmp") / source["run_id"] / name
    cmd = [sys.executable, "-m", f"int8_selective_moe.bench_{mode}", "--output", str(path), "--seed", str(seed)]
    if schemes:
        cmd.extend(["--arms" if mode == "decode" else "--schemes", *schemes])
    if smoke:
        cmd.append("--smoke")
    if grouped:
        cmd.append("--grouped")
    if model and mode == "moe":
        cmd.extend(["--model", model])
    try:
        subprocess.run(cmd, check=True, env=dict(os.environ, MOE_LAUNCH=json.dumps(source)))
    finally:
        if mode in ("moe", "decode"):
            cache.commit()
    return path.read_text(encoding="utf-8")


@app.local_entrypoint()
def main(mode: str = "int8", schemes: str = "", smoke: bool = False, grouped: bool = False, model: str = "", seed: int = 0):
    from int8_selective_moe import provenance

    if mode not in RESULTS:
        raise SystemExit(f"--mode must be one of: {', '.join(RESULTS)}")
    if mode not in ("moe", "decode") and (schemes or smoke or grouped):
        raise SystemExit("--schemes, --smoke, and --grouped require --mode moe or decode")
    if mode == "decode" and grouped:
        raise SystemExit("--grouped requires --mode moe")
    if model and mode != "moe":
        raise SystemExit("--model requires --mode moe")
    selected = schemes.replace(",", " ").split()
    root = Path(__file__).resolve().parent
    source = provenance.launch(mode, root)
    payload = json.loads(benchmark.remote(source, seed, mode, selected, smoke, grouped, model))
    provenance.validate(payload, source)
    config = payload["provenance"]["config"]
    expected = {"seed": seed}
    if mode == "moe":
        expected.update(model=model or DEFAULT_MOE_MODEL, schemes=selected or None,
                        smoke=smoke, grouped=grouped)
    elif mode == "decode":
        expected.update(arms=selected or None, smoke=smoke)
    if any(config[k] != v for k, v in expected.items()):
        raise ValueError("Returned benchmark differs from request")
    path = root / "results" / "runs" / source["run_id"] / _result_name(mode, grouped, model)
    provenance.save(path, payload)
    print(path)
