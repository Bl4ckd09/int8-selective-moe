"""Run a benchmark on Modal L40S and download its result JSON."""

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


@app.function(image=image, gpu="L40S", timeout=3600, volumes={"/hf-cache": cache})
def benchmark(mode: str, schemes: list[str], smoke: bool, grouped: bool = False) -> str:
    name = "moe_grouped_l40s.json" if grouped and mode == "moe" else RESULTS[mode]
    path = Path("/tmp") / name
    cmd = [sys.executable, "-m", f"int8_selective_moe.bench_{mode}", "--output", str(path)]
    if schemes:
        cmd.extend(["--arms" if mode == "decode" else "--schemes", *schemes])
    if smoke:
        cmd.append("--smoke")
    if grouped:
        cmd.append("--grouped")
    try:
        subprocess.run(cmd, check=True)
    finally:
        if mode in ("moe", "decode"):
            cache.commit()
    return path.read_text(encoding="utf-8")


@app.local_entrypoint()
def main(mode: str = "int8", schemes: str = "", smoke: bool = False, grouped: bool = False):
    if mode not in RESULTS:
        raise SystemExit(f"--mode must be one of: {', '.join(RESULTS)}")
    if mode not in ("moe", "decode") and (schemes or smoke or grouped):
        raise SystemExit("--schemes, --smoke, and --grouped require --mode moe or decode")
    if mode == "decode" and grouped:
        raise SystemExit("--grouped requires --mode moe")
    selected = schemes.replace(",", " ").split()
    payload = benchmark.remote(mode, selected, smoke, grouped)
    name = "moe_grouped_l40s.json" if grouped else RESULTS[mode]
    path = Path("results") / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    print(path)
