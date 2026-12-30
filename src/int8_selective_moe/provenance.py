"""Run identity and consistency checks. A digest does not authenticate the author."""
import hashlib
import json
import os
from importlib import metadata
from pathlib import Path
import re
import subprocess
import uuid

from .validation import validate_rows

ROOT = Path(__file__).resolve().parents[2]


def digest(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(value).hexdigest()


def sources(root):
    return {str(p.relative_to(root)): digest(p.read_bytes())
            for p in sorted((root / "src/int8_selective_moe").rglob("*.py"))}


def launch(mode, root=ROOT):
    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=root)

    commit = git("rev-parse", "HEAD").decode().strip()
    if git("status", "--porcelain", "--untracked-files=all", "--", "src", "modal_app.py"):
        raise ValueError("Commit benchmark sources before launching")
    files = sources(root)
    if f"src/int8_selective_moe/bench_{mode}.py" not in files:
        raise ValueError("Missing benchmark")
    for name, sha in files.items():
        if digest(git("show", f"{commit}:{name}")) != sha:
            raise ValueError("Source differs from commit")
    return dict(mode=mode, run_id=uuid.uuid4().hex, commit=commit, files=files)


def begin(mode, args, root=ROOT):
    raw = os.environ.get("MOE_LAUNCH")
    source = json.loads(raw) if raw else launch(mode, root)
    if (source["mode"] != mode or source["files"] != sources(root)
            or not re.fullmatch("[a-f0-9]{40}", source["commit"])
            or not re.fullmatch("[a-f0-9]{32}", source["run_id"])):
        raise ValueError("Benchmark source mismatch")
    config = {k: v for k, v in vars(args).items() if k != "output"}
    versions = {}
    for package in ("torch", "triton", "transformers", "datasets", "accelerate"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return dict(source=source, config=config, config_sha256=digest(config), packages=versions)


def pin_model(model, evidence):
    from huggingface_hub import model_info

    revision = model_info(model).sha
    if not re.fullmatch("[a-f0-9]{40}", revision or ""):
        raise ValueError("Missing model revision")
    evidence.update(model=model, model_revision=revision)
    return revision


def check_model(model, revision):
    if getattr(model.config, "_commit_hash", None) != revision:
        raise ValueError("Loaded model revision mismatch")


def validate(payload, source=None):
    evidence = payload["provenance"]
    if source is not None and source != evidence["source"]:
        raise ValueError("Different launch")
    config = evidence["config"]
    if digest(config) != evidence["config_sha256"] or type(config["seed"]) is not int:
        raise ValueError("Configuration mismatch")
    mode = evidence["source"]["mode"]
    validate_rows(payload, mode, config)
    if mode in ("moe", "decode"):
        if (payload["model"] != evidence["model"]
                or not re.fullmatch("[a-f0-9]{40}", evidence["model_revision"])
                or payload["smoke"] is not config["smoke"]):
            raise ValueError("Model or smoke setting mismatch")
    if mode == "moe":
        if (payload["model"] != config["model"] or payload["grouped"] is not config["grouped"]
                or not re.fullmatch("[a-f0-9]{64}", evidence["token_ids_sha256"])):
            raise ValueError("MoE input mismatch")
    if mode == "decode":
        prompts = {}
        for row in payload["results"]:
            key = row["batch"]
            sha = row["prompt_sha256"]
            if not re.fullmatch("[a-f0-9]{64}", sha) or prompts.setdefault(key, sha) != sha:
                raise ValueError("Decode prompt mismatch")
    if not payload["results"] or digest({k: v for k, v in payload.items() if k != "sha256"}) != payload["sha256"]:
        raise ValueError("Result digest mismatch")


def write(path, payload, evidence):
    result = dict(payload, provenance=evidence)
    result["sha256"] = digest(result)
    validate(result)
    save(path, result)


def save(path, result):
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(data)
