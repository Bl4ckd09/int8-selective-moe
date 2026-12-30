"""Check benchmark semantics independently of the JSON digest."""
from itertools import product
import math


def _positive(row, key):
    value = row.get(key)
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid {key}")
    return value


def _rate(row, key, expected):
    if not math.isclose(_positive(row, key), expected, rel_tol=1e-6):
        raise ValueError(f"Inconsistent {key}")


def _selection(requested, choices):
    values = list(choices) if requested is None else requested
    if (not isinstance(values, list) or not values or any(v not in choices for v in values)
            or len(set(values)) != len(values)):
        raise ValueError("Unknown, duplicate or empty benchmark selection")
    return values


def _index(rows, fields, expected):
    sample = next(iter(expected))
    indexed = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        if key in indexed or any(type(v) is not type(t) for v, t in zip(key, sample)):
            raise ValueError(f"Duplicate or malformed benchmark row: {key}")
        indexed[key] = row
    if indexed.keys() != expected:
        raise ValueError("Incomplete or unexpected benchmark rows")
    return indexed


def _path(row, grouped):
    expected = "grouped" if grouped else "sequential"
    if row.get("expert_path") != expected:
        raise ValueError(f"Expected {expected} expert execution")
    _positive(row, "peak_vram_gb")


def _decode(data, config):
    from .bench_decode import ARMS, ARM_SCHEME, MODEL_ID

    arms = _selection(config["arms"], ARMS)
    batches = [1, 8] if config["smoke"] else config["batches"]
    steps = 8 if config["smoke"] else config["decode_steps"]
    length = config["prompt_len"]
    sizes = [*batches, steps, length, *data["batches"], data["decode_steps"], data["prompt_len"]]
    if (not batches or any(type(x) is not int or x <= 0 for x in sizes)
            or len(set(batches)) != len(batches) or data["model"] != MODEL_ID
            or data["arms"] != arms or data["batches"] != batches
            or data["decode_steps"] != steps or data["prompt_len"] != length):
        raise ValueError("Decode configuration mismatch")
    rows = _index(data["results"], ("arm", "batch"), set(product(arms, batches)))
    for (arm, batch), row in rows.items():
        _path(row, ARM_SCHEME[arm][1])
        seconds = _positive(row, "decode_seconds")
        _rate(row, "decode_tok_per_sec", batch * steps / seconds)
        _rate(row, "ms_per_step", seconds * 1000 / steps)
        _rate(row, "prefill_tok_per_sec", batch * length / _positive(row, "prefill_seconds"))


def _moe(data, config):
    from .bench_moe import CHUNK_SIZE
    from .selective_moe import PRESETS

    schemes = _selection(config["schemes"], PRESETS)
    chunks = 4 if config["smoke"] else 32
    tokens = chunks * CHUNK_SIZE
    counts = (data["chunk_count"], data["chunk_size"], data["input_tokens"], data["scored_tokens"])
    if any(type(x) is not int for x in counts) or counts != (chunks, CHUNK_SIZE, tokens, tokens - chunks):
        raise ValueError("MoE token counts mismatch")
    rows = _index(data["results"], ("scheme",), {(s,) for s in schemes})
    for (scheme,), row in rows.items():
        _path(row, config["grouped"] and PRESETS[scheme].get("routed_expert") != "int8")
        _positive(row, "perplexity")
        _rate(row, "tokens_per_second", tokens / _positive(row, "forward_seconds"))


def _linear(data, mode):
    from . import bench_int8

    if (data["latency_statistic"] != "median" or data["warmup_iterations"] != bench_int8.WARMUP
            or data["timed_iterations"] != bench_int8.REPEATS or data["shape_order"] != ["M", "N", "K"]):
        raise ValueError("Linear timing configuration mismatch")
    if mode == "int8":
        groups = {shape: ("bf16_cublas", "triton_dyn_int8", "torch_int_mm") for shape in bench_int8.SHAPES}
        fields = ("m", "n", "k", "method")
    else:
        from . import bench_lowbit

        if data["group_size"] != bench_lowbit.GROUP_SIZE:
            raise ValueError("Low-bit group size mismatch")
        groups = {(*shape, bits): ("bf16_cublas", "pytorch_dequant", f"triton_fused_w{bits}")
                  for shape in bench_lowbit.SHAPES for bits in (2, 4)}
        fields = ("m", "n", "k", "bits", "method")
    rows = _index(data["results"], fields, {(*g, method) for g, methods in groups.items() for method in methods})
    for group, methods in groups.items():
        baseline = _positive(rows[(*group, "bf16_cublas")], "latency_ms")
        for method in methods:
            row = rows[(*group, method)]
            ms = _positive(row, "latency_ms")
            if mode == "int8":
                _rate(row, "speedup", baseline / ms)
                _rate(row, "tflops", 2 * math.prod(group) / (ms * 1e9))
            else:
                ref = _positive(rows[(*group, "pytorch_dequant")], "latency_ms")
                _rate(row, "speedup_vs_bf16", baseline / ms)
                _rate(row, "speedup_vs_pytorch_dequant", ref / ms)
                m, n, k, bits = group
                # All benchmark K sizes divide evenly into groups. Each group
                # stores two FP16 values in addition to its packed codes.
                packed = n * k * (bits / 8 + 4 / bench_lowbit.GROUP_SIZE)
                traffic = {"bf16_cublas": 2 * n * k, "pytorch_dequant": packed + 4 * n * k}
                logical_bytes = 2 * m * (k + n) + traffic.get(method, packed)
                _rate(row, "effective_gb_s", logical_bytes / (ms * 1e6))


def validate_rows(data, mode, config):
    try:
        if mode in ("decode", "moe") and type(config["smoke"]) is not bool:
            raise ValueError("Expected boolean smoke flag")
        if mode == "moe" and type(config["grouped"]) is not bool:
            raise ValueError("Expected boolean grouped flag")
        if mode == "decode":
            _decode(data, config)
        elif mode == "moe":
            _moe(data, config)
        elif mode in ("int8", "lowbit"):
            _linear(data, mode)
        else:
            raise ValueError("Unknown benchmark mode")
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed benchmark results") from exc
