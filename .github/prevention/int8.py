"""Guard ordinary Python socket use in the reviewed offline probes."""
import sys
import json
import __future__
import ast
import math
from pathlib import Path
from types import SimpleNamespace


def offline(event, args):
    if event in {'socket.connect', 'socket.bind', 'socket.sendto', 'socket.sendmsg',
                 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'}:
        raise PermissionError('offline source probe')


sys.addaudithook(offline)
mutant = sys.argv[1] == 'mutant'


def extract(path, names, **env):
    tree = ast.parse(Path(path).read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and n.name in names.split()]
    exec(compile(tree, path, 'exec', __future__.annotations.compiler_flag), env)
    return SimpleNamespace(**env)


def int8(mutant):
    import torch
    lib = extract('src/int8_selective_moe/int8_linear.py',
                  '_quantize_rows quantize_activations_per_row_ref int8_linear_ref', torch=torch)
    weight = torch.tensor([[127, -127]], dtype=torch.int8)
    scale = torch.tensor([1 / 127])
    x = torch.tensor([[2., -2.]])
    result = lib.int8_linear_ref(x, weight, scale, torch.tensor([0. if mutant else 1.]))
    return dict(biased_dot=math.isclose(result.item(), 5., abs_tol=1e-5),
                preserves_fp16=lib.int8_linear_ref(x.half(), weight, scale).dtype == torch.float16)


result = int8(mutant)
print(json.dumps(result, allow_nan=False))
