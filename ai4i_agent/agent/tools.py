"""Deterministic industrial-network helpers and isolated subprocess python_calc sandbox."""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Deterministic textbook helper functions (Hoàng Minh Sơn, 2006)
# ---------------------------------------------------------------------------

def _clean_bits(bits: str) -> str:
    cleaned = "".join(ch for ch in str(bits) if ch in ("0", "1"))
    if not cleaned:
        raise ValueError("Bit sequence must contain at least one '0' or '1'.")
    return cleaned


def _xor_divide(dividend: list[int], divisor: list[int]) -> list[int]:
    buf = list(dividend)
    n = len(divisor)
    for i in range(len(buf) - n + 1):
        if buf[i] == 1:
            for j in range(n):
                buf[i + j] ^= divisor[j]
    return buf[-(n - 1):] if n > 1 else []


def crc_remainder(data: str, poly: str, pad: bool = False) -> str:
    """Compute CRC remainder for binary data I and generator polynomial G (book p.73-74)."""
    d_str = _clean_bits(data)
    g_str = _clean_bits(poly)
    if g_str[0] != "1" or len(g_str) < 2:
        raise ValueError("Generator polynomial G must start with '1' and have length >= 2.")
    r_len = len(g_str) - 1
    dividend = [int(b) for b in d_str] + [0] * r_len
    divisor = [int(b) for b in g_str]
    rem = _xor_divide(dividend, divisor)
    rem_str = "".join(str(b) for b in rem)
    if pad:
        return rem_str
    stripped = rem_str.lstrip("0")
    return stripped if stripped else "0"


def crc_verify(received: str, poly: str) -> bool:
    """Return True if received frame D' divides cleanly by generator G (book p.74)."""
    r_str = _clean_bits(received)
    g_str = _clean_bits(poly)
    if len(r_str) < len(g_str):
        return False
    rem = _xor_divide([int(b) for b in r_str], [int(b) for b in g_str])
    return all(b == 0 for b in rem)


def parity(bits: str, mode: str = "even") -> str:
    """Compute single parity bit ('0' or '1') for even or odd parity (book p.70)."""
    b_str = _clean_bits(bits)
    ones = b_str.count("1")
    mode_l = mode.lower()
    if mode_l in ("even", "chan", "chẵn"):
        return "0" if ones % 2 == 0 else "1"
    if mode_l in ("odd", "le", "lẻ"):
        return "1" if ones % 2 == 0 else "0"
    raise ValueError(f"Unsupported parity mode: {mode}")


def parity_2d(rows: list[str], mode: str = "even") -> dict[str, Any]:
    """Compute 2D block parity bits (row parities, col parities, corner parity; book p.71-72)."""
    if not rows:
        raise ValueError("rows must be non-empty.")
    cleaned = [_clean_bits(r) for r in rows]
    width = len(cleaned[0])
    if any(len(r) != width for r in cleaned):
        raise ValueError("All rows in 2D parity block must have equal length.")
    row_p = [parity(r, mode=mode) for r in cleaned]
    col_p = [parity("".join(r[c] for r in cleaned), mode=mode) for c in range(width)]
    corner_p = parity("".join(row_p), mode=mode)
    return {
        "row_parities": row_p,
        "col_parities": col_p,
        "corner_parity": corner_p,
        "hamming_distance": 4,
    }


def bit_stuff(bits: str, n: int = 5) -> str:
    """Insert a '0' bit after n consecutive '1' bits (book p.75, CAN n=5)."""
    if n < 1:
        raise ValueError("n must be >= 1.")
    b_str = _clean_bits(bits)
    out: list[str] = []
    ones = 0
    for ch in b_str:
        out.append(ch)
        if ch == "1":
            ones += 1
            if ones == n:
                out.append("0")
                ones = 0
        else:
            ones = 0
    return "".join(out)


def bit_destuff(bits: str, n: int = 5) -> str:
    """Remove stuffed '0' after n consecutive '1's; raise ValueError on n+1 consecutive '1's."""
    if n < 1:
        raise ValueError("n must be >= 1.")
    b_str = _clean_bits(bits)
    out: list[str] = []
    ones = 0
    i = 0
    while i < len(b_str):
        ch = b_str[i]
        out.append(ch)
        if ch == "1":
            ones += 1
            if ones == n:
                if i + 1 < len(b_str):
                    nxt = b_str[i + 1]
                    if nxt == "0":
                        i += 1  # skip stuffed zero
                        ones = 0
                    else:
                        raise ValueError(f"Detected {n + 1} consecutive '1' bits at index {i + 1} (error).")
        else:
            ones = 0
        i += 1
    return "".join(out)


def hamming_distance(a: str, b: str) -> int:
    """Compute bitwise Hamming distance between two equal-length bit strings."""
    a_s = _clean_bits(a)
    b_s = _clean_bits(b)
    if len(a_s) != len(b_s):
        raise ValueError("Bit strings must have equal length.")
    return sum(c1 != c2 for c1, c2 in zip(a_s, b_s))


def t_bit(v_bps: float) -> float:
    return 1.0 / v_bps


def t_prop(length_m: float, k: float = 0.67, c: float = 3e8) -> float:
    return length_m / (k * c)


def csma_cd_max_len(v_bps: float, n_bits: int, k: float = 0.67, c: float = 3e8) -> float:
    """From T_frame > 2*T_S => l*v < (k*c/2)*n (~1e8 * n for k=0.67)."""
    return (k * c / 2.0) * n_bits / v_bps


def csma_ca_max_len(v_bps: float, k: float = 0.67, c: float = 3e8) -> float:
    """From T_B > 2*T_S => l*v < k*c/2 (~1e8 for k=0.67)."""
    return (k * c / 2.0) / v_bps


def mtbf_seconds(n_bits: int, v_bps: float, ber: float) -> float:
    """T_MTBF = n / (v * R) in seconds (book p.68)."""
    return n_bits / (v_bps * ber)


def efficiency_e(m_data_bits: int, n_total_bits: int, ber: float) -> float:
    """Transmission efficiency E = m * (1 - p)^n / n (book p.69)."""
    return m_data_bits * ((1.0 - ber) ** n_total_bits) / n_total_bits


def nyquist_rate(bandwidth_hz: float, levels_x: int) -> float:
    """C = 2 * H * log2(X) bit/s (book p.102)."""
    return 2.0 * bandwidth_hz * math.log2(levels_x)


def shannon_capacity(bandwidth_hz: float, snr_linear: float) -> float:
    """C = H * log2(1 + S/N) bit/s (book p.102)."""
    return bandwidth_hz * math.log2(1.0 + snr_linear)


def asi_cycle_ms(num_telegrams: int, bits_per_telegram: int = 25, bit_time_us: float = 6.0) -> float:
    """AS-i bus cycle time in ms (book p.210)."""
    return num_telegrams * bits_per_telegram * bit_time_us / 1000.0


def ethernet_efficiency(length_m: float, v_bps: float, frame_bits: int, c_prop: float = 2e8) -> float:
    """Maximum Ethernet efficiency 1 / (1 + 2*e*v*l / (c*n)) (book p.230)."""
    return 1.0 / (1.0 + (2.0 * math.e * v_bps * length_m) / (c_prop * frame_bits))


def beb_collision_prob(attempt_i: int, prev_prob: float | None = None) -> float:
    """BEB re-collision probability helper (book p.230): 0.5, 0.125, 0.015625..."""
    if attempt_i < 1:
        raise ValueError("attempt_i must be >= 1.")
    if prev_prob is not None:
        return prev_prob / (2.0 ** (attempt_i - 1))
    p = 0.5
    for k in range(2, attempt_i + 1):
        p = p / (2.0 ** (k - 1))
    return p


def fiber_na(n1: float, n2: float) -> float:
    """Numerical aperture sin(phi) = sqrt(n1^2 - n2^2)."""
    return math.sqrt(n1 * n1 - n2 * n2)


# ---------------------------------------------------------------------------
# AST whitelist & isolated subprocess sandbox for python_calc
# ---------------------------------------------------------------------------

_ALLOWED_MATH_ATTRS = {
    name for name in dir(math) if not name.startswith("_")
}

_ALLOWED_NAMES = {
    "math", "abs", "min", "max", "round", "sum", "len", "int", "float", "str", "bool",
    "list", "tuple", "dict", "set", "range", "enumerate", "zip", "pow",
    "True", "False", "None",
    # Textbook helpers
    "crc_remainder", "crc_verify", "parity", "parity_2d", "bit_stuff", "bit_destuff",
    "hamming_distance", "t_bit", "t_prop", "csma_cd_max_len", "csma_ca_max_len",
    "mtbf_seconds", "efficiency_e", "nyquist_rate", "shannon_capacity",
    "asi_cycle_ms", "ethernet_efficiency", "beb_collision_prob", "fiber_na",
} | _ALLOWED_MATH_ATTRS

_ALLOWED_AST_NODES = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
    ast.Call, ast.Name, ast.Load, ast.Store, ast.Constant,
    ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Subscript, ast.Slice,
    ast.ListComp, ast.GeneratorExp, ast.comprehension,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.BitXor, ast.BitAnd, ast.BitOr, ast.RShift, ast.Invert,
    ast.Attribute, ast.keyword, ast.If, ast.For,
)


def _strip_benign_math_imports(code: str) -> str:
    """Remove harmless `import math` / `from math import ...` lines before AST validation."""
    tree = ast.parse(code, mode="exec")
    kept_lines = code.splitlines()
    remove_line_nos: set[int] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            if all(alias.name == "math" and (alias.asname in (None, "math")) for alias in node.names):
                for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                    remove_line_nos.add(ln)
            else:
                raise SecurityError("Disallowed import statement.")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "math" and all(
                alias.asname in (None, alias.name) and alias.name in _ALLOWED_MATH_ATTRS
                for alias in node.names
            ):
                for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                    remove_line_nos.add(ln)
            else:
                raise SecurityError("Disallowed from-import statement.")
    if not remove_line_nos:
        return code
    return "\n".join(line for idx, line in enumerate(kept_lines, start=1) if idx not in remove_line_nos)


class SecurityError(ValueError):
    """Raised when python_calc input violates AST or sandbox rules."""


def validate_python_ast(code: str) -> ast.Module:
    """Validate code against strict AST whitelist (no dunders, no arbitrary attributes/imports)."""
    cleaned_code = _strip_benign_math_imports(code)
    tree = ast.parse(cleaned_code, mode="exec")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise SecurityError(f"Disallowed syntax node: {type(node).__name__}")
        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise SecurityError(f"Underscore identifier blocked: {node.id}")
            if isinstance(node.ctx, ast.Load):
                # Allow locally assigned variable names OR whitelisted globals
                pass
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SecurityError(f"Underscore attribute blocked: {node.attr}")
            if isinstance(node.value, ast.Name) and node.value.id == "math":
                if node.attr not in _ALLOWED_MATH_ATTRS:
                    raise SecurityError(f"Disallowed math attribute: {node.attr}")
            else:
                raise SecurityError(f"Attribute access only allowed on math.<attr>, got: {ast.dump(node)}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(node.right.value) > 10000:
                    raise SecurityError("Exponent exceeds sandbox safety cap (10000).")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for seq_side, rep_side in ((node.left, node.right), (node.right, node.left)):
                is_seq = isinstance(seq_side, (ast.List, ast.Tuple)) or (
                    isinstance(seq_side, ast.Constant) and isinstance(seq_side.value, (str, bytes))
                )
                if (
                    is_seq
                    and isinstance(rep_side, ast.Constant)
                    and isinstance(rep_side.value, int)
                    and rep_side.value > 100000
                ):
                    raise SecurityError("Sequence repetition exceeds safety cap (100000).")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id.startswith("_") or node.func.id not in _ALLOWED_NAMES:
                    raise SecurityError(f"Function '{node.func.id}' is not whitelisted.")
    return tree


_SAFE_WORKER_CODE = r'''
import ast, json, math, sys
try:
    sys.set_int_max_str_digits(4300)
except Exception:
    pass
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
except Exception:
    pass

tools_dir = sys.argv[1]
sys.path.insert(0, tools_dir)
import tools as _t

code = sys.stdin.read()
tree = _t.validate_python_ast(code)

safe_builtins = {
    "abs": abs, "min": min, "max": max, "round": round, "sum": sum, "len": len,
    "int": int, "float": float, "str": str, "bool": bool, "list": list,
    "tuple": tuple, "dict": dict, "set": set, "range": range,
    "enumerate": enumerate, "zip": zip, "pow": pow,
}
ns = {"__builtins__": safe_builtins, "math": math}
for fn_name in _t._ALLOWED_NAMES:
    if hasattr(_t, fn_name):
        ns[fn_name] = getattr(_t, fn_name)
    elif fn_name in math.__dict__ and not fn_name.startswith("_"):
        ns[fn_name] = math.__dict__[fn_name]

# Guard large powers and sequence repetitions inside runtime too
orig_pow = pow
def safe_pow(a, b, *args):
    if isinstance(b, (int, float)) and abs(b) > 10000:
        raise ValueError("Exponent exceeds 10000")
    return orig_pow(a, b, *args)

def safe_mult(a, b):
    if isinstance(a, (str, bytes, list, tuple)) and isinstance(b, int) and b > 100000:
        raise ValueError("Sequence repetition exceeds 100000")
    if isinstance(b, (str, bytes, list, tuple)) and isinstance(a, int) and a > 100000:
        raise ValueError("Sequence repetition exceeds 100000")
    return a * b

class _RuntimeGuardTransformer(ast.NodeTransformer):
    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.copy_location(
                ast.Call(func=ast.Name(id="_safe_pow", ctx=ast.Load()), args=[node.left, node.right], keywords=[]),
                node,
            )
        if isinstance(node.op, ast.Mult):
            return ast.copy_location(
                ast.Call(func=ast.Name(id="_safe_mult", ctx=ast.Load()), args=[node.left, node.right], keywords=[]),
                node,
            )
        return node

tree = _RuntimeGuardTransformer().visit(tree)
ast.fix_missing_locations(tree)
ns["_safe_pow"] = safe_pow
ns["_safe_mult"] = safe_mult
ns["pow"] = safe_pow
safe_builtins["pow"] = safe_pow

body = list(tree.body)
last_expr = None
if body and isinstance(body[-1], ast.Expr):
    last_expr = ast.Expression(body.pop().value)

if body:
    exec(compile(ast.Module(body=body, type_ignores=[]), "<sandbox>", "exec"), ns, ns)

if last_expr is not None:
    val = eval(compile(last_expr, "<sandbox>", "eval"), ns, ns)
elif "result" in ns:
    val = ns["result"]
else:
    # Return last assigned user variable if available
    user_vars = [k for k in ns.keys() if not k.startswith("_") and k not in _t._ALLOWED_NAMES and k not in ("math",)]
    val = ns[user_vars[-1]] if user_vars else None

print(json.dumps({"ok": True, "value": val}, ensure_ascii=False, default=str))
'''


def python_calc(code: str, timeout_s: float = 2.0) -> dict[str, Any]:
    """Execute validated calculation code in an isolated subprocess with hard timeout."""
    if not code or not code.strip():
        return {"ok": False, "error": "Empty code.", "value": None}
    try:
        cleaned = _strip_benign_math_imports(code)
        validate_python_ast(cleaned)
    except (SyntaxError, SecurityError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "value": None}

    tools_dir = str(Path(__file__).resolve().parent)
    scrubbed_env = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "PYTHONIOENCODING": "utf-8",
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SAFE_WORKER_CODE, tools_dir],
            input=cleaned,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            env=scrubbed_env,
            encoding="utf-8",
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"TimeoutExpired after {timeout_s}s", "value": None}

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"Exit code {proc.returncode}").strip()
        return {"ok": False, "error": err[-400:], "value": None}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return {"ok": False, "error": f"Malformed worker output: {exc}", "value": None}
