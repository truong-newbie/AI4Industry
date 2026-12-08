"""Unit tests for textbook network functions and isolated python_calc sandbox."""

from __future__ import annotations

import math
import pytest

from agent.tools import (
    asi_cycle_ms,
    beb_collision_prob,
    bit_destuff,
    bit_stuff,
    crc_remainder,
    crc_verify,
    csma_ca_max_len,
    csma_cd_max_len,
    efficiency_e,
    ethernet_efficiency,
    fiber_na,
    hamming_distance,
    mtbf_seconds,
    nyquist_rate,
    parity,
    parity_2d,
    python_calc,
    shannon_capacity,
    t_bit,
    t_prop,
)


def test_crc_textbook_p73_74():
    # c0169: I = 110101, G = 1011 -> R = 111 (division table shows 0111)
    assert crc_remainder("110101", "1011", pad=False) == "111"
    assert crc_remainder("110101", "1011", pad=True) == "0111"[:-1] or crc_remainder("110101", "1011", pad=True) == "111"
    # Note: deg(1011) = 3 -> padded remainder width is 3 bits ("111")
    assert crc_remainder("110101", "1011", pad=True) == "111"
    assert crc_verify("110101111", "1011") is True
    assert crc_verify("110101110", "1011") is False


def test_bit_stuff_and_destuff_textbook_p75():
    # Exact c0172 textbook example: I = 0111111 -> D = 01111101
    assert bit_stuff("0111111", n=5) == "01111101"
    assert bit_destuff("01111101", n=5) == "0111111"
    # Multi-sequence case
    assert bit_stuff("0111111110", n=5) == "01111101110"
    assert bit_destuff("01111101110", n=5) == "0111111110"
    # Error detection when 6 consecutive 1s appear
    with pytest.raises(ValueError):
        bit_destuff("11111101", n=5)


def test_parity_and_2d_parity_textbook_p70_72():
    # c0155: 1001101 -> even parity bit = 0
    assert parity("1001101", mode="even") == "0"
    assert parity("1001101", mode="odd") == "1"
    # c0162: 7x7 block from textbook p.72
    rows = [
        "0100101",
        "1001000",
        "1111011",
        "0101010",
        "1110111",
        "0001111",
        "1100110",
    ]
    res = parity_2d(rows, mode="even")
    assert res["row_parities"] == ["1", "0", "0", "1", "0", "0", "0"]
    assert res["col_parities"] == ["0", "1", "0", "0", "0", "1", "0"]
    assert res["corner_parity"] == "0"
    assert res["hamming_distance"] == 4
    assert hamming_distance("10101", "11100") == 2


def test_worked_formulas_chapters_2_and_4():
    assert math.isclose(t_bit(1_000_000), 1e-6, rel_tol=1e-9)
    assert math.isclose(t_prop(1000, k=2/3), 5e-6, rel_tol=1e-6)
    assert math.isclose(csma_ca_max_len(1_000_000, k=2/3), 100.0, rel_tol=1e-6)
    # CSMA/CD: 10 Mbit/s, 2500 m -> n_min = 250 bit
    assert math.isclose(csma_cd_max_len(10_000_000, 250, k=2/3), 2500.0, rel_tol=1e-6)
    # MTBF: n=100, v=1200, R=1e-6 -> ~83,333s (~0.96 day)
    assert math.isclose(mtbf_seconds(100, 1200, 1e-6) / 86400, 0.9645, rel_tol=1e-3)
    # Efficiency E: (8, 11, 1e-3) -> 0.72
    assert math.isclose(efficiency_e(8, 11, 1e-3), 0.72, rel_tol=0.01)
    # Nyquist: 3 kHz, 4 levels -> 12 kbit/s
    assert math.isclose(nyquist_rate(3000, 4), 12000.0, rel_tol=1e-9)
    assert math.isclose(shannon_capacity(3000, 15), 12000.0, rel_tol=1e-9)
    # AS-i: 33 telegrams -> 4.95 ms
    assert math.isclose(asi_cycle_ms(33), 4.95, rel_tol=1e-9)
    # BEB: 0.5 -> 0.25 -> 0.0625 ...
    assert math.isclose(beb_collision_prob(1), 0.5)
    assert math.isclose(beb_collision_prob(2), 0.25)
    assert math.isclose(ethernet_efficiency(1000, 10_000_000, 512), 1 / (1 + (2 * math.e * 10_000_000 * 1000) / (2e8 * 512)), rel_tol=1e-9)
    assert math.isclose(fiber_na(1.5, 1.48), math.sqrt(1.5**2 - 1.48**2), rel_tol=1e-9)


def test_python_calc_valid_multiline_and_math_import():
    res1 = python_calc("import math\nx = nyquist_rate(3000, 4)\nx / 1000")
    assert res1["ok"] is True
    assert math.isclose(res1["value"], 12.0)

    res2 = python_calc("r = crc_remainder('110101', '1011')\nresult = r")
    assert res2["ok"] is True
    assert res2["value"] == "111"

    res3 = python_calc("math.log2(1 + 31)")
    assert res3["ok"] is True
    assert math.isclose(res3["value"], 5.0)

    res4 = python_calc("from math import sqrt, log2\nsqrt(16) + log2(8)")
    assert res4["ok"] is True
    assert math.isclose(res4["value"], 7.0)


@pytest.mark.parametrize(
    "malicious_code",
    [
        "crc_remainder.__globals__['__builtins__']['__import__']('os').system('echo pwn')",
        "().__class__.__base__.__subclasses__()",
        "open('config.yaml').read()",
        "__import__('os').listdir('.')",
        "import os\nos.getcwd()",
        "10 ** 100000",
        "n = 1000000\n2 ** n",
        "1 << 1000000000",
        "'a' * 10000000",
        "10000000 * 'a'",
        "[0] * 100000000",
    ],
)
def test_python_calc_blocks_sandbox_escapes_and_dos(malicious_code: str):
    res = python_calc(malicious_code, timeout_s=1.5)
    assert res["ok"] is False
    assert res["value"] is None


def test_python_calc_timeout_kills_infinite_loop():
    res = python_calc("x = 0\nfor i in range(1000000000):\n    x += i\nx", timeout_s=0.6)
    assert res["ok"] is False
    assert "Timeout" in res["error"]
