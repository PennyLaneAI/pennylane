# Copyright 2026 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Tests for the internal adder block operators and the arithmetic templates built from them.
"""

from collections import Counter
from itertools import product

import pytest

import pennylane2 as qp
from pennylane2.templates.subroutines.arithmetic.adder_blocks import (
    CtrlRightAdd,
    LeftAdd,
    RightAdd,
)
from pennylane2.templates.subroutines.arithmetic.out_square import (
    OutSquare,
    _out_square_with_adder_zeroed,
    _out_square_with_caddsub,
)
from pennylane2.templates.subroutines.arithmetic.signed_out_square import SignedOutSquare
from pennylane2.testing import assert_decomposable
from pennylane2.transforms.decompose import _tape_decompose


def _run_on_basis_state(make_op, bits):
    """Apply the operator created by ``make_op`` to the basis state ``bits`` on the wires
    ``range(len(bits))`` and return the resulting basis state."""

    @qp.set_shots(1)
    @qp.qnode(qp.device("default.qubit", wires=len(bits)))
    def circuit():
        qp.BasisState(bits, wires=range(len(bits)))
        make_op()
        return qp.sample(wires=range(len(bits)))

    return [int(b) for b in circuit()[0]]


def _maj(c, x, y):
    return int(c + x + y >= 2)


class TestAdderBlocks:
    """Test the action and decompositions of the adder block operators."""

    @pytest.mark.parametrize(("c", "x", "y"), list(product([0, 1], repeat=3)))
    def test_left_add_full(self, c, x, y):
        """Test that LeftAdd on four wires computes the output carry."""
        out = _run_on_basis_state(lambda: LeftAdd([0, 1, 2, 3]), [c, x, y, 0])
        assert out == [c, x ^ c, y ^ c, _maj(c, x, y)]

    @pytest.mark.parametrize(("c", "y"), list(product([0, 1], repeat=2)))
    def test_left_add_half(self, c, y):
        """Test that LeftAdd on three wires computes the output carry."""
        out = _run_on_basis_state(lambda: LeftAdd([0, 1, 2]), [c, y, 0])
        assert out == [c, y, c & y]

    @pytest.mark.parametrize(("c", "x", "y"), list(product([0, 1], repeat=3)))
    def test_right_add_full(self, c, x, y):
        """Test that RightAdd on four wires uncomputes the carry and writes the sum bit."""
        bits = [c, x ^ c, y ^ c, _maj(c, x, y)]
        out = _run_on_basis_state(lambda: RightAdd([0, 1, 2, 3]), bits)
        assert out == [c, x, x ^ y ^ c, 0]

    @pytest.mark.parametrize(("c", "y"), list(product([0, 1], repeat=2)))
    def test_right_add_half(self, c, y):
        """Test that RightAdd on three wires uncomputes the carry and writes the sum bit."""
        out = _run_on_basis_state(lambda: RightAdd([0, 1, 2]), [c, y, c & y])
        assert out == [c, y ^ c, 0]

    @pytest.mark.parametrize(("ctrl_0", "ctrl_1", "c", "x", "y"), list(product([0, 1], repeat=5)))
    def test_ctrl_right_add_full(self, ctrl_0, ctrl_1, c, x, y):
        """Test that CtrlRightAdd on four wires acts like RightAdd if all controls are
        set, and like the inverse of LeftAdd otherwise."""
        bits = [ctrl_0, ctrl_1, c, x ^ c, y ^ c, _maj(c, x, y), 0]
        out = _run_on_basis_state(lambda: CtrlRightAdd([0, 1], [2, 3, 4, 5], [6], "zeroed"), bits)
        new_y = x ^ y ^ c if ctrl_0 and ctrl_1 else y
        assert out == [ctrl_0, ctrl_1, c, x, new_y, 0, 0]

    @pytest.mark.parametrize(("ctrl_0", "ctrl_1", "c", "y"), list(product([0, 1], repeat=4)))
    def test_ctrl_right_add_half(self, ctrl_0, ctrl_1, c, y):
        """Test that CtrlRightAdd on three wires acts like RightAdd if all controls are
        set, and like the inverse of LeftAdd otherwise."""
        bits = [ctrl_0, ctrl_1, c, y, c & y]
        out = _run_on_basis_state(lambda: CtrlRightAdd([0, 1], [2, 3, 4]), bits)
        new_y = y ^ c if ctrl_0 and ctrl_1 else y
        assert out == [ctrl_0, ctrl_1, c, new_y, 0]

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize(
        "op",
        [
            LeftAdd([0, 1, 2, 3]),
            LeftAdd([0, 1, 2]),
            RightAdd([0, 1, 2, 3]),
            RightAdd([0, 1, 2]),
            CtrlRightAdd([4, 5], [0, 1, 2, 3], [6], "zeroed"),
            CtrlRightAdd([4], [0, 1, 2]),
        ],
    )
    def test_decomposition_rule(self, op):
        """Test the decomposition rules of the adder blocks."""
        assert_decomposable(op)

    def test_draw_ctrl_right_add(self):
        """Test that the control wires of CtrlRightAdd are drawn as control nodes."""
        tape = qp.tape.QuantumScript([CtrlRightAdd(["k"], ["c", "x", "y", "a"])])
        expected = (
            "k: ─╭●────────────┤\n"
            "c: ─├CtrlRightAdd─┤\n"
            "x: ─├CtrlRightAdd─┤\n"
            "y: ─├CtrlRightAdd─┤\n"
            "a: ─╰CtrlRightAdd─┤"
        )
        assert qp.drawer.tape_text(tape) == expected

    @pytest.mark.mpl
    def test_draw_mpl_ctrl_right_add(self):
        """Test that the control wires of CtrlRightAdd are drawn as control nodes with
        draw_mpl."""
        mpl = pytest.importorskip("matplotlib")

        tape = qp.tape.QuantumScript([CtrlRightAdd([0], [1, 2, 3])])
        _, ax = qp.drawer.tape_mpl(tape)

        assert isinstance(ax.patches[0], mpl.patches.Circle)
        assert ax.patches[0].center == (0, 0)
        assert isinstance(ax.patches[1], mpl.patches.FancyBboxPatch)
        # four wire labels, so [4] is the box gate label
        assert ax.texts[4].get_text() == "CtrlRightAdd"
        mpl.pyplot.close()


_ELEMENTARY_GATE_SET = {
    "CNOT",
    "TemporaryAND",
    "Adjoint(TemporaryAND)",
    "PauliX",
    "Toffoli",
    "MultiControlledX",
    "MultiX",
    "GlobalPhase",
}


def _r(start, stop):
    return list(range(start, stop))


_GATE_COUNT_CASES = [
    (
        lambda: qp.SemiAdder(_r(0, 3), _r(3, 7), _r(7, 10)),
        None,
        {"Adjoint(TemporaryAND)": 3, "CNOT": 14, "TemporaryAND": 3},
    ),
    (
        lambda: qp.SemiAdder(_r(0, 5), _r(5, 8), _r(8, 10)),
        None,
        {"Adjoint(TemporaryAND)": 2, "CNOT": 9, "TemporaryAND": 2},
    ),
    (lambda: qp.SemiAdder(_r(0, 2), [2], []), None, {"CNOT": 1}),
    (
        lambda: qp.ctrl(qp.SemiAdder(_r(0, 3), _r(3, 7), _r(7, 10)), control=[10]),
        None,
        {"Adjoint(TemporaryAND)": 3, "CNOT": 12, "MultiControlledX": 4, "TemporaryAND": 3},
    ),
    (
        lambda: qp.ctrl(
            qp.SemiAdder(_r(0, 2), _r(2, 7), _r(7, 11)), control=[11, 12], control_values=[1, 0]
        ),
        None,
        {
            "Adjoint(TemporaryAND)": 4,
            "CNOT": 6,
            "MultiControlledX": 5,
            "PauliX": 2,
            "TemporaryAND": 4,
        },
    ),
    (
        lambda: qp.ctrl(qp.SemiAdder(_r(0, 5), _r(5, 8), _r(8, 10)), control=[10]),
        None,
        {"Adjoint(TemporaryAND)": 2, "CNOT": 8, "MultiControlledX": 3, "TemporaryAND": 2},
    ),
    (
        lambda: OutSquare(_r(0, 3), _r(3, 9), _r(9, 21), True),
        {OutSquare: _out_square_with_adder_zeroed},
        {"Adjoint(TemporaryAND)": 3, "CNOT": 11, "MultiControlledX": 4, "TemporaryAND": 5},
    ),
    (
        lambda: OutSquare(_r(0, 3), _r(3, 9), _r(9, 21), True),
        {OutSquare: _out_square_with_caddsub},
        {
            "Adjoint(TemporaryAND)": 14,
            "CNOT": 50,
            "MultiX": 4,
            "PauliX": 4,
            "TemporaryAND": 14,
        },
    ),
    (
        lambda: SignedOutSquare(_r(0, 3), _r(3, 9), _r(9, 21), True),
        None,
        {
            "Adjoint(TemporaryAND)": 4,
            "CNOT": 12,
            "MultiControlledX": 5,
            "MultiX": 2,
            "PauliX": 8,
            "TemporaryAND": 5,
        },
    ),
]


@pytest.mark.parametrize(("make_op", "fixed_decomps", "expected"), _GATE_COUNT_CASES)
def test_elementary_gate_counts(make_op, fixed_decomps, expected):
    """Test the gate counts of arithmetic templates built from adder blocks, fully decomposed
    into elementary gates, against fixed reference values."""
    tape = qp.tape.make_qscript(make_op)()
    [decomposed], _ = _tape_decompose(
        tape, gate_set=_ELEMENTARY_GATE_SET, fixed_decomps=fixed_decomps
    )
    # C(MultiX) may lower its single-control X gates to two-wire MultiControlledX instead of CNOT
    names = (
        "CNOT" if op.name == "MultiControlledX" and len(op.wires) == 2 else op.name
        for op in decomposed.operations
    )
    assert dict(Counter(names)) == expected
