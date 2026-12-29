# Copyright 2018-2024 Xanadu Quantum Technologies Inc.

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
Tests for the OutMultiplier template.
"""

import numpy as np
import pytest
from helpers.decomposition_helpers import first_applicable_decomposition

import pennylane2 as qp
from pennylane2.core.operator import abstractify
from pennylane2.decomposition_rules.templates.subroutines.arithmetic.out_multiplier import (
    _add_plus_one,
    _caddsub_multiplication,
    _out_multiplier_with_cache_resources,
    out_multiplier_with_caddsub,
    out_multiplier_with_qft,
)
from pennylane2.ops import adjoint
from pennylane2.templates.subroutines.arithmetic.out_multiplier import OutMultiplier
from pennylane2.templates.subroutines.arithmetic.semi_adder import SemiAdder
from pennylane2.testing import assert_valid_decomp_rule
from pennylane2.typing import Wire


class TestBuildingBlocks:
    @pytest.mark.parametrize(
        "num_x_wires, num_y_wires, num_work_wires",
        [(1, 1, 0), (1, 1, 1), (2, 1, 3), (4, 1, 0), (2, 2, 1), (2, 4, 8)],
    )
    def test_add_plus_one_arithmetic(self, num_x_wires, num_y_wires, num_work_wires):
        """Test that the subroutine _add_plus_one computes the correct arithmetic."""
        x_wires = list(range(num_x_wires))
        y_wires = list(range(num_x_wires, num_x_wires + num_y_wires))
        work_wires = list(
            range(num_x_wires + num_y_wires, num_x_wires + num_y_wires + num_work_wires)
        )

        @qp.set_shots(10)
        @qp.qnode(qp.device("default.qubit"))
        def node(x, y):
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            y_bin = qp.math.int_to_binary(y, len(y_wires))
            qp.BasisEmbedding(x_bin, x_wires)
            qp.BasisEmbedding(y_bin, y_wires)
            _add_plus_one(x_wires, y_wires, work_wires)
            if work_wires:
                return (
                    qp.counts(wires=x_wires),
                    qp.counts(wires=y_wires),
                    qp.counts(wires=work_wires),
                )
            return qp.counts(wires=x_wires), qp.counts(wires=y_wires)

        num_x = 2**num_x_wires
        num_y = 2**num_y_wires
        for x in range(num_x):
            for y in range(num_y):
                output = node(x, y)
                assert all(len(out) == 1 for out in output)
                output = tuple(int(list(out.keys())[0], 2) for out in output)
                if work_wires:
                    assert output == (x, (x + y + 1) % num_y, 0)
                else:
                    assert output == (x, (x + y + 1) % num_y)

    @pytest.mark.parametrize("decompose_right_elbow", [False, True])
    def test_add_plus_one_phase(self, decompose_right_elbow, seed):
        """Test that the subroutine _add_plus_one does not incur any phases."""
        x_wires = list(range(3))
        y_wires = list(range(3, 7))
        work_wires = list(range(7, 10))

        gate_set = {
            "StatePrep",
            "X",
            "CNOT",
            "TemporaryAND",
            "T",
            "S",
            "Adjoint(T)",
            "Adjoint(S)",
            "MidMeasure",
            "H",
            "Cond",
            "CZ",
            "Adjoint(StatePrep)",
        }
        if not decompose_right_elbow:
            gate_set.add("Adjoint(TemporaryAND)")

        @qp.transforms._tape_decompose(gate_set=gate_set)  # pylint: disable=protected-access
        @qp.qnode(qp.device("default.qubit"))
        def node(x_state, y_state, transformed_state):
            qp.StatePrep(x_state, x_wires)
            qp.StatePrep(y_state, y_wires)
            _add_plus_one(x_wires, y_wires, work_wires)
            qp.adjoint(qp.StatePrep)(transformed_state, x_wires + y_wires)
            return qp.probs(wires=x_wires + y_wires)

        rng = np.random.default_rng(seed)
        x_state = rng.random(8) + 1j * rng.random(8)
        x_state /= np.linalg.norm(x_state)
        y_state = rng.random(16) + 1j * rng.random(16)
        y_state /= np.linalg.norm(y_state)
        transformed_state = np.zeros(128, dtype=complex)
        for x in range(8):
            transformed_state[x * 16 : (x + 1) * 16] = np.roll(x_state[x] * y_state, x + 1)
        probs = node(x_state, y_state, transformed_state)
        assert np.isclose(probs[0], 1.0)
        assert np.allclose(probs[1:], 0.0)

    @pytest.mark.parametrize("output_wires_zeroed", [False, True])
    @pytest.mark.parametrize(
        "num_x_wires, num_y_wires, num_output_wires",
        [(1, 2, 3), (2, 2, 4), (3, 2, 4), (4, 2, 3), (2, 3, 6)],
    )
    def test_caddsub_multiplication_signed_x(
        self, num_x_wires, num_y_wires, num_output_wires, output_wires_zeroed
    ):
        """Test that ``_caddsub_multiplication`` with ``x_signed=True`` computes
        ``(z + x * y) mod 2^k`` for a two's-complement signed ``x`` and an unsigned ``y``."""
        x_wires = list(range(num_x_wires))
        y_wires = list(range(num_x_wires, num_x_wires + num_y_wires))
        output_wires = list(
            range(len(x_wires + y_wires), len(x_wires + y_wires) + num_output_wires)
        )
        num_wires = len(x_wires + y_wires + output_wires)
        work_wires = list(range(num_wires, num_wires + num_output_wires + 1))

        @qp.set_shots(1)
        @qp.qnode(qp.device("default.qubit"))
        def node(x, y, z):
            qp.BasisEmbedding(qp.math.int_to_binary(x % 2**num_x_wires, num_x_wires), x_wires)
            qp.BasisEmbedding(qp.math.int_to_binary(y, num_y_wires), y_wires)
            qp.BasisEmbedding(qp.math.int_to_binary(z, num_output_wires), output_wires)
            _caddsub_multiplication(
                x_wires, y_wires, output_wires, work_wires, output_wires_zeroed, x_signed=True
            )
            return qp.sample(wires=x_wires + y_wires + output_wires + work_wires)

        def to_int(bits):
            return int("".join(str(int(s)) for s in bits), 2)

        mod = 2**num_output_wires
        z_values = [0] if output_wires_zeroed else [0, mod - 3]
        num_inputs = num_x_wires + num_y_wires
        for x in range(-(2 ** (num_x_wires - 1)), 2 ** (num_x_wires - 1)):
            for y in range(2**num_y_wires):
                for z in z_values:
                    sample = node(x, y, z)[0]
                    assert to_int(sample[:num_x_wires]) == x % 2**num_x_wires
                    assert to_int(sample[num_x_wires:num_inputs]) == y
                    out = to_int(sample[num_inputs : num_inputs + num_output_wires])
                    assert out == (z + x * y) % mod
                    assert not any(sample[num_inputs + num_output_wires :])


@pytest.mark.parametrize(
    (
        "x_wires",
        "y_wires",
        "output_wires",
        "mod",
        "work_wires",
        "expected_mod",
        "expected_num_work_wires",
    ),
    [
        ([0, 1], [2, 3], [4, 5, 6], None, [], 8, 0),
        ([0, 1], [2, 3], [4, 5], 3, [6, 7, 8], 3, 2),
        ([0, 1, 2], [3, 4, 5], [6, 7, 8], 8, [9], 8, 1),
    ],
)
def test_abstract_init(  # pylint: disable=too-many-arguments
    x_wires, y_wires, output_wires, mod, work_wires, expected_mod, expected_num_work_wires
):
    """Tests that creating an abstract operator works."""
    abstract_op = OutMultiplier(
        Wire[len(x_wires)],
        Wire[len(y_wires)],
        Wire[len(output_wires)],
        mod=mod,
        work_wires=Wire[len(work_wires)],
    )
    assert abstract_op.arguments["mod"] == expected_mod
    assert len(abstract_op.work_wires) == expected_num_work_wires

    concrete_op = OutMultiplier(x_wires, y_wires, output_wires, mod, work_wires)
    assert abstractify(concrete_op) == abstract_op


@pytest.mark.parametrize(
    ("mod", "work_wires", "msg_match"),
    [
        (3, [6], "at least two work wires"),
        (99, [6, 7], "enough wires to represent mod"),
    ],
)
def test_abstract_init_validation(mod, work_wires, msg_match):
    """Tests that validation of wires work with abstract wire arguments."""
    with pytest.raises(ValueError, match=msg_match):
        OutMultiplier(
            Wire[2],
            Wire[2],
            Wire[2],
            mod=mod,
            work_wires=Wire[len(work_wires)],
        )


@pytest.mark.usefixtures("enable_and_disable_capture")
def test_standard_validity_out_multiplier_capture():
    """Check the operation using the assert_valid function."""
    mod = 12
    x_wires = [0, 1]
    y_wires = [2, 3, 4]
    output_wires = [6, 7, 8, 9]
    work_wires = [5, 10]
    op = OutMultiplier(x_wires, y_wires, output_wires, mod, work_wires)
    qp.testing.assert_valid(op)


def test_wires_property():
    """Test that wires includes all registers, including work wires."""
    op = OutMultiplier([0, 1], [2, 3], [4, 5, 6], mod=8, work_wires=[7, 8])
    assert op.wires == qp.wires.Wires([0, 1, 2, 3, 4, 5, 6, 7, 8])

    truncated_op = OutMultiplier([0, 1], [2, 3], [4, 5, 6], mod=5, work_wires=[7, 8, 9])
    assert truncated_op.wires == qp.wires.Wires([0, 1, 2, 3, 4, 5, 6, 7, 8])


def test_map_wires_preserves_output_wires_zeroed():
    """Test that wire mapping preserves the output register state metadata."""
    op = OutMultiplier([0], [1], [2, 3], output_wires_zeroed=True)
    mapped_op = op.map_wires({0: 4, 1: 5, 2: 6, 3: 7})

    assert mapped_op.arguments["output_wires_zeroed"] is True


@pytest.mark.parametrize(
    ("mod", "work_wires", "expected_mod", "expected_num_work_wires"),
    [
        (None, [7, 8, 9, 10, 11, 12], 8, 3),
        (5, [7, 8, 9, 10, 11, 12, 13], 5, 2),
    ],
)
def test_out_multiplier_with_cache_resources(
    mod, work_wires, expected_mod, expected_num_work_wires
):
    """Test cache decomposition resource function declares expected abstract operators."""
    x_wires = [0, 1]
    y_wires = [2, 3]
    output_wires = [4, 5, 6]

    resources = _out_multiplier_with_cache_resources(
        x_wires, y_wires, output_wires, mod, work_wires, output_wires_zeroed=False
    )

    mult_ops = [key for key in resources if isinstance(key, OutMultiplier)]
    assert len(mult_ops) == 1
    mult_op = mult_ops[0]
    assert mult_op.arguments["mod"] == expected_mod
    assert len(mult_op.work_wires) == expected_num_work_wires
    assert mult_op.arguments["output_wires_zeroed"] is True

    semi_adder_rep = SemiAdder(
        Wire[len(output_wires)],
        Wire[len(output_wires)],
        Wire[expected_num_work_wires],
    )
    assert resources[semi_adder_rep] == 1
    assert resources[adjoint(mult_op)] == 1


def _test_mult_correctness(all_wires, mod, rule, seed, output_wires_zeroed=False):
    """Test the correctness of a decomposition rule for an ``OutMultiplier`` op."""
    x_wires, y_wires, output_wires, work_wires = all_wires
    total_wires = x_wires + y_wires + output_wires
    if work_wires:
        total_wires += work_wires

    dev = qp.device("default.qubit")

    @qp.qnode(dev)
    def circuit(x_state, y_state, z_state, output_state):
        qp.StatePrep(x_state, x_wires)
        qp.StatePrep(y_state, y_wires)
        qp.StatePrep(z_state, output_wires, pad_with=0.0)
        rule(x_wires, y_wires, output_wires, mod, work_wires, output_wires_zeroed)
        qp.adjoint(qp.StatePrep)(output_state, x_wires + y_wires + output_wires)
        return qp.probs(wires=total_wires)

    if mod is None:
        mod = 2 ** len(output_wires)

    rng = np.random.default_rng(seed)

    num_x = 2 ** len(x_wires)
    x_state = rng.random(num_x) + 1j * rng.random(num_x)
    x_state /= np.linalg.norm(x_state)

    num_y = 2 ** len(y_wires)
    y_state = rng.random(num_y) + 1j * rng.random(num_y)
    y_state /= np.linalg.norm(y_state)

    if output_wires_zeroed:
        z_state = np.zeros(mod, dtype=complex)
        z_state[0] = 1.0
    else:
        z_state = rng.random(mod) + 1j * rng.random(mod)
        z_state /= np.linalg.norm(z_state)

    num_z = 2 ** len(output_wires)
    output_state = np.zeros((num_x, num_y, mod), dtype=complex)
    for x in range(num_x):
        for y in range(num_y):
            output_state[x, y] = x_state[x] * y_state[y] * np.roll(z_state, x * y)
    output_state = np.concatenate([output_state, np.zeros((num_x, num_y, num_z - mod))], axis=2)
    output_state = output_state.reshape(-1)

    probs = circuit(x_state, y_state, z_state, output_state)
    assert np.isclose(probs[0], 1.0)
    assert np.allclose(probs[1:], 0.0)


_DECOMP_NEW_OUTPUT_WIRES_ZEROED_CASES = [
    ([0, 1, 2], [3, 5], [6, 8], 3, [9, 10, 11], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8], 4, [], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8], 4, [9], [0, 1, 4]),
    ([0, 1, 2], [3, 6], [5, 8], 4, [9, 10, 11], [0, 1, 2, 4]),
    ([0], [3, 6], [5, 8], 4, [], [0]),
    ([0], [3, 6], [5, 8], 4, [9], [0, 1]),
    ([0], [3, 6], [5, 8], 4, [9, 10, 11], [0, 1, 2]),
    ([0, 1, 2], [3], [5, 7, 8], None, [9], [0, 4]),
    ([0, 1, 2], [3], [5, 7, 8], None, [9, 10], [0, 1, 4]),
    ([0, 1, 2], [3], [5, 7, 8], None, [9, 10, 11, 12], [0, 1, 2, 4]),
    ([0, 1, 2], [3], [5, 7, 8, 9, 10], None, [11], [0, 4]),
    ([0, 1, 2], [3], [5, 7, 8, 9, 10], None, [11, 12], [0, 1, 4]),
    ([0, 1, 2], [3], [5, 7, 8, 9, 10], None, [11, 12, 13, 14, 15, 16], [0, 1, 2, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], None, [9], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], None, [9, 10, 13], [0, 1, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], None, [9, 10, 13, 14, 15, 16], [0, 1, 2, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], 16, [9, 10], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], 16, [9, 10, 13, 14, 15, 16, 17, 18], [0, 4]),
    ([0, 1], [3, 6], [5, 8, 2, 4], 16, [9], [0]),
    ([0, 1], [3, 6], [5, 8, 2, 4], 16, [9, 10, 11], [0, 1]),
    ([0, 1], [3, 6], [5, 8, 2, 4], 16, [9, 10, 11, 12, 13], [0, 1, 2]),
]

_DECOMP_NEW_NON_ZERO_OUTPUT_WIRES_CASES = [
    ([0, 1, 2], [3, 5], [6, 8], 3, [9, 10], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8], 4, [9], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8], 4, [9, 10], [0, 1, 4]),
    ([0, 1, 2], [3, 6], [5, 8], 4, [9, 10, 11], [0, 1, 2, 3, 4]),
    ([0], [3, 6], [5, 8], 4, [9], [0]),
    ([0], [3, 6], [5, 8], 4, [9, 10], [0, 1]),
    ([0], [3, 6], [5, 8], 4, [9, 10, 11], [0, 1, 2, 3]),
    ([0], [3, 6, 4], [5, 8], 4, [9], [0]),
    ([0], [3, 6, 4], [5, 8], 4, [9, 10], [0, 1]),
    ([0], [3, 6, 4], [5, 8], 4, [9, 10, 11], [0, 1, 2, 3]),
    ([0, 1, 2], [3], [5, 7, 8], None, [9], [0, 4]),
    ([0, 1, 2], [3], [5, 7, 8], None, [9, 10], [0, 4]),
    ([0, 1, 2], [3], [5, 7, 8], None, [9, 10, 11, 12], [0, 1, 2, 4]),
    ([0, 1, 2], [3], [5, 7, 8], None, [9, 10, 11, 12, 13], [0, 1, 2, 3, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], None, [9], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], None, [9, 10, 13], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], None, [9, 10, 13, 14, 15, 16], [0, 1, 2, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], 16, [9, 10], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], 16, [9, 10, 13, 14, 15, 16, 17, 18], [0, 4]),
    ([0, 1], [2, 3], [4, 5, 6, 7], 16, [8, 9], [0]),
    ([0, 1], [3, 6], [5, 8, 2, 4], 16, [9], [0]),
    ([0, 1], [3, 6], [5, 8, 2, 4], 16, [9, 10, 11], [0]),
    ([0, 1], [3, 6], [5, 8, 2, 4], 16, [9, 10, 11, 12], [0, 1]),
    ([0, 1], [3, 6], [5, 8, 2, 4], 16, [9, 10, 11, 12, 13], [0, 1, 2]),
    ([0], [3, 6], [5, 8, 2, 4, 7, 9], None, [11, 12, 13, 14, 15, 16, 17], [0, 1, 2]),
]


class TestOutMultiplier:
    """Test the qp.OutMultiplier template."""

    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "output_wires", "mod", "work_wires"),
        [
            ([0, 1, 2], [3, 4, 5], [6, 7, 8], 7, [9, 10]),
            ([0, 1], [3, 4, 5], [6, 7, 8, 2], 14, [9, 10]),
            ([0, 1, 2], [3, 4], [5, 6, 7, 8], 8, [9, 10]),
            ([0, 1, 2, 3], [4, 5], [6, 7, 8, 9, 10], 22, [11, 12]),
            ([0, 1, 2], [3, 4, 5], [6, 7, 8], None, [9, 10]),
            ([0, 1], [3, 4, 5], [6, 7, 8], None, None),
        ],
    )
    # pylint: disable-next=too-many-arguments
    def test_operation_result(self, x_wires, y_wires, output_wires, mod, work_wires, seed):
        """Test the correctness of the OutMultiplier template output."""
        all_wires = (x_wires, y_wires, output_wires, work_wires)
        _test_mult_correctness(all_wires, mod, out_multiplier_with_qft, seed)

    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "output_wires", "mod", "work_wires", "msg_match"),
        [
            (
                [0, 1, 2],
                [3, 4, 5],
                [6, 7, 8],
                7,
                [1, 10],
                "x_wires and work_wires must not overlap",
            ),
            (
                [0, 1, 2],
                [3, 4, 5],
                [6, 7, 8],
                7,
                [3, 10],
                "y_wires and work_wires must not overlap",
            ),
            (
                [0, 1, 2],
                [2, 4, 5],
                [6, 7, 8],
                7,
                [9, 10],
                "x_wires and y_wires must not overlap",
            ),
            (
                [0, 1, 2],
                [3, 7, 5],
                [6, 7, 8],
                7,
                [9, 10],
                "y_wires and output_wires must not overlap",
            ),
            (
                [0, 1, 7],
                [3, 4, 5],
                [6, 7, 8],
                7,
                [9, 10],
                "x_wires and output_wires must not overlap",
            ),
            (
                [0, 1, 2],
                [3, 4, 5],
                [6, 7, 8],
                9,
                [9, 10],
                "OutMultiplier must have enough wires to represent mod.",
            ),
            (
                [0, 1, 2],
                [3, 4, 5],
                [6, 7, 8],
                9,
                None,
                "If mod is not",
            ),
        ],
    )
    # pylint: disable-next=too-many-arguments
    def test_wires_error(self, x_wires, y_wires, output_wires, mod, work_wires, msg_match):
        """Test an error is raised when some work_wires don't meet the requirements"""
        with pytest.raises(ValueError, match=msg_match):
            OutMultiplier(x_wires, y_wires, output_wires, mod, work_wires)

    @pytest.mark.parametrize("work_wires", [None, [9]])
    def test_validation_of_num_work_wires(self, work_wires):
        """Test that when mod is not 2**len(output_wires), validation confirms at least two
        work wires are present, while any work wires are accepted for mod=2**len(output_wires)"""

        # if mod=2**len(output_wires), anything goes
        OutMultiplier(
            x_wires=[0, 1, 2],
            y_wires=[3, 4, 5],
            output_wires=[6, 7, 8],
            mod=8,
            work_wires=work_wires,
        )

        with pytest.raises(ValueError, match="two work wires should be provided"):
            OutMultiplier(
                x_wires=[0, 1, 2],
                y_wires=[3, 4, 5],
                output_wires=[6, 7, 8],
                mod=7,
                work_wires=work_wires,
            )

    @pytest.mark.usefixtures("disable_capture")
    def test_decomposition(self):
        """Test that the QFT decomposition rule produces the expected structure."""
        x_wires, y_wires, output_wires, mod, work_wires = (
            [0, 1, 2],
            [3, 5],
            [6, 8],
            3,
            [9, 10],
        )
        multiplier_decomposition = first_applicable_decomposition(
            first_applicable_decomposition(
                OutMultiplier(x_wires, y_wires, output_wires, mod, work_wires), "with_qft"
            )[0]
        )

        op_list = []
        if mod != 2 ** len(output_wires):
            qft_output_wires = work_wires[:1] + output_wires
            work_wire = work_wires[1:]
        else:
            qft_output_wires = output_wires
            work_wire = None
        op_list.append(qp.QFT(wires=qft_output_wires))
        op_list.append(
            qp.ControlledSequence(
                qp.ControlledSequence(
                    qp.PhaseAdder(1, qft_output_wires, mod, work_wire), control=x_wires
                ),
                control=y_wires,
            )
        )
        op_list.append(qp.adjoint(qp.QFT)(wires=qft_output_wires))

        for op1, op2 in zip(multiplier_decomposition, op_list):
            qp.assert_equal(op1, op2)

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("num_output_wires", [1, 2])
    def test_qft_rule_zeroed_output_with_concrete_wires(self, num_output_wires):
        """Test that capture with concrete wires preserves multiplication on the
        zero-output subspace."""
        output_wires = [8, 3][:num_output_wires]
        modulus = 2**num_output_wires
        with qp.queuing.AnnotatedQueue() as queue:
            out_multiplier_with_qft([5], [1], output_wires, modulus, [], True)

        with qp.capture.pause():
            tape = qp.tape.QuantumScript.from_queue(queue)
            compute = tape.operations[0].operands[-1]
            assert not isinstance(compute, qp.ops.Prod2)
            qp.testing.assert_valid(compute)
            matrix = qp.matrix(tape, wire_order=[5, 1, *output_wires])
        for x in range(2):
            for y in range(2):
                column = (2 * x + y) * modulus
                expected = np.zeros(4 * modulus)
                expected[column + x * y] = 1
                assert np.allclose(matrix[:, column], expected)

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("mod", [4, 3])
    @pytest.mark.parametrize("output_wires_zeroed", [False, True])
    def test_decomposition_qft_rule(self, mod, output_wires_zeroed):
        """Test the QFT decomposition and its declared resources."""
        op = OutMultiplier(
            x_wires=[0, 1],
            y_wires=[2, 3],
            output_wires=[4, 5],
            mod=mod,
            work_wires=[6, 7],
            output_wires_zeroed=output_wires_zeroed,
        )

        assert out_multiplier_with_qft.is_applicable(**op.arguments)
        assert_valid_decomp_rule(op, out_multiplier_with_qft)

    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "output_wires", "mod", "work_wires", "applicable_rules"),
        _DECOMP_NEW_OUTPUT_WIRES_ZEROED_CASES,
    )
    @pytest.mark.usefixtures("enable_and_disable_capture")
    def test_decomposition_new_output_wires_zeroed(  # pylint: disable=too-many-arguments
        self, x_wires, y_wires, output_wires, mod, work_wires, applicable_rules, seed
    ):
        """Tests the decomposition rules implemented with the new system
        with output_wires_zeroed=True."""

        op = qp.OutMultiplier(
            x_wires,
            y_wires,
            output_wires,
            mod,
            work_wires,
            output_wires_zeroed=True,
        )
        for j, rule in enumerate(qp.list_decomps(qp.OutMultiplier)):
            applicable = rule.is_applicable(**op.arguments)
            # TODO: ControlledSequence doesn't take traced wires [sc-128372]
            if rule.name != "with_qft":
                assert applicable is (j in applicable_rules)
            assert_valid_decomp_rule(op, rule)

        if qp.capture.enabled():
            pytest.skip("The following test relies on executing a qnode with capture.")

        for rule in qp.list_decomps(qp.OutMultiplier):
            applicable = rule.is_applicable(**op.arguments)
            if applicable:
                all_wires = (x_wires, y_wires, output_wires, work_wires)
                _test_mult_correctness(all_wires, mod, rule, seed, output_wires_zeroed=True)

    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "output_wires", "mod", "work_wires", "applicable_rules"),
        _DECOMP_NEW_NON_ZERO_OUTPUT_WIRES_CASES,
    )
    @pytest.mark.usefixtures("enable_and_disable_capture")
    def test_decomposition_new_non_zero_output_wires(  # pylint: disable=too-many-arguments
        self, x_wires, y_wires, output_wires, mod, work_wires, applicable_rules, seed
    ):
        """Tests the decomposition rule implemented with the new system
        with output_wires_zeroed=False (default)."""

        op = qp.OutMultiplier(x_wires, y_wires, output_wires, mod, work_wires)
        for j, rule in enumerate(qp.list_decomps(qp.OutMultiplier)):
            applicable = rule.is_applicable(**op.arguments)
            # TODO: ControlledSequence doesn't take traced wires [sc-128372]
            if rule.name != "with_qft":
                assert applicable is (j in applicable_rules)
            assert_valid_decomp_rule(op, rule)

        if qp.capture.enabled():
            pytest.skip("The following test relies on executing a qnode with capture.")

        for rule in qp.list_decomps(qp.OutMultiplier):
            applicable = rule.is_applicable(**op.arguments)
            if applicable:
                all_wires = (x_wires, y_wires, output_wires, work_wires)
                _test_mult_correctness(all_wires, mod, rule, seed)

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "output_wires", "mod", "work_wires", "output_wires_zeroed"),
        [
            ([0, 1, 2], [3, 6], [5, 8], 4, [9, 10, 11], False),
            ([0, 1, 2], [3, 6], [5, 8], 4, [9, 10, 11], True),
            ([0, 1, 2], [3], [5, 7, 8], None, [9, 10, 11, 12], False),
            ([0], [3, 6], [5, 8], 4, [9, 10, 11], True),
        ],
    )
    def test_decomposition_caddsub_rule(  # pylint: disable=too-many-arguments
        self, x_wires, y_wires, output_wires, mod, work_wires, output_wires_zeroed
    ):
        """Regression test (#10065): ``out_multiplier_with_caddsub`` relies internally on
        ``_adder_flipped_first_work_wire``, whose collect-reorder-replay strategy used to be
        capture-unsafe. Verify the rule still decomposes correctly with program capture
        enabled."""
        op = OutMultiplier(
            x_wires, y_wires, output_wires, mod, work_wires, output_wires_zeroed=output_wires_zeroed
        )
        assert out_multiplier_with_caddsub.is_applicable(**op.arguments)
        assert_valid_decomp_rule(op, out_multiplier_with_caddsub)

    def test_work_wires_added_correctly(self):
        """Test that no work wires are added if work_wire = None"""
        wires = qp.OutMultiplier(x_wires=[1, 2], y_wires=[3, 4], output_wires=[5, 6]).wires
        assert wires == qp.wires.Wires([1, 2, 3, 4, 5, 6])

    @pytest.mark.catalyst
    @pytest.mark.parametrize("mod", [16, 12])
    def test_qjit_compatible(self, mod):
        """Test that the template is compatible with the QJIT compiler."""
        x, y = 2, 3
        x_list = [1, 0]
        y_list = [1, 1]
        x_wires = [0, 1]
        y_wires = [2, 3]
        output_wires = [6, 7, 8, 9]
        work_wires = [5, 10]
        dev = qp.device("lightning.qubit")

        @qp.qjit(capture=False)
        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            qp.BasisEmbedding(x_list, wires=x_wires)
            qp.BasisEmbedding(y_list, wires=y_wires)
            OutMultiplier(x_wires, y_wires, output_wires, mod, work_wires)
            return qp.sample(wires=output_wires)

        out = circuit()[0, :]

        assert np.allclose(2 ** np.arange(3, -1, -1) @ out, (x * y) % mod)
