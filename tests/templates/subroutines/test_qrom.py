# Copyright 2018-2025 Xanadu Quantum Technologies Inc.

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
Tests for the QROM template.
"""

import math
from collections import Counter

import hint_helpers
import jax
import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.capture.primitives import for_loop_prim
from pennylane2.core.operator import abstractify
from pennylane2.decomposition_rules.templates.subroutines.qrom import (
    _measure_masked_x,
    _measurement_qrom_inner,
    _qrom_measurement_condition,
    _qrom_measurement_resources,
    qrom_measurement,
    qrom_unary_iteration,
)
from pennylane2.ops.mid_measure.pauli_measure import PauliMeasure
from pennylane2.templates.subroutines.arithmetic import TemporaryAND
from pennylane2.testing import assert_decomposable, extract_all_primitives
from pennylane2.typing import Bool, Wire


@pytest.mark.catalyst
def test_qrom_ppm_width_hint_counts():
    """Unknown three-bit QROM masks use binomial estimates totaling eight PPMs."""
    pytest.importorskip("catalyst")

    @qp.qjit
    @qp.qnode(qp.device("null.qubit", wires=4))
    def circuit(mask):
        @qp.for_loop(8)
        def loop(_):
            _measure_masked_x(0, [1, 2, 3], mask)

        loop()
        return qp.state()

    resources = qp.analyze(circuit, level=0)(np.zeros(3, dtype=int)).resources
    assert [resources.quantum_operations[f"PPM-w{w}"] for w in range(1, 5)] == [1, 3, 3, 1]


@pytest.mark.usefixtures("enable_and_disable_capture")
def test_assert_valid_qrom():
    """Run standard validity tests."""
    bitstrings = (
        (0, 0, 0),
        (0, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
        (0, 0, 0),
        (1, 0, 1),
        (1, 1, 0),
        (1, 1, 1),
    )

    op = qp.QROM(bitstrings, control_wires=[0, 1, 2], target_wires=[3, 4, 5], work_wires=[6, 7, 8])
    qp.testing.assert_valid(op, skip_differentiation=True)


@pytest.mark.usefixtures("enable_and_disable_capture")
def test_falsy_zero_as_work_wire():
    """Test that work wire is not treated as a falsy zero."""
    op = qp.QROM(
        ((1,), (0,), (0,), (1,)),
        control_wires=[1, 2],
        target_wires=[3],
        work_wires=0,
    )
    qp.testing.assert_valid(op, skip_differentiation=True)


class TestQROM:
    """Test the qp.QROM template."""

    @pytest.mark.jax
    @pytest.mark.parametrize(
        ("bitstrings", "target_wires", "control_wires", "work_wires"),
        [
            (
                np.array(
                    [
                        [1, 1, 1],
                        [1, 0, 1],
                        [1, 0, 0],
                        [1, 1, 0],
                    ]
                ),
                np.array([0, 1, 2]),
                np.array([3, 4]),
                None,
            ),
            (
                [[1, 1], [0, 1], [0, 0], [1, 0]],
                [0, 1],
                [2, 3],
                [4, 5],
            ),
            (
                [[1, 1], [0, 1], [0, 0], [1, 0]],
                [0, 1],
                [2, 3],
                [4, 5, 6, 7, 8, 9],
            ),
            (
                np.array([[0, 1], [0, 1], [0, 0], [0, 0]]),
                np.array([8, 9]),
                np.array([2, 3]),
                np.array([4, 5, 6]),
            ),
            (
                np.array(
                    [
                        [1, 1, 1],
                        [0, 0, 1],
                        [0, 0, 0],
                        [1, 0, 0],
                    ]
                ),
                np.array([0, 1, 9]),
                np.array([2, 3]),
                None,
            ),
            (
                np.array(
                    [
                        [1, 1, 1, 1],
                        [0, 1, 0, 1],
                        [0, 1, 0, 0],
                        [1, 0, 1, 0],
                    ]
                ),
                np.array([0, 1, 9, 10]),
                np.array([2, 3]),
                np.array([8, 5, 6, 7]),
            ),
            # Single bitstring with multiple controls and work wires (num_blocks=1 unary path).
            (
                [[1, 0]],
                [0, 1],
                [2, 3],
                [4],
            ),
            (
                np.array([[1, 0, 1]]),
                np.array([0, 1, 2]),
                np.array([3, 4, 5]),
                np.array([6]),
            ),
            (
                [[0, 1]],
                [0, 1],
                [2, 3, 4],
                [5, 6],
            ),
        ],
    )
    def test_operation_result(self, bitstrings, target_wires, control_wires, work_wires):
        """Test the correctness of the QROM template output."""
        dev = qp.device("default.qubit")

        if isinstance(bitstrings, np.ndarray):
            bitstrings = np.asarray(bitstrings)
        else:
            bitstrings, control_wires, target_wires, work_wires = (
                qp.math.array(bitstrings, like="jax"),
                qp.math.array(control_wires, like="jax"),
                qp.math.array(target_wires, like="jax"),
                qp.math.array(work_wires, like="jax"),
            )

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit(j):
            qp.BasisEmbedding(qp.math.int_to_binary(j, len(control_wires)), wires=control_wires)
            qp.QROM(bitstrings, control_wires, target_wires, work_wires)
            return qp.sample(wires=target_wires)

        num_bitstrings = len(bitstrings)
        for j in range(2 ** len(control_wires)):
            expected = bitstrings[j] if j < num_bitstrings else [0] * len(target_wires)
            assert np.allclose(circuit(j), [int(bit) for bit in expected])

    @pytest.mark.parametrize("work_wires", [[], [6, 7]])
    def test_operation_result_nonzero_target(self, work_wires):
        """Test that QROM XORs the bitstrings onto a non-zero target state."""
        bitstrings = [[0, 1, 1], [1, 1, 0], [1, 0, 0], [0, 0, 1]]
        control_wires = [0, 1]
        target_wires = [2, 3, 4]
        initial_target = [1, 0, 1]
        dev = qp.device("default.qubit")

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit(j):
            qp.BasisEmbedding(qp.math.int_to_binary(j, len(control_wires)), wires=control_wires)
            qp.BasisEmbedding(initial_target, wires=target_wires)
            qp.QROM(bitstrings, control_wires, target_wires, work_wires)
            return qp.sample(wires=target_wires)

        for j, bitstring in enumerate(bitstrings):
            expected = np.bitwise_xor(bitstring, initial_target)
            assert np.allclose(circuit(j), expected)

    @pytest.mark.parametrize(
        ("bitstrings", "target_wires", "control_wires", "work_wires"),
        [
            (
                [[1, 1], [0, 1], [0, 0], [1, 0]],
                [0, 1],
                [2, 3],
                [4, 5],
            ),
            (
                [[0, 1], [0, 1], [0, 0], [0, 0]],
                [17, 18],
                [2, 3],
                [4, 5, 6],
            ),
            (
                [
                    [1, 1, 1],
                    [0, 0, 1],
                    [0, 0, 0],
                    [1, 0, 0],
                ],
                [0, 1, 18],
                [2, 3],
                [17, 5, 6],
            ),
            (
                [
                    [1, 1, 1, 1],
                    [0, 1, 0, 1],
                    [0, 1, 0, 0],
                    [1, 0, 1, 0],
                ],
                [0, 1, 18, 19],
                [2, 3],
                [17, 5, 6, 7],
            ),
        ],
    )
    def test_work_wires_output(self, bitstrings, target_wires, control_wires, work_wires):
        """Tests that QROM does not modify the initial state in work_wires."""
        dev = qp.device("default.qubit")

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            # Initialize the work wires to a non-zero state
            for ind, wire in enumerate(work_wires):
                qp.RX(ind, wires=wire)

            for wire in control_wires:
                qp.Hadamard(wires=wire)

            qp.QROM(bitstrings, control_wires, target_wires, work_wires)

            for ind, wire in enumerate(work_wires):
                qp.RX(-ind, wires=wire)

            return qp.probs(wires=work_wires)

        assert np.isclose(circuit()[0], 1.0)

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize(
        ("num_bitstrings", "control_wires", "target_wires", "work_wires"),
        [
            (1, [], [0], [1]),
            (1, [0], [1], []),
            (2, [0], [1], []),
            (4, [2, 3], [0, 1], [4, 5, 6, 7, 8, 9]),
            (3, [0, 1], [2], [3]),
            (4, [0, 1], [2], []),
            (3, [0, 1], [2], [3, 4]),
            (8, [0, 1, 2], [3, 4], [5, 6, 7, 8, 9, 10, 11]),
            (8, [0, 1, 2], [3, 4], [5]),
            (8, [0, 1, 2], [3, 4], [5, 6]),
            (7, [0, 1, 2], [3, 4], [5, 6, 7, 8, 9, 10, 11]),
            (5, [0, 1, 2], [3, 4], [5]),
            (2, [0, 1, 2], [3, 4], [5, 6]),
            (6, [0, 1, 2], [3, 4], [5, 6]),
            (1, [0, 1], [2, 3], [4]),
            (1, [0, 1, 2], [3, 4, 5], [6]),
            (1, [0, 1, 2, 6], [3, 4, 5], [7, 8, 9]),
            (11, [0, 1, 2, 3], [4, 5], [6, 7]),
            (5, [0, 1, 2, 3], [4], []),
        ],
    )
    def test_decomposition_new(self, num_bitstrings, control_wires, target_wires, work_wires, seed):
        """Tests the decomposition rule implemented with the new system."""
        rng = np.random.default_rng(seed)
        bitstrings = rng.integers(0, 2, size=(num_bitstrings, len(target_wires)))
        op = qp.QROM(
            bitstrings,
            control_wires=control_wires,
            target_wires=target_wires,
            work_wires=work_wires,
        )
        assert_decomposable(op)

    def test_zero_control_wires(self):
        """Test that the edge case of zero control wires works"""

        ops = qp.QROM(
            ((1, 0),),
            target_wires=[0, 1],
            work_wires=None,
            control_wires=[],
        ).decomposition()

        assert len(ops) == 1
        assert qp.equal(ops[0], qp.MultiX([1, 0], wires=[0, 1]))

    @pytest.mark.jax
    def test_traced_wires(self):
        """Test that QROM construction and decomposition do not raise TracerBoolConversionError
        when wires are JAX tracers."""

        jax.config.update("jax_enable_x64", True)

        def build_and_decompose(bitstrings, control_wires, target_wires, work_wires):
            op = qp.QROM(bitstrings, control_wires, target_wires, work_wires)
            op.decomposition()
            return True

        n, m, w = 2, 2, 1
        bitstrings = qp.math.array([[1, 0], [0, 1], [1, 1], [0, 0]], like="jax")
        control_wires = qp.math.arange(0, n, like="jax")
        target_wires = qp.math.arange(n, n + m, like="jax")
        work_wires = qp.math.arange(n + m, n + m + w, like="jax")

        jax.make_jaxpr(build_and_decompose)(bitstrings, control_wires, target_wires, work_wires)

    @pytest.mark.capture
    @pytest.mark.parametrize(
        ("num_bitstrings", "num_controls"),
        [(3, 2), (4, 2), (5, 3), (6, 3), (8, 3), (11, 4), (16, 4), (21, 5)],
    )
    def test_unary_iteration_num_iters_hints(self, num_bitstrings, num_controls, seed):
        """Test that the elbow ladder loops of the unary iteration carry ``num-iters`` hints that
        reproduce the number of elbows applied within the main loop."""
        rng = np.random.default_rng(seed)
        bitstrings = rng.integers(0, 2, size=(num_bitstrings, 2))
        control_wires = list(range(num_controls))
        target_wires = [num_controls, num_controls + 1]
        work_wires = list(range(num_controls + 2, 2 * num_controls + 1))

        plxpr = jax.make_jaxpr(
            lambda: qrom_unary_iteration(bitstrings, control_wires, target_wires, work_wires)
        )()
        ops = qp.testing.plxpr_to_tape(plxpr.jaxpr, plxpr.consts).operations
        num_left_elbows = sum(isinstance(op, TemporaryAND) for op in ops)
        num_right_elbows = sum(
            isinstance(op, qp.ops.Adjoint) and isinstance(op.base, TemporaryAND) for op in ops
        )
        # Opening and closing ladders outside of the main loop have ``num_controls - 1`` elbows
        num_main_loop_iterations = num_bitstrings - 1
        expected_left = (num_left_elbows - num_controls + 1) / num_main_loop_iterations
        expected_right = (num_right_elbows - num_controls + 1) / num_main_loop_iterations

        # Main loop, block load, uncompute ladder, recompute ladder, last block load
        assert hint_helpers.loop_hints(plxpr.jaxpr) == [
            None,
            None,
            pytest.approx(expected_right),
            pytest.approx(expected_left),
            None,
        ]

    @pytest.mark.capture
    @pytest.mark.parametrize(
        ("num_bitstrings", "num_controls"),
        [
            # Cases with 2^(c-2) < num_blocks <= 2^(c-1): these are the only ones that
            # distinguish the quarter-X threshold 2^(c-2) from the mid-CNOT threshold 2^(c-1).
            (2, 2),
            (3, 3),
            (4, 3),
            (7, 4),
            (13, 5),
            (3, 2),
            (4, 2),
            (5, 3),
            (6, 3),
            (8, 3),
            (11, 4),
            (16, 4),
            (21, 5),
            (3, 4),
        ],
    )
    def test_unary_iteration_branch_prob_hints(self, num_bitstrings, num_controls, seed):
        """Test that the conditionals for flipping the iteration bit in the unary iteration carry
        ``branch-prob`` hints that reproduce the number of gates applied within the main loop."""
        rng = np.random.default_rng(seed)
        bitstrings = rng.integers(0, 2, size=(num_bitstrings, 2))
        control_wires = list(range(num_controls))
        target_wires = [num_controls, num_controls + 1]
        work_wires = list(range(num_controls + 2, 2 * num_controls + 1))

        plxpr = jax.make_jaxpr(
            lambda: qrom_unary_iteration(bitstrings, control_wires, target_wires, work_wires)
        )()
        ops = qp.testing.plxpr_to_tape(plxpr.jaxpr, plxpr.consts).operations
        num_x = sum(isinstance(op, qp.X) for op in ops)
        num_cnots = sum(isinstance(op, qp.CNOT) for op in ops)
        num_main_loop_iterations = num_bitstrings - 1
        # The X is applied twice in a single iteration, if at all
        quarter_prob = num_x / 2 / num_main_loop_iterations
        # One CNOT is applied in each iteration, and a second one in a single iteration, if at all
        mid_prob = (num_cnots - num_main_loop_iterations) / num_main_loop_iterations

        quarter_hint = pytest.approx((quarter_prob, 1 - quarter_prob))
        mid_hint = pytest.approx((mid_prob, 1 - mid_prob))
        non_mid_hint = pytest.approx((1 - mid_prob, mid_prob))
        assert hint_helpers.cond_hints(plxpr.jaxpr) == [
            quarter_hint,
            non_mid_hint,
            quarter_hint,
            mid_hint,
            mid_hint,
        ]


@pytest.mark.parametrize(
    ("control_wires", "target_wires", "work_wires", "msg_match"),
    [
        (
            [0, 1, 2],
            [0, 3],
            [4, 5],
            "control_wires and target_wires must not overlap",
        ),
        (
            [0, 1, 2],
            [4],
            [2, 5],
            "control_wires and work_wires must not overlap",
        ),
        (
            [0, 1, 2],
            [4],
            [4],
            "target_wires and work_wires must not overlap",
        ),
    ],
)
def test_wires_error(control_wires, target_wires, work_wires, msg_match):
    """Test an error is raised when a control wire is in one of the ops"""
    with pytest.raises(ValueError, match=msg_match):
        qp.QROM([[1]] * 8, control_wires, target_wires, work_wires)


@pytest.mark.parametrize(
    ("bitstrings", "control_wires", "target_wires", "msg_match"),
    [
        (
            [[1], [0], [0], [1]],
            [0],
            [2],
            (
                r"Not enough control wires \(1\) for the desired number of bitstrings \(4\). "
                "At least 2 control wires are required."
            ),
        ),
        (
            [[1], [0], [0], [1]],
            [0, 1],
            [2, 3],
            "Bitstring length must match the number of target wires.",
        ),
    ],
)
def test_wrong_wires_error(bitstrings, control_wires, target_wires, msg_match):
    """Test that error is raised if more ops are requested than can fit in control wires"""
    with pytest.raises(ValueError, match=msg_match):
        qp.QROM(bitstrings, control_wires, target_wires, work_wires=None)


class TestMeasurementQROM:
    """Test the correctness of the measurement-based QROM decomposition."""

    @pytest.mark.parametrize(
        ("L", "n_extra", "expected_ands"),
        [
            (1, 0, 0),
            (2, 0, 0),
            (3, 0, 1),
            (4, 0, 1),
            (5, 0, 4),
            (6, 0, 4),
            (7, 0, 5),
            (8, 0, 5),
            (9, 0, 9),
            (10, 0, 9),
            (11, 0, 10),
            (12, 0, 10),
            (13, 0, 12),
            (14, 0, 12),
            (15, 0, 13),
            (16, 0, 13),
            (17, 0, 18),
            (1, 1, 0),
            (2, 1, 1),
            (3, 1, 3),
            (4, 1, 3),
            (5, 1, 6),
            (7, 1, 7),
            (8, 1, 7),
            (11, 1, 12),
        ],
    )
    def test_gate_counts(self, L, n_extra, expected_ands):
        """Test the number of TemporaryAND gates, and that the resource estimate counts the
        TemporaryAND and CNOT gates exactly."""
        bitstrings = np.ones((L, 2), dtype=int)
        n_control = math.ceil(math.log2(L)) + n_extra
        wires = qp.registers(
            {"control_wires": n_control, "work_wires": n_control, "target_wires": 2}
        )

        estimate = Counter()
        for op, count in qrom_measurement.compute_resources(
            bitstrings=bitstrings, **wires
        ).gate_counts.items():
            estimate[type(op)] += count
        with qp.queuing.AnnotatedQueue() as q:
            qrom_measurement(bitstrings=bitstrings, **wires)
        actual = Counter(type(op) for op in q.queue)

        assert actual[TemporaryAND] == estimate[TemporaryAND] == expected_ands
        assert actual[qp.CNOT] == estimate[qp.CNOT]

    def test_resources_small_cases(self):
        """Test resource estimates for the L <= 1 and L == 2 edge cases."""
        res_zero = _qrom_measurement_resources(
            bitstrings=Bool[1, 3], control_wires=Wire[0], target_wires=Wire[3], work_wires=Wire[1]
        )
        assert res_zero[qp.MultiX(Bool[3], Wire[3])] == 1

        # The unused control wire gates the load on a flag.
        res_one = _qrom_measurement_resources(
            bitstrings=Bool[1, 3], control_wires=Wire[1], target_wires=Wire[3], work_wires=Wire[1]
        )
        assert res_one == {
            qp.ctrl(qp.MultiX(Bool[3], Wire[3]), Wire[1]): 1,
            qp.X: 1,
            qp.adjoint(qp.X(Wire[1])): 1,
        }

        res_two = _qrom_measurement_resources(
            bitstrings=Bool[2, 3], control_wires=Wire[1], target_wires=Wire[3], work_wires=Wire[1]
        )
        assert res_two[qp.MultiX(Bool[3], Wire[3])] == 1
        assert res_two[qp.ctrl(qp.MultiX(Bool[3], Wire[3]), Wire[1])] == 1

    def test_resources_general_case(self):
        """Test that the general resource estimate contains the expected gate types."""
        res = _qrom_measurement_resources(
            bitstrings=Bool[8, 3], control_wires=Wire[3], target_wires=Wire[3], work_wires=Wire[2]
        )
        assert res[qp.CNOT] == 3
        assert res[qp.ctrl(qp.MultiX(Bool[3], Wire[3]), Wire[1])] == 2

        ppm_counts = sum(v for k, v in res.items() if isinstance(k, PauliMeasure))
        assert ppm_counts > 0
        assert res[qp.CZ] > 0

        # The 5 X-type measurements are spread binomially over the widths 1 to 4, rounded up.
        x_measure_counts = {
            k.pauli_word: v
            for k, v in res.items()
            if isinstance(k, PauliMeasure) and k.pauli_word[0] == "X"
        }
        assert x_measure_counts == {"X": 1, "XX": 2, "XXX": 2, "XXXX": 1}

    def test_resources_from_base(self):
        """Test that resources are extracted from ``base`` (Adjoint path)."""
        # Only bitstrings and target_wires are relevant
        res_direct = _qrom_measurement_resources(
            bitstrings=Bool[8, 3], control_wires=Wire[3], target_wires=Wire[3], work_wires=Wire[1]
        )

        base = qp.QROM(
            bitstrings=Bool[8, 3], control_wires=Wire[3], target_wires=Wire[3], work_wires=Wire[1]
        )
        res_base = _qrom_measurement_resources(base=base)
        assert res_base == res_direct

    @pytest.mark.parametrize("n_extra", [2, 3, 4])
    def test_resources_and_ladder(self, n_extra):
        """The flag ladder (n_extra >= 2) is symmetric: n_extra - 1 TemporaryAND and the same
        number of adjoints.

        The core table is not doubled, so the extra cost is only the AND ladder folding the
        extra wires into the flag: n_extra - 1 opened and n_extra - 1 later uncomputed.
        """
        n_active = 2  # ceil_log2(4)
        res_extra = _qrom_measurement_resources(
            bitstrings=Bool[4, 2],
            control_wires=Wire[n_active + n_extra],
            target_wires=Wire[2],
            work_wires=Wire[1],
        )
        # A single extra wire builds the flag with X gates (no ANDs from folding), so its
        # TemporaryAND count is exactly the gated inner-iterator core; use it as the baseline.
        res_one = _qrom_measurement_resources(
            bitstrings=Bool[4, 2],
            control_wires=Wire[n_active + 1],
            target_wires=Wire[2],
            work_wires=Wire[1],
        )
        # The ladder is symmetric: as many forward ANDs as adjoints.
        assert res_extra[qp.adjoint(TemporaryAND(Wire[3]))] == n_extra - 1
        assert res_extra[TemporaryAND] == res_one[TemporaryAND] + (n_extra - 1)

    @pytest.mark.parametrize("n_targets", [1, 3, 6])
    @pytest.mark.parametrize("n_extra", [0, 1, 2, 3])
    @pytest.mark.parametrize("L", [1, 2, 3, 4, 5, 8, 16])
    def test_resources_bound_decomposition(self, L, n_extra, n_targets, seed):
        """Test that the resource estimate declares every gate type queued by the decomposition
        and upper-bounds its count."""
        # For an inexact estimate, ``assert_valid`` only checks declared gate types, not counts.
        rng = np.random.default_rng(seed)
        bitstrings = rng.integers(0, 2, size=(L, n_targets))
        n_control = math.ceil(math.log2(L)) + n_extra
        wires = qp.registers(
            {"control_wires": n_control, "work_wires": n_control, "target_wires": n_targets}
        )

        estimate = qrom_measurement.compute_resources(bitstrings=bitstrings, **wires).gate_counts
        with qp.queuing.AnnotatedQueue() as q:
            qrom_measurement(bitstrings=bitstrings, **wires)
        actual = Counter(
            abstractify(op.base if isinstance(op, qp.ops.Conditional) else op) for op in q.queue
        )

        # The width of the X-type joint measurements depends on the bitstring data, which the
        # resource function does not see, so only their total number is bounded.
        def is_x_measure(op):
            return isinstance(op, PauliMeasure) and op.pauli_word[0] == "X"

        num_x_measure = sum(c for op, c in actual.items() if is_x_measure(op))
        assert num_x_measure <= sum(c for op, c in estimate.items() if is_x_measure(op))
        for op, count in actual.items():
            assert op in estimate, f"{op} is missing from the resource estimate"
            if not is_x_measure(op):
                assert count <= estimate[op], f"{op}: {count} > {estimate[op]}"

    def test_condition_without_compiler(self):
        """Test that the decomposition is disabled without capture or an active compiler."""
        assert _qrom_measurement_condition(Bool[8, 3], Wire[2], Wire[3], Wire[3]) is False

    def test_condition_with_compiler(self, mocker):
        """Test the condition logic when a compiler is active."""
        mocker.patch(
            "pennylane2.decomposition_rules.templates.subroutines.qrom.compiler.active",
            return_value=True,
        )

        # Small tables (<= 2 bitstrings) are always applicable.
        assert _qrom_measurement_condition(Bool[2, 1], Wire[1], Wire[1], Wire[0]) is True
        # Enough work wires: applicable.
        assert _qrom_measurement_condition(Bool[8, 2], Wire[3], Wire[2], Wire[2]) is True
        # Too few work wires: not applicable.
        assert _qrom_measurement_condition(Bool[8, 3], Wire[3], Wire[3], Wire[0]) is False
        # Parameters extracted from ``base`` (Adjoint path).
        assert (
            _qrom_measurement_condition(
                base=qp.QROM(
                    bitstrings=Bool[8, 3],
                    work_wires=Wire[2],
                    control_wires=Wire[3],
                    target_wires=Wire[3],
                ),
            )
            is True
        )

    @pytest.mark.capture
    @pytest.mark.usefixtures("enable_capture")
    def test_condition_with_capture(self):
        """Rule discovery must accept capture before entering the active compiler context."""
        assert not qp.compiler.active()
        assert _qrom_measurement_condition(Bool[2, 1], Wire[1], Wire[1], Wire[0]) is True
        assert _qrom_measurement_condition(Bool[8, 2], Wire[3], Wire[2], Wire[2]) is True
        assert _qrom_measurement_condition(Bool[8, 2], Wire[3], Wire[2], Wire[1]) is False

    @pytest.mark.capture
    @pytest.mark.usefixtures("enable_capture")
    @pytest.mark.parametrize("num_bitstrings", [4, 7, 8, 11, 16])
    def test_inner_loop_capture(self, num_bitstrings):
        """Capture retains structured loops for dynamic tables and wires."""
        num_controls = math.ceil(math.log2(num_bitstrings))
        controls = qp.math.arange(2 * num_controls + 1, like="jax")
        targets = qp.math.arange(2 * num_controls + 1, 2 * num_controls + 3, like="jax")
        bitstrings = qp.math.zeros((num_bitstrings, 2), like="jax", dtype=int)

        plxpr = jax.make_jaxpr(_measurement_qrom_inner)(controls, targets, bitstrings)

        assert for_loop_prim in extract_all_primitives(plxpr.jaxpr)

    @pytest.mark.capture
    @pytest.mark.parametrize(
        ("num_bitstrings", "num_bits"),
        [(4, 2), (3, 3), (5, 3), (6, 3), (8, 3), (11, 4), (16, 4), (21, 5)],
    )
    def test_inner_loop_num_iters_hints(self, num_bitstrings, num_bits, seed):
        """Test that the ladder loops of the inner iterator carry ``num-iters`` hints that
        reproduce the number of TemporaryAND gates applied within the main loop."""
        rng = np.random.default_rng(seed)
        bitstrings = rng.integers(0, 2, size=(num_bitstrings, 2))
        controls = list(range(2 * num_bits + 1))
        targets = [2 * num_bits + 1, 2 * num_bits + 2]

        with qp.capture.toggle_ctx(False), qp.queuing.AnnotatedQueue() as q:
            _measurement_qrom_inner(controls, targets, bitstrings)
        num_ands = sum(isinstance(op, TemporaryAND) for op in q.queue)

        plxpr = jax.make_jaxpr(lambda: _measurement_qrom_inner(controls, targets, bitstrings))()

        # The opening ladder and the leaf of each pair lie outside of the ladder loops.
        num_pairs = -(-num_bitstrings // 2)
        expected = (num_ands - (num_bits - 1) - num_pairs) / (num_pairs - 1)
        assert hint_helpers.loop_hints(plxpr.jaxpr, skip_none=True) == [
            pytest.approx(expected),
            pytest.approx(expected),
        ]

    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        ("num_bitstrings", "num_extra_controls", "adjoint", "dtype"),
        [
            (4, 0, False, bool),
            (3, 1, False, float),
            (3, 2, False, bool),
            (8, 0, False, bool),
            (16, 0, False, bool),
            (32, 0, False, bool),
            (8, 1, False, bool),
            (9, 0, False, bool),
            (13, 0, False, bool),
            (4, 0, True, float),
            (32, 0, True, bool),
        ],
        ids=[
            "outer",
            "extra-control",
            "extra-controls",
            "inner-pair",
            "inner-loop",
            "nested-ladders",
            "nested-ladders-extra-control",
            "empty-last-quarter",
            "partial-last-quarter",
            "adjoint",
            "nested-ladders-adjoint",
        ],
    )
    def test_graph_decomposition_dynamic_bitstrings(
        self, num_bitstrings, num_extra_controls, adjoint, dtype, seed
    ):
        """Dynamic tables update the base load and corrections, preserving phases and work wires."""
        num_controls = math.ceil(math.log2(num_bitstrings)) + num_extra_controls
        num_targets = 2
        num_work = num_controls - 1
        num_wires = num_controls + num_targets + num_work
        rng = np.random.default_rng(seed)
        logical_state = rng.normal(size=(2**num_controls, 2**num_targets)) + 1j * rng.normal(
            size=(2**num_controls, 2**num_targets)
        )
        logical_state /= qp.math.linalg.norm(logical_state)
        initial_state = qp.math.zeros((*logical_state.shape, 2**num_work), dtype=complex)
        initial_state[:, :, 0] = logical_state

        @qp.qjit(seed=seed)
        @qp.decompose(
            gate_set=qp.gate_sets.CLIFFORD_T_PLUS_RZ | {"PauliMeasure"},
            fixed_decomps={
                "QROM": "measurement",
                "Adjoint(QROM)": "measurement",
            },
        )
        @qp.qnode(qp.device("lightning.qubit", wires=num_wires))
        def circuit(bitstrings):
            qp.StatePrep(initial_state.ravel(), wires=range(num_wires))
            op = qp.QROM(
                bitstrings,
                control_wires=range(num_controls),
                target_wires=range(num_controls, num_controls + num_targets),
                work_wires=range(num_controls + num_targets, num_wires),
            )
            if adjoint:
                qp.adjoint(op)
            return qp.state()

        # Change both the nonzero base row and the relative XOR masks between runtime inputs.
        for pattern in ((1, 2, 0, 3, 2, 3, 1, 0), (2, 2, 3, 2, 0, 1, 3, 1)):
            table = tuple(mask ^ offset for offset in range(4) for mask in pattern)[:num_bitstrings]
            bitstrings = qp.math.int_to_binary(qp.math.array(table), num_targets).astype(dtype)
            # Addresses >= num_bitstrings have no table entry, so their amplitudes stay
            # unchanged, including those selected by nonzero extra control bits.
            expected = initial_state.copy()
            for address, mask in enumerate(table):
                expected[address, :, 0] = logical_state[
                    address, qp.math.arange(2**num_targets) ^ mask
                ]
            # Include relative/global phases and the clean work register in the comparison.
            assert qp.math.allclose(circuit(bitstrings), expected.ravel())

    def test_decomposition_single_bitstring(self):
        """Test the L == 1 branch of the measurement decomposition (no control wires)."""
        with qp.queuing.AnnotatedQueue() as q:
            qrom_measurement(
                bitstrings=np.array([[1, 0, 1]]),
                control_wires=[],
                target_wires=[1, 2, 3],
                work_wires=[],
            )
        ops = q.queue
        assert len(ops) == 1
        assert isinstance(ops[0], qp.MultiX)
        assert ops[0].wires == qp.wires.Wires([1, 2, 3])
        assert np.array_equal(ops[0].data[0], np.array([1, 0, 1]))

    def test_decomposition_two_bitstrings(self):
        """Test the L == 2 branch of the measurement decomposition."""
        with qp.queuing.AnnotatedQueue() as q:
            qrom_measurement(
                bitstrings=np.array([[1, 0, 1], [0, 0, 1]]),
                control_wires=[0],
                target_wires=[1, 2, 3],
                work_wires=[],
            )
        ops = q.queue
        assert isinstance(ops[0], qp.MultiX)
        # The diff bitstring is loaded with a single controlled MultiX.
        assert len(ops[1:]) == 1
        assert isinstance(ops[1], qp.ops.Controlled)
        assert isinstance(ops[1].base, qp.MultiX)

    def test_decomposition_from_base_operator(self):
        """Test that the decomposition extracts arguments from ``base`` (Adjoint path)."""
        op = qp.QROM(
            [[1], [0], [0], [1]],
            control_wires=[0, 1],
            target_wires=[2],
            work_wires=[3],
        )
        with qp.queuing.AnnotatedQueue() as q_base:
            qrom_measurement(base=op)
        with qp.queuing.AnnotatedQueue() as q_direct:
            qrom_measurement(
                bitstrings=op.bitstrings,
                control_wires=op.control_wires,
                target_wires=op.target_wires,
                work_wires=op.work_wires,
            )
        assert len(q_base.queue) == len(q_direct.queue)
        for op_base, op_direct in zip(q_base.queue, q_direct.queue):
            assert type(op_base) is type(op_direct)
            assert op_base.wires == op_direct.wires

    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        "L",
        [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16],
    )
    def test_correctness(self, L, seed):
        """Test correctness of measurement-based QROM for various sizes."""
        rng = np.random.default_rng(seed)
        n_target = 3
        n_input = math.ceil(math.log2(L))
        n_work = n_input - 1

        bitstrings = rng.choice(2, size=(L, n_target))

        total_wires = n_input + n_work + n_target
        dev = qp.device("lightning.qubit", wires=total_wires)

        wires = qp.registers(
            {"control_wires": n_input, "work_wires": n_work, "target_wires": n_target}
        )

        shots = 10

        @qp.qjit
        @qp.decompose(gate_set=qp.gate_sets.CLIFFORD_T_PLUS_RZ | {"PauliMeasure"})
        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(j):
            qp.BasisState(
                qp.math.int_to_binary(j, len(wires["control_wires"])), wires=wires["control_wires"]
            )
            qrom_measurement(bitstrings=bitstrings, **wires)
            return qp.sample(wires=wires["target_wires"]), qp.sample(wires=wires["work_wires"])

        for j in range(L):
            target_samples, work_samples = circuit(j)

            assert target_samples.shape == (shots, n_target)
            assert np.all(
                target_samples == bitstrings[j]
            ), f"L={L}, j={j}: got {target_samples}, expected {bitstrings[j]} (x{shots})"
            assert np.allclose(work_samples, 0), f"j={j}: work wires not clean, got {work_samples}"

    @pytest.mark.catalyst
    @pytest.mark.parametrize("L", range(1, 26))
    def test_no_phases_error(self, L, seed):
        """Test that QROM introduces no relative or global phases."""
        rng = np.random.default_rng(seed)
        n_target = 3

        n_input = max(1, math.ceil(math.log2(L)))
        n_work = max(1, n_input - 1)

        bitstrings = rng.integers(0, 2, size=(L, n_target)).tolist()

        total_wires = n_input + n_work + n_target
        dev = qp.device("lightning.qubit", wires=total_wires)

        control_wires = list(range(n_input))
        work_wires = list(range(n_input, n_input + n_work))
        target_wires = list(range(n_input + n_work, total_wires))

        x_state = rng.random(L) + 1j * rng.random(L)
        x_state /= np.linalg.norm(x_state)

        @qp.qjit(seed=seed)  # Provide a seed for deterministic measurement projections
        @qp.decompose(gate_set=qp.gate_sets.CLIFFORD_T_PLUS_RZ | {"PauliMeasure"})
        @qp.qnode(dev)
        def circuit():
            qp.StatePrep(x_state, wires=control_wires, pad_with=0.0)

            # Put target wires in |+> state, so that QROM should act like the identity overall.
            for wire in target_wires:
                qp.Hadamard(wire)

            qrom_measurement(
                bitstrings=bitstrings,
                control_wires=control_wires,
                target_wires=target_wires,
                work_wires=work_wires,
            )

            return qp.state()

        control_state = np.zeros(2**n_input, dtype=complex)
        control_state[:L] = x_state
        work_state = np.zeros(2**n_work)
        work_state[0] = 1.0
        target_state = np.ones(2**n_target) / np.sqrt(2**n_target)
        expected = np.kron(np.kron(control_state, work_state), target_state)

        # Each execution samples new mid-circuit measurement outcomes, and the phase must be
        # correct for all of them.
        for _ in range(10):
            assert np.allclose(circuit(), expected)

    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        "L",
        [3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15],
    )
    def test_out_of_range_maps_to_identity(self, L, seed):
        """Non-partial QROM: indices j in [L, 2**c) must map to the identity.

        For a non-power-of-two number of bitstrings, the unary iterator fires no
        operator on the out-of-range control states. Those states must therefore
        leave the target register untouched (it stays in |0>) and the work wires
        clean. This is exactly the property that distinguishes the non-partial
        decomposition from the partial one.
        """
        rng = np.random.default_rng(seed)
        n_target = 3
        n_input = math.ceil(math.log2(L))
        n_work = max(1, n_input - 1)

        # Sanity: there must actually be out-of-range states to test.
        assert L < 2**n_input, f"L={L} is a power of two; no out-of-range states"

        bitstrings = rng.choice(2, size=(L, n_target))

        total_wires = n_input + n_work + n_target
        dev = qp.device("lightning.qubit", wires=total_wires)

        wires = qp.registers(
            {"control_wires": n_input, "work_wires": n_work, "target_wires": n_target}
        )

        shots = 10

        @qp.qjit
        @qp.decompose(gate_set=qp.gate_sets.CLIFFORD_T_PLUS_RZ | {"PauliMeasure"})
        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(j):
            qp.BasisState(
                qp.math.int_to_binary(j, len(wires["control_wires"])), wires=wires["control_wires"]
            )
            qrom_measurement(bitstrings=bitstrings, **wires)
            return qp.sample(wires=wires["target_wires"]), qp.sample(wires=wires["work_wires"])

        for j in range(L, 2**n_input):
            target_samples, work_samples = circuit(j)

            assert target_samples.shape == (shots, n_target)
            assert np.allclose(
                target_samples, 0
            ), f"L={L}, out-of-range j={j}: target not identity, got {target_samples}"
            assert np.allclose(
                work_samples, 0
            ), f"L={L}, out-of-range j={j}: work wires not clean, got {work_samples}"

    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        ("L", "n_extra"),
        [
            (1, 1),
            (1, 2),
            (4, 1),
            (4, 2),
            (4, 3),
            (5, 1),
            (5, 2),
            (3, 2),
            (6, 1),
            (7, 2),
            (11, 1),
            (8, 1),
            (8, 2),
            (2, 1),
            (2, 2),
        ],
    )
    def test_extra_control_wires(self, L, n_extra, seed):
        """Extra control wires (beyond ceil_log2(L)) must gate the whole QROM."""

        rng = np.random.default_rng(seed)
        n_target = 3
        n_input = math.ceil(math.log2(L)) + n_extra
        n_work = n_input - 1

        bitstrings = rng.choice(2, size=(L, n_target))

        total_wires = n_input + n_work + n_target
        dev = qp.device("lightning.qubit", wires=total_wires)

        wires = qp.registers(
            {"control_wires": n_input, "work_wires": n_work, "target_wires": n_target}
        )

        shots = 10

        @qp.qjit
        @qp.decompose(gate_set=qp.gate_sets.CLIFFORD_T_PLUS_RZ | {"PauliMeasure"})
        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(j):
            qp.BasisState(
                qp.math.int_to_binary(j, len(wires["control_wires"])), wires=wires["control_wires"]
            )
            qrom_measurement(bitstrings=bitstrings, **wires)
            if n_work:
                return qp.sample(wires=wires["target_wires"]), qp.sample(wires=wires["work_wires"])
            return qp.sample(wires=wires["target_wires"])

        for j in range(2**n_input):
            if n_work:
                target_samples, work_samples = circuit(j)
            else:
                target_samples = circuit(j)

            # Real data is loaded only when all extra (top) wires are zero, i.e. j < L.
            expected = bitstrings[j] if j < L else np.zeros(n_target, dtype=int)
            assert np.all(
                target_samples == expected
            ), f"L={L}, n_extra={n_extra}, j={j}: got {target_samples}, expected {expected}"
            if n_work:
                assert np.allclose(
                    work_samples, 0
                ), f"L={L}, n_extra={n_extra}, j={j}: work wires not clean, got {work_samples}"
