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
"""Tests for LeftQuantumComparator."""

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.testing import assert_valid
from pennylane2.typing import AbstractWires, Wire


@pytest.mark.usefixtures("enable_and_disable_capture")
def test_assert_valid():
    """Test that LeftQuantumComparator passes the standard Operator2 checks,
    with capture enabled and disabled."""
    op = qp.LeftQuantumComparator(
        x_wires=[0, 1, 2],
        y_wires=[3, 4, 5],
        target_wire=6,
        work_wires=[7, 8],
        comparator="<=",
    )
    assert_valid(op, skip_differentiation=True)


class TestLeftQuantumComparator:
    """Test LeftQuantumComparator template."""

    # pylint: disable=too-many-arguments

    @pytest.mark.catalyst
    @pytest.mark.parametrize("comparator", ["<", "<=", ">", ">="])
    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "target_wire", "work_wires", "x", "y"),
        [
            ([0, 3, 6, 9], [1, 4, 7, 10], 11, [2, 5, 8], 1, 1),
            ([0, 3, 6, 9], [1, 4, 7, 10], 11, [2, 5, 8], 2, 1),
            ([0, 3, 6, 9], [1, 4, 7, 10], 11, [2, 5, 8], 1, 2),
            ([0, 3, 6], [1, 4, 7], 11, [2, 5], 2, 5),
        ],
    )
    def test_operation_result(self, comparator, x_wires, y_wires, target_wire, work_wires, x, y):
        """Test that the LeftQuantumComparator template produces the correct output."""

        @qp.qjit
        @qp.qnode(qp.device("lightning.qubit", wires=range(13)), shots=1)
        def circuit():
            qp.BasisState(qp.math.int_to_binary(x, len(x_wires)), wires=x_wires)
            qp.BasisState(qp.math.int_to_binary(y, len(y_wires)), wires=y_wires)
            qp.LeftQuantumComparator(x_wires, y_wires, target_wire, work_wires, comparator)
            qp.CNOT([11, 12])
            qp.adjoint(
                qp.LeftQuantumComparator(x_wires, y_wires, target_wire, work_wires, comparator)
            )
            return qp.sample(wires=[12])

        expected = {"<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y}[comparator]
        assert bool(circuit()) == expected

    @pytest.mark.parametrize(
        ("target_wire", "x_wires", "y_wires", "work_wires", "comparator", "msg_match"),
        [
            (
                8,
                [0, 1, 2],
                [3, 4, 5],
                [1],
                "<",
                "At least 2 work_wires should be provided.",
            ),
            (
                6,
                [0, 1, 2],
                [3, 4, 5],
                [6, 7],
                "<=",
                "None of the wires in work_wires should be the target wire.",
            ),
            (
                8,
                [0, 1, 2],
                [3, 4, 5],
                [1, 6],
                ">=",
                "None of the wires in work_wires should be included in x_wires.",
            ),
            (
                8,
                [0, 1, 2],
                [3, 4, 5],
                [3, 6],
                ">",
                "None of the wires in work_wires should be included in y_wires.",
            ),
            (
                1,
                [0, 1, 2],
                [3, 4, 5],
                [6, 7],
                "<=",
                "None of the wires in x_wires should be the target wire.",
            ),
            (
                9,
                [0, 1, 2],
                [2, 3, 4],
                [6, 7, 8],
                ">=",
                "None of the wires in y_wires should be included in x_wires.",
            ),
            (
                5,
                [0, 1, 2],
                [3, 4, 5],
                [6, 7],
                "<=",
                "None of the wires in y_wires should be the target wire.",
            ),
            (
                8,
                [0, 1, 2],
                [3, 4, 5],
                [6, 7],
                "=",
                "Allowed values for 'comparator' are:",
            ),
            (
                8,
                [0, 2],
                [3, 4, 5],
                [6, 7],
                "<",
                "The number of y_wires should be equal to the number of x_wires",
            ),
        ],
    )
    def test_wires_error(self, target_wire, x_wires, y_wires, work_wires, comparator, msg_match):
        """Test that an error is raised when some work_wires don't meet the requirements."""
        with pytest.raises(ValueError, match=msg_match):
            qp.LeftQuantumComparator(
                x_wires, y_wires, target_wire, work_wires, comparator=comparator
            )

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize(
        ("x_wires", "y_wires"),
        [
            ((), (2, 3)),
            ((0, 1), ()),
            ((), ()),
            (Wire[0], (2, 3)),
            ((0, 1), Wire[0]),
            (Wire[0], Wire[0]),
        ],
    )
    def test_empty_registers(self, x_wires, y_wires):
        """Reject either empty input register, including abstract registers of known size."""
        with pytest.raises(ValueError, match="x_wires and y_wires must be non-empty"):
            qp.LeftQuantumComparator(x_wires, y_wires, 4, (5,), "<=")

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "target_wire", "work_wires"),
        [
            (Wire[2], (2, 3), 4, (5,)),
            ((0, 1), Wire[2], 4, (5,)),
            ((0, 1), (2, 3), Wire[1], (5,)),
            ((0, 1), (2, 3), 4, Wire[1]),
            (Wire[2], Wire[2], Wire[1], Wire[1]),
            (Wire[1], (1,), 2, ()),
        ],
    )
    def test_abstract_wire_arguments(self, x_wires, y_wires, target_wire, work_wires):
        """Preserve each abstract placeholder when other wire arguments are concrete."""
        op = qp.LeftQuantumComparator(x_wires, y_wires, target_wire, work_wires, "<=")

        for name, wires in zip(op.wire_argnames, (x_wires, y_wires, target_wire, work_wires)):
            expected = wires if isinstance(wires, AbstractWires) else qp.wires.Wires(wires)
            assert op.arguments[name] == expected

    @pytest.mark.usefixtures("disable_capture")
    @pytest.mark.parametrize("x_wires", [(0, 1), Wire[2]])
    def test_unknown_work_wire_count(self, x_wires):
        """Defer the work-wire count check when its size is unknown outside capture."""
        op = qp.LeftQuantumComparator(x_wires, (2, 3), 4, Wire[-1], "<=")

        assert op.arguments["work_wires"] == Wire[-1]

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "target_wire", "work_wires", "msg_match"),
        [
            (Wire[2], (2, 3), 4, (4,), "work_wires should be the target wire"),
            ((0, 1), Wire[2], 4, (1,), "work_wires should be included in x_wires"),
            (Wire[2], (2, 3), 4, (2,), "work_wires should be included in y_wires"),
            ((0, 1), Wire[2], 1, (5,), "x_wires should be the target wire"),
            ((0, 1), (1, 2), Wire[1], (5,), "y_wires should be included in x_wires"),
            (Wire[2], (2, 3), 3, (5,), "y_wires should be the target wire"),
            (Wire[2], (2,), 4, (5,), "number of y_wires should be equal"),
            ((0, 1), Wire[1], 4, (5,), "number of y_wires should be equal"),
            (Wire[2], Wire[2], 4, Wire[0], "At least 1 work_wires should be provided"),
            ((0, 1), (2, 3), 4, Wire[0], "At least 1 work_wires should be provided"),
            (Wire[3], Wire[3], 6, (7,), "At least 2 work_wires should be provided"),
        ],
    )
    def test_invalid_mixed_wire_arguments(
        self, x_wires, y_wires, target_wire, work_wires, msg_match
    ):
        """Abstract placeholders do not bypass known wire counts or concrete overlaps."""
        with pytest.raises(ValueError, match=msg_match):
            qp.LeftQuantumComparator(x_wires, y_wires, target_wire, work_wires, "<=")

    @pytest.mark.parametrize("comparator", ["<", "<=", ">", ">="])
    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "target_wire", "work_wires"),
        [
            ([0, 3, 6, 9], [12, 13, 14, 15], 11, [2, 5, 8]),
            ([0, 3, 6, 9], [12, 13, 14, 15], 11, [2, 5, 8]),
            ([0, 3, 6], [12, 13, 14], 11, [2, 5]),
        ],
    )
    @pytest.mark.parametrize("seed", [42, 123])
    def test_no_phase_errors(self, x_wires, y_wires, target_wire, work_wires, comparator, seed):
        """Test that the comparator introduces no complex phases.
        A correct classical reversible circuit is a real permutation matrix,
        so a real positive input must produce a real positive output."""

        dev = qp.device("default.qubit")

        @qp.qnode(dev)
        def circuit(x_state, y_state):
            qp.StatePrep(x_state, x_wires)
            qp.StatePrep(y_state, y_wires)

            qp.LeftQuantumComparator(x_wires, y_wires, target_wire, work_wires, comparator)
            return qp.state()

        num_x = 2 ** len(x_wires)
        num_y = 2 ** len(y_wires)

        rng = np.random.default_rng(seed)

        # Real positive superposition: all components strictly > 0
        x_state = rng.random(num_x)
        x_state /= np.linalg.norm(x_state)

        y_state = rng.random(num_y)
        y_state /= np.linalg.norm(y_state)

        state = np.asarray(circuit(x_state, y_state))

        # All amplitudes must be real (no imaginary component)
        assert np.allclose(state.imag, 0.0), "Phase error: imaginary components detected"
        # All non-zero amplitudes must be non-negative
        assert np.all(state.real >= -1e-10), "Phase error: negative amplitudes detected"
