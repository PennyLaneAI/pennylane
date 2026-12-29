# Copyright 2024 Xanadu Quantum Technologies Inc.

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
Tests for the GQSP template.
"""

import numpy as np
import pytest
from helpers.decomposition_helpers import first_applicable_decomposition
from numpy.linalg import matrix_power

import pennylane2 as qp
from pennylane2.testing import assert_decomposable


class TestGQSP:
    """Test the qp.GQSP template."""

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize(
        "unitary",
        (
            qp.RX(0.3, 1),
            qp.prod(qp.RX(0.3, 1), qp.RZ(0.6, 1)),
        ),
    )
    @pytest.mark.parametrize("shift", [0, -2, -6, np.int64(3)])
    def test_standard_validity(self, unitary, shift):
        """Test standard validity criteria with assert_valid."""

        angles = np.ones([3, 5])

        op = qp.GQSP(unitary, angles, control=(0,), shift=shift)
        qp.testing.assert_valid(op, skip_differentiation=True, skip_bind_new_parameters=True)

    @pytest.mark.parametrize(
        "angles",
        [
            [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            ((1, 2, 3), (4, 5, 6), (7, 8, 9)),
            [np.array([1, 2, 3]), np.array([4, 5, 6]), np.array([7, 8, 9])],
            (np.array([1, 2, 3]), np.array([4, 5, 6]), np.array([7, 8, 9])),
        ],
    )
    def test_non_array_angles_are_cast_to_arrays(self, angles):
        """Test that angles that are not in arrays are cast to arrays."""
        op = qp.GQSP(qp.X(0), angles, control=1)
        assert isinstance(op.angles, np.ndarray)
        assert np.allclose(op.angles, np.array(angles))

    def test_wires(self):
        """Test that wires are in the correct order."""
        u_wires = [4, 1]
        c_wires = [0]
        op = qp.GQSP(qp.CNOT(u_wires), angles=np.ones([3, 5]), control=c_wires)
        # Control wires from wire_argnames should be first followed by the wires of
        # the unitary hybrid argument
        assert op.wires == qp.wires.Wires(c_wires + u_wires)

    def test_default_arguments(self):
        """Test the default values of work_wires, work_wire_type and shift."""
        op = qp.GQSP(qp.Z(1), angles=np.ones([3, 2]), control=0)
        assert op.work_wires == qp.wires.Wires(())
        assert op.work_wire_type == "borrowed"
        assert op.shift == 0

    @pytest.mark.parametrize("work_wire, register", [(0, "control"), (1, "unitary.wires")])
    def test_work_wire_overlap(self, work_wire, register):
        """Reject overlapping work wires before decomposition, even for a constant polynomial."""
        with pytest.raises(ValueError, match=rf"{register} and work_wires must not overlap"):
            qp.GQSP(qp.RX(0.3, 1), np.ones((3, 1)), control=0, work_wires=[work_wire])

    @pytest.mark.parametrize(
        "control, work_wires",
        [(qp.typing.Wire[1], [2]), (0, qp.typing.Wire[1]), (qp.typing.Wire[1], qp.typing.Wire[1])],
    )
    def test_abstract_wire_registers(self, control, work_wires):
        """Accept abstract and mixed wire registers during construction."""
        op = qp.GQSP(qp.RX(0.3, 1), np.ones((3, 2)), control=control, work_wires=work_wires)
        assert op.control == qp.wires.Wires(control)
        assert op.work_wires == qp.wires.Wires(work_wires)

    @pytest.mark.parametrize("work_wire_type", ["borrowed", "zeroed"])
    def test_work_wires_are_forwarded_to_controlled_unitary(self, work_wire_type):
        """Test that work_wires reach the controlled unitary, the only gate of the
        decomposition that can use them, and that they stay out of ``op.wires``."""
        angles = np.array([[1, 2], [3, 4], [5, 6]])
        op = qp.GQSP(qp.Z(1), angles, control=0, work_wires=[2, 3], work_wire_type=work_wire_type)
        assert op.work_wires == qp.wires.Wires([2, 3])
        assert op.wires == qp.wires.Wires([0, 1])

        [controlled] = [
            o for o in first_applicable_decomposition(op) if o.wires == qp.wires.Wires([0, 1])
        ]
        qp.assert_equal(
            controlled,
            qp.ctrl(
                qp.Z(1),
                control=0,
                control_values=[0],
                work_wires=[2, 3],
                work_wire_type=work_wire_type,
            ),
        )

        assert_decomposable(op)

    @pytest.mark.parametrize(
        ("unitary", "poly"),
        [
            (qp.RX(0.3, wires=1), [0.3, -0.2j, 0.1]),
            (qp.RZ(1.3, wires=1), [-0.3j, -0.2j, 0, 0, 0.2]),
            (qp.RY(0.2, wires=1), [0.4, -0, 0.2, 0, 0.2]),
            (qp.prod(qp.RX(0.3, 1), qp.RZ(0.6, 1)), [0.1, 0.2j, 0.3]),
            (qp.CNOT(wires=[1, 2]), [0.1, 0.2j, 0.3]),
        ],
    )
    @pytest.mark.parametrize("shift", [-5, -2, -1, 0, 1, 3])
    def test_correct_algorithm(self, unitary, poly, shift):
        """Test that poly_to_angles and GQSP produce the correct solution U^shift poly(U),
        including shifts larger than the degree of the polynomial."""

        angles = qp.poly_to_angles(poly, "GQSP")

        dev = qp.device("default.qubit")

        @qp.qnode(dev)
        def circuit(angles):
            qp.GQSP(unitary, angles, control=0, shift=shift)
            return qp.expval(qp.Z(0))

        dim = 2 ** len(unitary.wires)
        unitary_matrix = qp.matrix(unitary)
        expected_output = sum(
            [coeff * matrix_power(unitary_matrix, i + shift) for i, coeff in enumerate(poly)]
        )
        generated_output = qp.matrix(circuit, wire_order=[0] + list(unitary.wires))(angles)

        assert np.allclose(expected_output, generated_output[:dim, :dim])

    @pytest.mark.parametrize(
        ("unitary"),
        [
            (qp.RX(0.3, wires=1)),
            (qp.RZ(1.3, wires=1)),
            (qp.RY(0.2, wires=1)),
        ],
    )
    def test_correct_template(self, unitary):
        """Test that GQSP produce the correct solution"""

        # Precalucated angles for polynomial p(x) = 0.1 + 0.2x + 0.3x^2
        angles = [
            np.array([0.10798862, 0.22107159, 1.25635543]),
            np.array([-3.14159265, 0.0, 0.0]),
            np.array([3.14159265, 0.0, 0.0]),
        ]

        dev = qp.device("default.qubit")

        @qp.qnode(dev)
        def circuit(angles):
            qp.GQSP(unitary, angles, control=0)
            return qp.expval(qp.Z(0))

        unitary_matrix = qp.matrix(unitary)
        expected_output = sum(
            [coeff * matrix_power(unitary_matrix, i) for i, coeff in enumerate([0.1, 0.2, 0.3])]
        )
        generated_output = qp.matrix(circuit, wire_order=[0, 1])(angles)[:2, :2]

        assert np.allclose(expected_output, generated_output)

    def test_queueing(self):
        """Test that no additional gates are being queued"""

        with qp.queuing.AnnotatedQueue() as q:
            qp.GQSP(qp.Z(1), np.ones([3, 3]), control=0)

        assert len(q.queue) == 1
        assert q.queue[0].name == "GQSP"

    def test_queueing_dequeues_unitary(self):
        """Test that the ``unitary`` operator is dequeued when creating a GSQP in a
        queuing context."""

        with qp.queuing.AnnotatedQueue() as q:
            unitary = qp.Z(1)
            op = qp.GQSP(unitary, np.ones([3, 3]), control=0)

        assert len(q.queue) == 1
        assert q.queue[0] is op

    def test_map_wires(self):
        """Test that ``map_wires`` works correctly."""

        op = qp.GQSP(qp.RX(0.3, wires=1), np.ones([3, 3]), control=0)
        compare_op = qp.GQSP(qp.RX(0.3, wires=1), np.ones([3, 3]), control=0)
        mapped_op = op.map_wires({0: 11, 1: 10})
        expected_mapped_op = qp.GQSP(qp.RX(0.3, wires=10), np.ones([3, 3]), control=11)

        qp.assert_equal(mapped_op, expected_mapped_op)
        # Check that the original op is not mutated
        qp.assert_equal(op, compare_op)

    @pytest.mark.parametrize(
        ("shift", "power", "num_shifted_ctrl"),
        [
            (0, None, 0),
            # a negative shift smaller than the degree only modifies the first controlled ops
            (-1, None, 1),
            # the powers that do not fit in the controlled ops are applied at the start
            (-3, qp.pow(qp.adjoint(qp.Z(1)), 1), 2),
            (2, qp.pow(qp.Z(1), 2), 0),
        ],
    )
    def test_decomposition(self, shift, power, num_shifted_ctrl):
        """Test the decomposition, where a negative shift replaces the first controlled
        unitaries by the adjoint unitary controlled on |1>."""

        angles = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

        decomposition = first_applicable_decomposition(
            qp.GQSP(qp.Z(1), angles, control=0, shift=shift)
        )

        def rotation(i):
            return [
                qp.PauliX(wires=0),
                qp.U3(2 * angles[0, i], angles[1, i], angles[2, i], wires=0),
                qp.PauliX(wires=0),
                qp.PauliZ(wires=0),
            ]

        expected = ([power] if power is not None else []) + rotation(0)
        for i in range(1, 3):
            if i <= num_shifted_ctrl:
                expected.append(qp.ctrl(qp.adjoint(qp.Z(1)), control=0, control_values=[1]))
            else:
                expected.append(qp.ctrl(qp.Z(1), control=0, control_values=[0]))
            expected += rotation(i)

        assert len(decomposition) == len(expected)
        for op1, op2 in zip(decomposition, expected):
            qp.assert_equal(op1, op2)

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("shift", [0, -1, -2, -4, 3])
    @pytest.mark.parametrize(
        ("work_wires", "work_wire_type"), [(None, "borrowed"), ([2], "borrowed"), ([2], "zeroed")]
    )
    def test_decomposition_new(self, shift, work_wires, work_wire_type):
        """Tests the decomposition rule implemented with the new system."""
        angles = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        op = qp.GQSP(
            qp.Z(1),
            angles,
            control=0,
            work_wires=work_wires,
            work_wire_type=work_wire_type,
            shift=shift,
        )

        assert_decomposable(op)

    @pytest.mark.parametrize("shift", [1.5, True, "1", None])
    def test_invalid_shift_raises(self, shift):
        """Test that a non-integer shift raises an error."""
        with pytest.raises(TypeError, match="shift must be an integer"):
            qp.GQSP(qp.RX(0.3, 1), np.ones([3, 3]), control=0, shift=shift)

    @pytest.mark.jax
    def test_gqsp_jax(self):
        """Test that GQSP works with jax"""

        import jax.numpy as jnp

        angles = np.array([[1, 2], [3, 4], [5, 6]])

        dev = qp.device("default.qubit")

        @qp.qnode(dev)
        def circuit(angles):
            qp.GQSP(qp.RX(0.3, wires=1), angles, control=0)
            return qp.expval(qp.Z(0))

        expected_output = jnp.array(qp.matrix(circuit, wire_order=[0, 1])(angles))
        generated_output = qp.matrix(circuit, wire_order=[0, 1])(jnp.array(angles))

        assert np.allclose(expected_output, generated_output)
        assert qp.math.get_interface(generated_output) == "jax"

    @pytest.mark.torch
    def test_gqsp_torch(self):
        """Test that GQSP works with torch"""

        import torch

        angles = np.array([[1, 2], [3, 4], [5, 6]])

        dev = qp.device("default.qubit")

        @qp.qnode(dev)
        def circuit(angles):
            qp.GQSP(qp.RX(0.3, wires=1), angles, control=0)
            return qp.expval(qp.Z(0))

        expected_output = torch.tensor(qp.matrix(circuit, wire_order=[0, 1])(angles))
        generated_output = qp.matrix(circuit, wire_order=[0, 1])(torch.tensor(angles))

        assert np.allclose(expected_output, generated_output)
        assert qp.math.get_interface(generated_output) == "torch"

    @pytest.mark.jax
    @pytest.mark.parametrize("shift", [0, -3, -1, 2])
    def test_gqsp_jax_jit(self, shift):
        """Test that GQSP works with jax.jit"""

        import jax
        import jax.numpy as jnp

        angles = jnp.array([[1, 2], [3, 4], [5, 6]])

        dev = qp.device("default.qubit")

        @qp.qnode(dev)
        def circuit(angles):
            qp.GQSP(qp.RX(0.3, wires=1), angles, control=0, shift=shift)
            return qp.expval(qp.Z(0) @ qp.Z(1))

        expected_output = circuit(angles)

        jit_circuit = jax.jit(circuit)
        generated_output = jit_circuit(angles)

        assert np.allclose(expected_output, generated_output)
        assert qp.math.get_interface(generated_output) == "jax"
