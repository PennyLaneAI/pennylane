# Copyright 2018-2023 Xanadu Quantum Technologies Inc.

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
Tests for the QSVT template and qsvt wrapper function.
"""

from copy import deepcopy

import numpy as np
import pytest
from numpy.linalg import matrix_power
from numpy.polynomial.chebyshev import Chebyshev
from scipy.special import jv

import pennylane2 as qp
from pennylane2.core.queuing import AnnotatedQueue
from pennylane2.templates.subroutines.qsvt import (
    _cheby_pol,
    _complementary_poly,
    _poly_func_scipy,
    _qsp_iterate,
    _qsp_iterate_broadcast,
    _qsp_optimization_scipy,
    _W_of_x,
    _z_rotation,
)
from pennylane2.testing import assert_decomposable
from pennylane2.transforms import _tape_decompose as decompose


def qfunc(A):
    """Used to test queuing in the next test."""
    return qp.RX(A[0][0], wires=0)


def qfunc2(A):
    """Used to test queuing in the next test."""
    return qp.prod(qp.PauliX(wires=0), qp.RZ(A[0][0], wires=0))


def lst_phis(phis):
    """Used to test queuing in the next test."""
    return [qp.PCPhase(i, 2, wires=[0, 1]) for i in phis]


def generate_polynomial_coeffs(degree, parity=None):
    rng = np.random.default_rng(seed=123)
    if parity is None:
        polynomial_coeffs_in_canonical_basis = rng.normal(size=degree + 1)
        return polynomial_coeffs_in_canonical_basis / np.sum(
            np.abs(polynomial_coeffs_in_canonical_basis)
        )
    if parity == 0:
        assert degree % 2 == 0.0
        polynomial_coeffs_in_canonical_basis = np.zeros(degree + 1)
        polynomial_coeffs_in_canonical_basis[0::2] = rng.normal(size=degree // 2 + 1)
        return polynomial_coeffs_in_canonical_basis / np.sum(
            np.abs(polynomial_coeffs_in_canonical_basis)
        )

    if parity == 1:
        assert degree % 2 == 1.0
        polynomial_coeffs_in_canonical_basis = np.zeros(degree + 1)
        polynomial_coeffs_in_canonical_basis[1::2] = rng.uniform(size=degree // 2 + 1)
        return polynomial_coeffs_in_canonical_basis / np.sum(
            np.abs(polynomial_coeffs_in_canonical_basis)
        )

    raise ValueError(f"parity must be None, 0 or 1 but got {parity}")


def random_poly_on_circle(degree, max_abs):
    """Random complex polynomial with the given maximum absolute value on the unit circle."""
    rng = np.random.default_rng(degree)
    poly = rng.normal(size=degree + 1) + 1j * rng.normal(size=degree + 1)
    return poly * max_abs / np.abs(np.fft.fft(poly, 2**20)).max()


@pytest.mark.unit
class TestQSVTBasics:
    """Basic validity checks for QSVT."""

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize(
        "UA, projectors",
        [
            (qp.X(0), [qp.PCPhase(0.2, dim=1, wires=0), qp.PCPhase(0.3, dim=1, wires=0)]),
            (qp.H(0), [qp.RZ(0.1, wires=0), qp.RZ(0.2, wires=0), qp.RZ(0.3, wires=0)]),
        ],
    )
    def test_standard_validity(self, UA, projectors):
        """Test standard validity criteria with assert_valid."""
        op = qp.QSVT(UA, projectors)
        qp.testing.assert_valid(op)

    def test_init_error(self):
        """Test that an error is raised if a non-operation object is passed
        for the block-encoding."""
        with pytest.raises(ValueError, match="Input block encoding must be an Operator"):
            qp.QSVT(1.23, [qp.Identity(wires=0)])

    def test_decomposition_queues_its_contents(self):
        """Test that the decomposition method queues the decomposition in the correct order."""
        lst_projectors = [qp.PCPhase(0.2, dim=1, wires=0), qp.PCPhase(0.3, dim=1, wires=0)]
        op = qp.QSVT(qp.PauliX(wires=0), lst_projectors)
        with qp.queuing.AnnotatedQueue() as q:
            decomp = op.decomposition()

        ops = qp.tape.QuantumScript.from_queue(q).operations
        for op1, op2 in zip(ops, decomp):
            qp.assert_equal(op1, op2)

    _decomposition_cases = [
        (
            qp.BlockEncode([[0.1, 0.2], [0.3, 0.4]], wires=[0, 1]),
            [qp.PCPhase(0.5, dim=2, wires=[0, 1]), qp.PCPhase(0.5, dim=2, wires=[0, 1])],
            [
                qp.PCPhase(0.5, dim=2, wires=[0, 1]),
                qp.BlockEncode(np.array([[0.1, 0.2], [0.3, 0.4]]), wires=[0, 1]),
                qp.PCPhase(0.5, dim=2, wires=[0, 1]),
            ],
        ),
        (
            qp.BlockEncode([[0.3, 0.1], [0.2, 0.4]], wires=[0, 1]),
            [qp.PCPhase(0.5, dim=2, wires=[0, 1]), qp.PCPhase(0.3, dim=2, wires=[0, 1])],
            [
                qp.PCPhase(0.5, dim=2, wires=[0, 1]),
                qp.BlockEncode(np.array([[0.3, 0.1], [0.2, 0.4]]), wires=[0, 1]),
                qp.PCPhase(0.3, dim=2, wires=[0, 1]),
            ],
        ),
        (
            qp.Hadamard(wires=0),
            [qp.RZ(-2 * theta, wires=0) for theta in [1.23, -0.5, 4]],
            [
                qp.RZ(-2.46, wires=[0]),
                qp.change_op_basis(qp.Hadamard(0), qp.RZ(1.0, 0)),
                qp.RZ(-8, wires=[0]),
            ],
        ),
    ]

    @pytest.mark.parametrize(("UA", "projectors", "expected"), _decomposition_cases)
    def test_decomposition_new(self, UA, projectors, expected):
        """Test the decomposition of the QSVT template."""

        for rule in qp.list_decomps(qp.QSVT):
            with AnnotatedQueue() as q:
                rule(UA=UA, projectors=projectors)

            for i, op in enumerate(expected):
                assert op == q.queue[i]

    @pytest.mark.capture
    @pytest.mark.parametrize(("UA", "projectors", "expected"), _decomposition_cases)
    def test_decomposition_new_capture(self, UA, projectors, expected):
        """Test the decomposition of the QSVT template."""

        for rule in qp.list_decomps(qp.QSVT):

            def circuit():
                rule(UA=UA, projectors=projectors)  # pylint: disable=cell-var-from-loop

            jaxpr = qp.capture.make_plxpr(circuit)()
            tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts)

            assert len(tape.operations) == len(expected)
            for actual, op in zip(tape.operations, expected, strict=True):
                qp.assert_equal(actual, op)

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize(
        ("UA", "projectors"),
        [
            (
                qp.BlockEncode([[0.1, 0.2], [0.3, 0.4]], wires=[0, 1]),
                [qp.PCPhase(0.5, dim=2, wires=[0, 1]), qp.PCPhase(0.5, dim=2, wires=[0, 1])],
            ),
            (
                qp.BlockEncode([[0.3, 0.1], [0.2, 0.9]], wires=[0, 1]),
                [qp.PCPhase(0.5, dim=2, wires=[0, 1]), qp.PCPhase(0.3, dim=2, wires=[0, 1])],
            ),
            (
                qp.Hadamard(wires=0),
                [qp.RZ(-2 * theta, wires=0) for theta in [1.23, -0.5, 4]],
            ),
        ],
    )
    def test_decomposition(self, UA, projectors):
        op = qp.QSVT(UA, projectors)
        assert_decomposable(op)

    def test_wire_order(self):
        """Test that the wire order is preserved."""

        op1 = qp.GroverOperator(wires=[0, 3])
        op2 = qp.QFT(wires=[2, 1])
        qsvt_wires = qp.QSVT(op2, [op1]).wires
        assert qsvt_wires == op1.wires + op2.wires

    def test_label(self):
        """Test that the label method returns the correct string label"""
        op = qp.QSVT(qp.Hadamard(0), [qp.Identity(0)])
        assert op.label() == "QSVT"
        assert op.label(base_label="custom_label") == "custom_label"

    def test_data(self):
        """Test that the data property is read-only."""
        op = qp.QSVT(qp.RX(1, wires=0), [qp.RY(2, wires=0), qp.RZ(3, wires=0)])
        assert op.data == (1, 2, 3)

        with pytest.raises(AttributeError, match="property 'data' of 'QSVT' object has no setter"):
            setattr(op, "data", [4, 5, 6])

    def test_copy(self):
        """Test that a QSVT operator can be deepcopied."""
        orig_op = qp.QSVT(qp.RX(1, wires=0), [qp.RY(2, wires=0), qp.RZ(3, wires=0)])
        copy_op = deepcopy(orig_op)
        qp.assert_equal(orig_op, copy_op)

        # Ensure the (nested) operations are copied instead of aliased.
        assert orig_op is not copy_op
        assert orig_op.UA is not copy_op.UA

        orig_projectors = orig_op.projectors
        copy_projectors = copy_op.projectors
        assert all(p1 is not p2 for p1, p2 in zip(orig_projectors, copy_projectors))

    def test_bind_new_parameters(self):
        """Test that bind_new_parameters rebinds UA and projectors without mutating the original."""

        op = qp.QSVT(qp.RX(1, wires=0), [qp.RY(2, wires=0), qp.RZ(3, wires=0)])
        new_op = qp.ops.functions.bind_new_parameters(op, (4, 5, 6))

        qp.assert_equal(new_op, qp.QSVT(qp.RX(4, wires=0), [qp.RY(5, wires=0), qp.RZ(6, wires=0)]))
        assert new_op is not op
        assert new_op.UA is not op.UA
        assert op.data == (1, 2, 3)


@pytest.mark.integration
class TestQSVTIntegration:
    """Test the qp.QSVT template."""

    @pytest.mark.parametrize(
        ("U_A", "lst_projectors", "wires", "operations"),
        [
            (
                qp.BlockEncode([[0.1, 0.2], [0.3, 0.4]], wires=[0, 1]),
                [qp.PCPhase(0.5, dim=2, wires=[0, 1]), qp.PCPhase(0.5, dim=2, wires=[0, 1])],
                [0, 1],
                [
                    qp.PCPhase(0.5, dim=2, wires=[0, 1]),
                    qp.BlockEncode([[0.1, 0.2], [0.3, 0.4]], wires=[0, 1]),
                    qp.PCPhase(0.5, dim=2, wires=[0, 1]),
                ],
            ),
            (
                qp.BlockEncode([[0.3, 0.1], [0.2, 0.9]], wires=[0, 1]),
                [qp.PCPhase(0.5, dim=2, wires=[0, 1]), qp.PCPhase(0.3, dim=2, wires=[0, 1])],
                [0, 1],
                [
                    qp.PCPhase(0.5, dim=2, wires=[0, 1]),
                    qp.BlockEncode([[0.3, 0.1], [0.2, 0.9]], wires=[0, 1]),
                    qp.PCPhase(0.3, dim=2, wires=[0, 1]),
                ],
            ),
            (
                qp.Hadamard(wires=0),
                [qp.RZ(-2 * theta, wires=0) for theta in [1.23, -0.5, 4]],
                [0],
                [
                    qp.RZ(-2.46, wires=0),
                    qp.Hadamard(0),
                    qp.RZ(1, wires=0),
                    qp.Hadamard(0),
                    qp.RZ(-8, wires=0),
                ],
            ),
        ],
    )
    def test_output(self, U_A, lst_projectors, wires, operations):
        """Test that qp.QSVT produces the intended measurements."""
        dev = qp.device("default.qubit", wires=len(wires))

        @qp.qnode(dev)
        def circuit():
            qp.QSVT(U_A, lst_projectors)
            return qp.expval(qp.PauliZ(wires=0))

        @qp.qnode(dev)
        def circuit_correct():
            for op in operations:
                qp.apply(op)
            return qp.expval(qp.PauliZ(wires=0))

        assert np.isclose(circuit(), circuit_correct())

    @pytest.mark.parametrize(
        ("U_A", "lst_projectors", "results"),
        [
            (
                qp.BlockEncode(0.1, wires=0),
                [qp.PCPhase(0.2, dim=1, wires=0), qp.PCPhase(0.3, dim=1, wires=0)],
                [
                    qp.PCPhase(0.2, dim=2, wires=[0]),
                    qp.BlockEncode(np.array([[0.1]]), wires=[0]),
                    qp.PCPhase(0.3, dim=2, wires=[0]),
                ],
            ),
            (
                qp.PauliZ(wires=0),
                [qp.RZ(0.1, wires=0), qp.RY(0.2, wires=0), qp.RZ(0.3, wires=1)],
                [
                    qp.RZ(0.1, wires=[0]),
                    qp.Z(0),
                    qp.RY(0.2, wires=[0]),
                    qp.Z(0),
                    qp.RZ(0.3, wires=[1]),
                ],
            ),
        ],
    )
    def test_queuing_ops(self, U_A, lst_projectors, results):
        """Test that qp.QSVT queues operations in the correct order."""
        with qp.core.queuing.AnnotatedQueue() as tape_queue:
            qp.QSVT(U_A, lst_projectors)

        tape = qp.core.qscript.QuantumScript.from_queue(tape_queue)

        [tape], _ = decompose(tape, gate_set={"PCPhase", "BlockEncode", "RZ", "RY", "Z"})
        for idx, val in enumerate(tape.operations):
            assert val.name == results[idx].name
            assert val.parameters == results[idx].parameters

    @pytest.mark.parametrize(
        ("U_A", "lst_projectors", "results"),
        [
            (
                qp.PauliX(wires=0),
                [qp.PCPhase(0.2, dim=1, wires=0), qp.PCPhase(0.3, dim=1, wires=0)],
                [
                    qp.PCPhase(0.2, dim=1, wires=[0]),
                    qp.PauliX(wires=0),
                    qp.PCPhase(0.3, dim=1, wires=[0]),
                ],
            ),
            (
                qp.PauliZ(wires=0),
                [qp.RZ(0.1, wires=0), qp.RY(0.2, wires=0), qp.RZ(0.3, wires=1)],
                [
                    qp.RZ(0.1, wires=[0]),
                    qp.change_op_basis(qp.PauliZ(wires=[0]), qp.RY(0.2, wires=[0])),
                    qp.RZ(0.3, wires=[1]),
                ],
            ),
        ],
    )
    def test_queuing_ops_defined_in_circuit(self, U_A, lst_projectors, results):
        """Test that qp.QSVT queues operations correctly."""

        with qp.queuing.AnnotatedQueue() as q:
            qp.QSVT(U_A, lst_projectors)

        tape = qp.tape.QuantumScript.from_queue(q)

        with qp.queuing.AnnotatedQueue() as q:
            qp.QSVT.compute_decomposition(UA=U_A, projectors=lst_projectors)

        tape2 = qp.tape.QuantumScript.from_queue(q)

        [tape], _ = decompose(tape, gate_set={"Z", "RY", "RZ", "X", "PCPhase"}, max_expansion=1)

        for expected, val1, val2 in zip(results, tape.operations, tape2.operations):
            qp.assert_equal(expected, val1)
            qp.assert_equal(expected, val2)

    @pytest.mark.parametrize(
        ("quantum_function", "phi_func", "A", "phis", "results"),
        [
            (
                qfunc,
                lst_phis,
                np.array([[0.1, 0.2], [0.3, 0.4]]),
                np.array([0.2, 0.3]),
                [
                    qp.PCPhase(0.2, dim=2, wires=[0]),
                    qp.RX(0.1, wires=[0]),
                    qp.PCPhase(0.3, dim=2, wires=[0]),
                ],
            ),
            (
                qfunc2,
                lst_phis,
                np.array([[0.1, 0.2], [0.3, 0.4]]),
                np.array([0.1, 0.2]),
                [
                    qp.PCPhase(0.1, dim=2, wires=[0]),
                    qp.RZ(0.1, wires=0),
                    qp.PauliX(wires=0),
                    qp.PCPhase(0.2, dim=2, wires=[0]),
                ],
            ),
        ],
    )
    def test_queuing_callables(self, quantum_function, phi_func, A, phis, results):
        """Test that qp.QSVT queues operations correctly when a function is called"""

        with qp.core.queuing.AnnotatedQueue() as tape_queue:
            qp.QSVT(quantum_function(A), phi_func(phis))

        tape = qp.core.qscript.QuantumScript.from_queue(tape_queue)

        [tape], _ = decompose(tape, gate_set={"PCPhase", "X", "RX", "RZ"})
        for idx, val in enumerate(tape.operations):
            assert val.name == results[idx].name
            assert val.parameters == results[idx].parameters


class TestQSVTMatrix:
    """Tests the matrix of qsvt is correct."""

    @pytest.mark.torch
    @pytest.mark.parametrize(
        ("input_matrix", "poly", "wires"),
        [([[0.1, 0.2], [0.3, 0.4]], [0.1, 0, 0.2], [0, 1])],
    )
    def test_ltorch(self, input_matrix, poly, wires):
        """Test that the qsvt function matrix is correct for torch."""
        import torch

        angles = qp.poly_to_angles(poly, "QSVT")
        default_matrix = qp.matrix(
            qp.qsvt(input_matrix, poly, encoding_wires=wires, block_encoding="embedding")
        )

        input_matrix = torch.tensor(input_matrix, dtype=float)
        angles = torch.tensor(angles, dtype=float)

        op = qp.QSVT(
            qp.BlockEncode(input_matrix, wires),
            [qp.PCPhase(phi, 2, wires) for phi in angles],
        )

        assert np.allclose(qp.matrix(op), default_matrix)
        assert qp.math.get_interface(qp.matrix(op)) == "torch"

    @pytest.mark.jax
    @pytest.mark.parametrize(
        ("input_matrix", "poly", "wires"),
        [([[0.1, 0.2], [0.3, 0.4]], [0.1, 0, 0.2], [0, 1])],
    )
    def test_QSVT_jax(self, input_matrix, poly, wires):
        """Test that the qsvt function matrix is correct for jax."""
        import jax.numpy as jnp

        angles = qp.poly_to_angles(poly, "QSVT")
        default_matrix = qp.matrix(
            qp.qsvt(input_matrix, poly, encoding_wires=wires, block_encoding="embedding")
        )

        input_matrix = jnp.array(input_matrix)
        angles = jnp.array(angles)

        op = qp.QSVT(
            qp.BlockEncode(input_matrix, wires),
            [qp.PCPhase(phi, 2, wires) for phi in angles],
        )

        assert np.allclose(qp.matrix(op), default_matrix)
        assert qp.math.get_interface(qp.matrix(op)) == "jax"

    @pytest.mark.jax
    @pytest.mark.parametrize(
        ("input_matrix", "poly", "wires"),
        [([[0.1, 0.2], [0.3, 0.4]], [0.1, 0, 0.2], [0, 1])],
    )
    def test_QSVT_jax_with_identity(self, input_matrix, poly, wires):
        """Test that applying the identity operation before the qsvt function in
        a JIT context does not affect the matrix for jax.

        The main purpose of this test is to ensure that the types of the block
        encoding and projector-controlled phase shift data in a QSVT instance
        are taken into account when inferring the backend of a QuantumScript.
        """
        import jax

        def identity_and_qsvt(angles):
            qp.Identity(wires=wires[0])
            qp.QSVT(
                qp.BlockEncode(input_matrix, wires=wires),
                [
                    qp.PCPhase(angles[i], dim=len(input_matrix), wires=wires)
                    for i in range(len(angles))
                ],
            )

        @jax.jit
        def get_matrix_with_identity(angles):
            return qp.matrix(identity_and_qsvt, wire_order=wires)(angles)

        angles = qp.poly_to_angles(poly, "QSVT")
        matrix = qp.matrix(qp.qsvt(input_matrix, poly, wires, "embedding"))
        matrix_with_identity = get_matrix_with_identity(angles)

        assert np.allclose(matrix, matrix_with_identity)

    def test_QSVT_grad(self):
        """Test that qp.grad results are the same as finite difference results"""
        import jax
        import jax.numpy as jnp

        @qp.qnode(qp.device("default.qubit", wires=2))
        def circuit(A, phis):
            qp.QSVT(
                qp.BlockEncode(A, wires=[0, 1]),
                [qp.PCPhase(phi, 2, wires=[0, 1]) for phi in phis],
            )
            return qp.expval(qp.PauliZ(wires=0))

        with jax.experimental.enable_x64():
            A = jnp.array([[0.1, 0.2], [0.3, 0.4]], dtype=complex)
            phis = jnp.array([0.1, 0.2, 0.3], dtype=float)
            y = circuit(A, phis)

            mat_grad_results, phi_grad_results = qp.grad(circuit, argnums=(0, 1))(A, phis)

            diff = 1e-8

            manual_mat_results = [
                (circuit(A + jnp.array([[diff, 0], [0, 0]]), phis) - y) / diff,
                (circuit(A + jnp.array([[0, diff], [0, 0]]), phis) - y) / diff,
                (circuit(A + jnp.array([[0, 0], [diff, 0]]), phis) - y) / diff,
                (circuit(A + jnp.array([[0, 0], [0, diff]]), phis) - y) / diff,
            ]

            for idx, result in enumerate(manual_mat_results):
                assert np.isclose(result, np.real(mat_grad_results.flatten()[idx]), atol=1e-6)

            manual_phi_results = [
                (circuit(A, phis + jnp.array([diff, 0, 0])) - y) / diff,
                (circuit(A, phis + jnp.array([0, diff, 0])) - y) / diff,
                (circuit(A, phis + jnp.array([0, 0, diff])) - y) / diff,
            ]

            for idx, result in enumerate(manual_phi_results):
                assert np.isclose(result, np.real(phi_grad_results[idx]), atol=1e-6)


phase_angle_data = (
    (
        [0, 0, 0],
        [3 * np.pi / 4, np.pi / 2, -np.pi / 4],
    ),
    (
        [1.0, 2.0, 3.0, 4.0],
        [1.0 + 3 * np.pi / 4, 2.0 + np.pi / 2, 3.0 + np.pi / 2, 4.0 - np.pi / 4],
    ),
)


class Testqsvt:
    """Test the qp.qsvt function."""

    @pytest.mark.parametrize(
        ("A", "poly", "block_encoding", "encoding_wires"),
        [
            (
                [[0.1, 0.2], [0.2, -0.4]],
                [0.2, 0, 0.3],
                "fable",
                [0, 1, 2],
            ),
            (
                [[0.1, 0.2], [0.2, -0.4]],
                [0.2, 0, 0.3],
                "embedding",
                [0, 1],
            ),
            (
                [[-0.1, 0, 0, 0.1], [0, 0.2, 0, 0], [0, 0, -0.2, -0.2], [0.1, 0, -0.2, -0.1]],
                [0.2, 0, 0.3],
                "embedding",
                [0, 1, 2],
            ),
            (
                [[-0.1, 0, 0, 0.1], [0, 0.2, 0, 0], [0, 0, -0.2, -0.2], [0.1, 0, -0.2, -0.1]],
                [0.2, 0, 0.3],
                "fable",
                [0, 1, 2, 3, 4],
            ),
            (
                0.3,
                [0.2, 0, 0.3],
                "embedding",
                [0],
            ),
        ],
    )
    def test_matrix_input(self, A, poly, encoding_wires, block_encoding):
        """Test that qp.qsvt produces the correct output when A is a matrix."""
        dev = qp.device("default.qubit", wires=encoding_wires)

        @qp.qnode(dev)
        def circuit():
            qp.qsvt(A, poly, encoding_wires, block_encoding)
            return qp.state()

        A_matrix = qp.math.atleast_2d(A)
        # Calculation of the polynomial transformation on the input matrix
        expected = sum(coef * matrix_power(A_matrix, i) for i, coef in enumerate(poly))

        assert np.allclose(qp.matrix(circuit)()[: len(A_matrix), : len(A_matrix)].real, expected)

    @pytest.mark.parametrize(
        ("A", "poly", "block_encoding", "encoding_wires"),
        [
            (
                qp.Z(1) + qp.X(1),
                [0.2, 0, 0.3],
                "prepselprep",
                [0],
            ),
            (
                qp.Z(2) + qp.X(2) - 0.2 * qp.X(3) @ qp.Z(2),
                [0, -0.2, 0, 0.5],
                "prepselprep",
                [0, 1],
            ),
            (
                qp.Z(1) + qp.X(1),
                [0.2, 0, 0.3],
                "qubitization",
                [0],
            ),
            (
                qp.Z(2) + qp.X(2) - 0.2 * qp.X(3) @ qp.Z(2),
                [0, -0.2, 0, 0.5],
                "qubitization",
                [0, 1],
            ),
        ],
    )
    def test_ham_input(self, A, poly, encoding_wires, block_encoding):
        """Test that qp.qsvt produces the correct output when A is a hamiltonian."""

        coeffs = A.terms()[0]
        coeffs /= np.linalg.norm(coeffs, 1)

        A = qp.dot(coeffs, A.terms()[1])
        A_matrix = qp.matrix(A)
        dev = qp.device("default.qubit", wires=encoding_wires + A.wires)

        @qp.qnode(dev)
        def circuit():
            qp.qsvt(A, poly, encoding_wires, block_encoding)
            return qp.state()

        # Calculation of the polynomial transformation on the input matrix
        expected = sum(coef * matrix_power(A_matrix, i) for i, coef in enumerate(poly))

        assert np.allclose(qp.matrix(circuit)()[: len(A_matrix), : len(A_matrix)].real, expected)

    @pytest.mark.parametrize(
        ("A", "poly", "block_encoding", "encoding_wires", "msg_match"),
        [
            (
                [[0.1, 0], [0, -0.1]],
                [0.3, 0, 0.4],
                "prepselprep",
                [0, 1],
                "block_encoding should take",
            ),
            (
                [[1, 0], [0, 1]],
                [0.3, 0, 0.4],
                "fable",
                [0, 1],
                "The subnormalization factor should be lower than 1",
            ),
            (qp.Z(0) - qp.X(0), [0.3, 0, 0.4], "fable", [1], "block_encoding should take"),
            (qp.Z(0) - qp.X(0), [0.3, 0, 0.4], "prepselprep", [0], "Control wires in"),
        ],
    )
    def test_raise_error(self, A, poly, block_encoding, encoding_wires, msg_match):
        """Test that proper errors are raised"""

        with pytest.raises(ValueError, match=msg_match):
            qp.qsvt(A, poly, encoding_wires=encoding_wires, block_encoding=block_encoding)

    @pytest.mark.torch
    def test_qsvt_torch(self):
        """Test that the qsvt function generates the correct matrix with torch."""
        import torch

        poly = [-0.1, 0, 0.2, 0, 0.5]
        A = [[-0.1, 0, 0, 0.1], [0, 0.2, 0, 0], [0, 0, -0.2, -0.2], [0.1, 0, -0.2, -0.1]]

        default_op = qp.qsvt(A, poly, [0, 1, 2], "embedding")
        default_matrix = torch.tensor(qp.matrix(default_op))

        torch_op = qp.qsvt(torch.tensor(A), torch.tensor(poly), [0, 1, 2], "embedding")
        torch_matrix = qp.matrix(torch_op)

        assert qp.math.allclose(default_matrix, torch_matrix, atol=1e-6)
        assert qp.math.get_interface(torch_matrix) == "torch"

    @pytest.mark.jax
    def test_qsvt_jax(self):
        """Test that the qsvt function generates the correct matrix with jax."""
        import jax.numpy as jnp

        poly = [-0.1, 0, 0.2, 0, 0.5]
        A = [[-0.1, 0, 0, 0.1], [0, 0.2, 0, 0], [0, 0, -0.2, -0.2], [0.1, 0, -0.2, -0.1]]

        default_op = qp.qsvt(A, poly, [0, 1, 2], "embedding")
        default_matrix = jnp.array(qp.matrix(default_op))

        jax_op = qp.qsvt(jnp.array(A), jnp.array(poly), [0, 1, 2], "embedding")
        jax_matrix = qp.matrix(jax_op)

        assert qp.math.allclose(default_matrix, jax_matrix, atol=1e-6)
        assert qp.math.get_interface(jax_matrix) == "jax"

    @pytest.mark.jax
    def test_qsvt_grad(self):
        """Test that the qsvt function generates the correct output with qp.grad and jax.grad."""
        import jax
        import jax.numpy as jnp

        poly = [-0.1, 0, 0.2, 0, 0.5]
        A = [[-0.1, 0, 0, 0.1], [0, 0.2, 0, 0], [0, 0, -0.2, -0.2], [0.1, 0, -0.2, -0.1]]

        dev = qp.device("default.qubit")

        @qp.qnode(dev)
        def circuit(A):
            qp.qsvt(A, poly, [0, 1, 2], "embedding")
            return qp.expval(qp.Z(0) @ qp.Z(1))

        A = jnp.array(A)
        assert np.allclose(qp.grad(circuit)(A), jax.grad(circuit)(A))
        assert not np.allclose(qp.grad(circuit)(A), 0.0)

    @pytest.mark.jax
    def test_qsvt_jit(self):
        """
        Test that the qsvt function works with jax.jit.
        Note that the traceable argument is A.
        """

        import jax
        import jax.numpy as jnp

        poly = [-0.1, 0, 0.2, 0, 0.5]
        A = [[-0.1, 0, 0, 0.1], [0, 0.2, 0, 0], [0, 0, -0.2, -0.2], [0.1, 0, -0.2, -0.1]]

        dev = qp.device("default.qubit")

        @qp.qnode(dev)
        def circuit(A):
            qp.qsvt(A, poly, [0, 1, 2], "embedding")
            return qp.expval(qp.Z(0) @ qp.Z(1))

        not_jitted_output = circuit(jnp.array(A))

        jitted_circuit = jax.jit(circuit)
        jitted_output = jitted_circuit(jnp.array(A))
        assert jnp.allclose(not_jitted_output, jitted_output)


class TestRootFindingSolver:
    @pytest.mark.parametrize(
        "P",
        [
            ([0.1, 0, 0.3, 0, -0.1]),
            ([0, 0.2, 0, 0.3]),
            ([-0.4, 0, 0.4, 0, -0.1, 0, 0.1]),
            random_poly_on_circle(1000, 0.5),
        ],
    )
    def test_complementary_polynomial(self, P):
        """Checks that |P(z)|^2 + |Q(z)|^2 = 1 in the unit circle"""

        Q = _complementary_poly(P)  # Calculate complementary polynomial Q

        # Define points on the unit circle
        theta_vals = np.linspace(0, 2 * np.pi, 100)
        unit_circle_points = np.exp(1j * theta_vals)

        for z in unit_circle_points:
            P_val = np.polyval(P, z)
            P_magnitude_squared = np.abs(P_val) ** 2

            Q_val = np.polyval(Q, z)
            Q_magnitude_squared = np.abs(Q_val) ** 2

            assert np.isclose(P_magnitude_squared + Q_magnitude_squared, 1, atol=1e-7)

    @pytest.mark.parametrize(
        ("poly", "atol"),
        [
            (random_poly_on_circle(1000, 0.999), 1e-10),
            # |P| = 1 somewhere on the unit circle
            (random_poly_on_circle(20, 1.0), 1e-8),
            # |P| = 1 everywhere on the unit circle
            ([0, 1], 1e-8),
            # |P| = 1 up to rounding errors: Jacobi-Anger expansion of exp(20i cos(x)), times exp(50ix)
            ((1 - 1e-14) * 1j ** np.arange(-50, 51) * jv(np.arange(-50, 51), 20), 1e-8),
            # the same for exp(142i cos(x)), where |P| is close to 1 everywhere and the degree is high
            ((1 - 1e-11) * 1j ** np.arange(-209, 210) * jv(np.arange(-209, 210), 142), 1e-7),
            # vanishing constant coefficient
            ([0, 0.5, 0.2], 1e-10),
        ],
    )
    def test_correctness_GQSP_angles(self, poly, atol):
        """Test that the GQSP angles encode the polynomial on the unit circle."""
        angles = qp.poly_to_angles(poly, "GQSP")
        for x in [0.0, 0.7, np.pi / 2, 4.0]:
            op = qp.GQSP(qp.PhaseShift(x, wires=1), angles, control=0)
            output = qp.matrix(op, wire_order=[0, 1])[1, 1]
            assert np.isclose(output, np.polyval(poly[::-1], np.exp(1j * x)), rtol=0, atol=atol)

    def test_GQSP_error_too_large_on_circle(self):
        """Test that an error is raised if |P| > 1 on the unit circle but not at -1, 0, 1."""
        with pytest.raises(ValueError, match=r"reaches \|P\(z\)\| = 1.2 > 1"):
            qp.poly_to_angles([0.6, 0, -0.6], "GQSP")

    def test_GQSP_error_inaccurate_angles(self):
        """Test that an error is raised instead of returning inaccurate angles."""
        with pytest.raises(ValueError, match="could not be computed accurately"):
            qp.poly_to_angles(random_poly_on_circle(100, 1 + 9e-5), "GQSP")

    def test_QSP_error_root_finding_not_applicable(self):
        """Test that an error is raised if |F(x)| <= 1 on [-1, 1], but the polynomial P(z) of the
        root-finding solver exceeds 1 on the unit circle. The iterative solver still applies."""
        poly = np.polynomial.chebyshev.cheb2poly([0.42, 0, 0.63, 0, -0.42])
        with pytest.raises(ValueError, match="use angle_solver='iterative'"):
            qp.poly_to_angles(poly, "QSP")
        assert len(qp.poly_to_angles(poly, "QSP", angle_solver="iterative")) == 5

    @pytest.mark.parametrize(
        "angles",
        [
            (generate_polynomial_coeffs(4, None)),
            (generate_polynomial_coeffs(5, None)),
            (generate_polynomial_coeffs(6, None)),
        ],
    )
    def test_transform_angles(self, angles):
        """Test the transform_angles function"""

        new_angles = qp.transform_angles(angles, "QSP", "QSVT")
        assert np.allclose(angles, qp.transform_angles(new_angles, "QSVT", "QSP"))

        new_angles = qp.transform_angles(angles, "QSVT", "QSP")
        assert np.allclose(angles, qp.transform_angles(new_angles, "QSP", "QSVT"))

        with pytest.raises(AssertionError, match="Invalid conversion"):
            _ = qp.transform_angles(angles, "QFT", "QSVT")

    @pytest.mark.parametrize(
        "poly",
        [
            (generate_polynomial_coeffs(4, 0)),
            (generate_polynomial_coeffs(3, 1)),
            (generate_polynomial_coeffs(11, 1)),
            (generate_polynomial_coeffs(100, 0)),
        ],
    )
    @pytest.mark.parametrize(
        "angle_solver",
        [
            ("root-finding"),
            ("iterative"),
        ],
    )
    def test_correctness_QSP_angles_finding(self, poly, angle_solver):
        """Tests that angles generate desired poly"""

        angles = qp.poly_to_angles(list(poly), "QSP", angle_solver=angle_solver)
        rng = np.random.default_rng(123)
        x = rng.uniform(low=-1.0, high=1.0)

        @qp.qnode(qp.device("default.qubit"))
        def circuit_qsp():
            qp.RX(2 * angles[0], wires=0)
            for angle in angles[1:]:
                qp.RZ(-2 * np.arccos(x), wires=0)
                qp.RX(2 * angle, wires=0)

            return qp.state()

        output = qp.matrix(circuit_qsp, wire_order=[0])()[0, 0]
        expected = sum(coef * (x**i) for i, coef in enumerate(poly))
        assert np.isclose(output.real, expected.real)

    @pytest.mark.jax
    @pytest.mark.parametrize(
        "poly",
        [
            (generate_polynomial_coeffs(4, 0)),
            (generate_polynomial_coeffs(3, 1)),
            (generate_polynomial_coeffs(6, 0)),
            (generate_polynomial_coeffs(100, 0)),
        ],
    )
    @pytest.mark.parametrize(
        "angle_solver",
        [
            ("root-finding"),
            ("iterative"),
        ],
    )
    def test_correctness_QSP_angles_finding_with_jax(self, poly, angle_solver):
        """Tests that angles generate desired poly"""

        angles = qp.poly_to_angles(list(poly), "QSP", angle_solver=angle_solver)
        rng = np.random.default_rng(123)
        x = rng.uniform(low=-1.0, high=1.0)

        @qp.qnode(qp.device("default.qubit"))
        def circuit_qsp():
            qp.RX(2 * angles[0], wires=0)
            for angle in angles[1:]:
                qp.RZ(-2 * np.arccos(x), wires=0)
                qp.RX(2 * angle, wires=0)

            return qp.state()

        output = qp.matrix(circuit_qsp, wire_order=[0])()[0, 0]
        expected = sum(coef * (x**i) for i, coef in enumerate(poly))
        assert np.isclose(output.real, expected.real)

    @pytest.mark.parametrize(
        "poly",
        [
            (generate_polynomial_coeffs(4, 0)),
            (generate_polynomial_coeffs(3, 1)),
            (generate_polynomial_coeffs(6, 0)),
            (generate_polynomial_coeffs(100, 0)),
        ],
    )
    @pytest.mark.parametrize(
        "angle_solver",
        [
            ("root-finding"),
            ("iterative"),
        ],
    )
    def test_correctness_QSVT_angles(self, poly, angle_solver):
        """Tests that angles generate desired poly"""

        angles = qp.poly_to_angles(list(poly), "QSVT", angle_solver=angle_solver)
        rng = np.random.default_rng(123)
        x = rng.uniform(low=-1.0, high=1.0)

        block_encoding = qp.RX(-2 * np.arccos(x), wires=0)
        projectors = [qp.PCPhase(angle, dim=1, wires=0) for angle in angles]

        @qp.qnode(qp.device("default.qubit"))
        def circuit_qsvt():
            qp.QSVT(block_encoding, projectors)
            return qp.state()

        output = qp.matrix(circuit_qsvt, wire_order=[0])()[0, 0]
        expected = sum(coef * (x**i) for i, coef in enumerate(poly))
        assert qp.math.isclose(output.real, expected.real)

    @pytest.mark.parametrize(
        ("poly", "routine", "angle_solver", "msg_match"),
        [
            (
                [0.0, 0.1, 0.2],
                "QSVT",
                "root-finding",
                "The polynomial has no definite parity",
            ),
            (
                [0, 0.1j, 0, 0.3, 0, 0.2, 0.0],
                "QSVT",
                "root-finding",
                "Array must not have an imaginary part",
            ),
            (
                [0, 0.1, 0, 0.3, 0, 0.2],
                "QFT",
                "root-finding",
                "Invalid routine",
            ),
            (
                [0, 0.1, 0, 0.3, 0, 0.2],
                "QSVT",
                "Pitagoras",
                "Invalid angle solver",
            ),
            (
                [0, 0.1, 0, 0.3, 0, 0.2],
                "QSP",
                "Pitagoras",
                "Invalid angle solver",
            ),
            (
                [0, 2, 0, 0.3, 0, 0.2],
                "QSP",
                "root-finding",
                "The polynomial must satisfy that |P(x)| ≤ 1",
            ),
            (
                [1],
                "QSP",
                "root-finding",
                "The polynomial must have at least degree 1",
            ),
        ],
    )
    def test_raise_error(self, poly, routine, angle_solver, msg_match):
        """Test that proper errors are raised"""

        with pytest.raises((AssertionError, ValueError), match=msg_match):
            _ = qp.poly_to_angles(poly, routine, angle_solver)


class TestIterativeSolver:
    @pytest.mark.parametrize(
        "polynomial_coeffs_in_cheby_basis",
        [
            (generate_polynomial_coeffs(10, 0)),
            (generate_polynomial_coeffs(7, 1)),
            (generate_polynomial_coeffs(12, 0)),
        ],
    )
    def test_qsp_on_poly_with_parity(self, polynomial_coeffs_in_cheby_basis):
        """Test that _qsp_optimization returns correct angles"""
        degree = len(polynomial_coeffs_in_cheby_basis) - 1
        parity = degree % 2
        if parity:
            target_polynomial_coeffs = polynomial_coeffs_in_cheby_basis[1::2]
        else:
            target_polynomial_coeffs = polynomial_coeffs_in_cheby_basis[0::2]
        phis, cost_func = _qsp_optimization_scipy(degree, target_polynomial_coeffs)

        rng = np.random.default_rng(123)
        x_point = rng.uniform(size=1, low=-1.0, high=1.0)

        x_point = x_point.item()
        # Theorem 4: |\alpha_i-\beta_i|\leq 2\sqrt(cost_func) https://arxiv.org/pdf/2002.11649
        # which \implies |target_poly(x)-approx_poly(x)|\leq 2\sqrt(cost_func) \sum_i |T_i(x)|
        tolerance = (
            np.sum(
                np.array(
                    [
                        2 * np.sqrt(cost_func) * abs(_cheby_pol(degree=2 * i, x=x_point))
                        for i in range(len(target_polynomial_coeffs))
                    ]
                )
            )
            if not parity
            else np.sum(
                np.array(
                    [
                        2 * np.sqrt(cost_func) * abs(_cheby_pol(degree=2 * i + 1, x=x_point))
                        for i in range(len(target_polynomial_coeffs))
                    ]
                )
            )
        )

        assert qp.math.isclose(
            _qsp_iterate_broadcast(phis, x_point),
            _poly_func_scipy(coeffs=target_polynomial_coeffs, parity=parity, x=x_point),
            atol=tolerance,
        )

    @pytest.mark.parametrize(
        "x, degree",
        [
            (0.27885, 4),
            (0.4831, 32),
            (-0.5535, 13),
            (-0.79500, 11),
        ],
    )
    def test_cheby_pol(self, x, degree):
        """Test internal function _cheby_pol"""
        coeffs = [0.0] * (degree) + [1.0]
        assert np.isclose(_cheby_pol(x, degree), Chebyshev(coeffs)(x))

    @pytest.mark.parametrize(
        "coeffs, parity, x",
        [
            (generate_polynomial_coeffs(100, 0), 0, 0.1),
            (generate_polynomial_coeffs(7, 1), 1, 0.2),
            (generate_polynomial_coeffs(12, 0), 0, 0.3),
        ],
    )
    def test_poly_func_scipy(self, coeffs, parity, x):
        """Test internal function _poly_func_scipy"""
        val = _poly_func_scipy(coeffs=coeffs[parity::2], parity=parity, x=x)
        ref = Chebyshev(coeffs)(x)
        assert np.isclose(val, ref)

    @pytest.mark.parametrize("angle", list([0.1, 0.2, 0.3, 0.4]))
    def test_z_rotation_scipy(self, angle):
        """Test internal function _z_rotation"""
        assert np.allclose(_z_rotation(angle), qp.RZ.compute_matrix(-2 * angle))

    @pytest.mark.parametrize("phi", [0.1, 0.2, 0.3, 0.4])
    def test_qsp_iterate_scipy(self, phi):
        """Test internal function _qsp_iterate"""
        mtx = _qsp_iterate(0.0, phi)
        ref = qp.RX.compute_matrix(-2 * np.arccos(phi))
        assert np.allclose(mtx, ref)

    @pytest.mark.parametrize(
        "x",
        list([0.1, 0.2, 0.3, 0.4]),
    )
    @pytest.mark.parametrize("degree", range(2, 6))
    def test_qsp_iterate_broadcast_scipy(self, x, degree):
        """Test internal function _qsp_iterate_broadcast"""
        phis = np.array([np.pi / 4] + [0.0] * (degree - 1) + [-np.pi / 4])
        qsp_be = _qsp_iterate_broadcast(phis, x)
        ref = qp.RX.compute_matrix(-2 * (degree) * np.arccos(x))[0, 0]
        assert np.isclose(qsp_be, ref)

    @pytest.mark.parametrize("x", [0.1, 0.2, 0.3, 0.4])
    def test_W_of_x_scipy(self, x):
        """Test internal function _W_of_x"""
        mtx = _W_of_x(x)
        ref = qp.RX.compute_matrix(-2 * np.arccos(x))
        assert np.allclose(mtx, ref)

    def test_immutable_input(self):
        """Test `poly_to_angles` does not modify the input"""

        poly = [0, 1.0, 0, -1 / 2, 0, 1 / 3, 0]
        poly_copy = poly.copy()
        qp.poly_to_angles(poly, "QSVT")

        assert len(poly) == len(poly_copy)
        assert np.allclose(poly, poly_copy)

    def test_interface_numpy(self):
        """Test `poly_to_angles` works with numpy"""

        poly = [0, 1.0, 0, -1 / 2, 0, 1 / 3, 0]
        angles = qp.poly_to_angles(poly, "QSVT")

        poly_numpy = np.array(poly)
        angles_numpy = qp.poly_to_angles(poly_numpy, "QSVT")

        assert qp.math.allclose(angles, angles_numpy)

    @pytest.mark.jax
    def test_interface_jax(self):
        """Test `poly_to_angles` works with jax"""

        import jax

        poly = [0, 1.0, 0, -1 / 2, 0, 1 / 3, 0]
        angles = qp.poly_to_angles(poly, "QSVT")

        poly_jax = jax.numpy.array(poly)
        angles_jax = qp.poly_to_angles(poly_jax, "QSVT")

        assert qp.math.allclose(angles, angles_jax)

    @pytest.mark.torch
    def test_interface_torch(self):
        """Test `poly_to_angles` works with torch"""

        import torch

        poly = [0, 1.0, 0, -1 / 2, 0, 1 / 3, 0]
        angles = qp.poly_to_angles(poly, "QSVT")

        poly_torch = torch.tensor(poly)
        angles_torch = qp.poly_to_angles(poly_torch, "QSVT")

        assert qp.math.allclose(angles, angles_torch)
