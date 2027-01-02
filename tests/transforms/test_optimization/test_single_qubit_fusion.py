# Copyright 2018-2021 Xanadu Quantum Technologies Inc.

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
Unit tests for the optimization transform ``single_qubit_fusion``.
"""

import numpy as np
import pytest
from utils import check_matrix_equivalence, compare_operation_lists

import pennylane2 as qp
from pennylane2.transforms.optimization import single_qubit_fusion
from pennylane2.wires import Wires


class TestSingleQubitFusion:
    """Test that sequences of any single-qubit rotations are fully fused."""

    def test_single_qubit_full_fusion(self):
        """Test that a sequence of single-qubit gates all fuse."""

        def qfunc():
            qp.RZ(0.3, wires=0)
            qp.Hadamard(wires=0)
            qp.Rot(0.1, 0.2, 0.3, wires=0)
            qp.RX(0.1, wires=0)
            qp.SX(wires=0)
            qp.T(wires=0)
            qp.PauliX(wires=0)

        transformed_qfunc = single_qubit_fusion(qfunc)

        # Compare matrices
        matrix_expected = qp.matrix(qfunc, [0])()
        matrix_obtained = qp.matrix(transformed_qfunc, [0])()
        assert qp.math.allclose(matrix_obtained, matrix_expected)

    def test_single_qubit_full_fusion_qnode(self):
        """Test that a sequence of single-qubit gates all fuse."""

        @qp.qnode(device=dev)
        def circuit():
            qp.RZ(0.3, wires=0)
            qp.Hadamard(wires=0)
            qp.Rot(0.1, 0.2, 0.3, wires=0)
            qp.RX(0.1, wires=0)
            qp.SX(wires=0)
            qp.T(wires=0)
            qp.PauliX(wires=0)
            return qp.expval(qp.PauliZ(0))

        # Compare matrices
        matrix_expected = qp.matrix(circuit)()
        optimized_qnode = single_qubit_fusion(circuit)
        optimized_qnode()
        matrix_obtained = qp.matrix(optimized_qnode)()
        assert qp.math.allclose(matrix_obtained, matrix_expected)

    @pytest.mark.parametrize("x", [[0.1, 0.4], [-0.3, -1.4, 0.8], [0.0, np.pi, 0.0]])
    @pytest.mark.parametrize(
        "gates",
        [
            lambda x: [qp.RX(x, 0), qp.X(0), qp.X(0)],
            lambda x: [qp.X(0), qp.RX(x, 0), qp.Hadamard(0)],
            lambda x: [qp.RZ(x, 0), qp.RZ(0.3, 0), qp.RY(x, 0)],
            lambda x: [qp.PhaseShift(x, 0), qp.RX(x, 0)],
        ],
    )
    def test_single_qubit_fusion_broadcasting(self, gates, x):
        """Test that gates with broadcasted parameters are fused correctly."""
        x = np.array(x)
        tape = qp.tape.QuantumScript(gates(x))
        [fused_tape], _ = single_qubit_fusion(tape)

        assert sum(op.name == "Rot" for op in fused_tape.operations) == 1
        assert qp.math.allclose(
            qp.matrix(fused_tape, wire_order=[0]), qp.matrix(tape, wire_order=[0])
        )

    def test_single_qubit_fusion_no_gates_after(self):
        """Test that gates with nothing after are applied without modification."""

        def qfunc():
            qp.RZ(0.1, wires=0)
            qp.Hadamard(wires=1)

        transformed_qfunc = single_qubit_fusion(qfunc)
        transformed_ops = qp.tape.make_qscript(transformed_qfunc)().operations

        names_expected = ["RZ", "Hadamard", "GlobalPhase"]
        wires_expected = [Wires(0), Wires(1), Wires([])]
        compare_operation_lists(transformed_ops, names_expected, wires_expected)

    def test_single_qubit_cancelled_fusion(self):
        """Test if a sequence of single-qubit gates that all cancel yields no operations."""

        def qfunc():
            qp.RZ(0.1, wires=0)
            qp.RX(0.2, wires=0)
            qp.RX(-0.2, wires=0)
            qp.RZ(-0.1, wires=0)

        transformed_qfunc = single_qubit_fusion(qfunc, atol=1e-7)
        transformed_ops = qp.tape.make_qscript(transformed_qfunc)().operations
        assert len(transformed_ops) == 0

    def test_single_qubit_fusion_not_implemented(self):
        """Test that fusion is correctly skipped for multi-qubit gates."""

        def qfunc():
            qp.RZ(0.1, wires=0)
            qp.Hadamard(wires=0)
            # No rotation angles specified for PauliRot
            qp.PauliRot(0.2, "XY", wires=[0, 1])
            qp.RZ(0.1, wires=0)
            qp.Hadamard(wires=0)

        transformed_qfunc = single_qubit_fusion(qfunc)
        transformed_ops = qp.tape.make_qscript(transformed_qfunc)().operations

        names_expected = ["Rot", "PauliRot", "Rot", "GlobalPhase"]
        wires_expected = [Wires(0), Wires([0, 1]), Wires([0]), Wires([])]
        compare_operation_lists(transformed_ops, names_expected, wires_expected)

    @pytest.mark.parametrize(
        "op",
        [
            qp.StatePrep([1.0, 0.0], wires=0),
            qp.BasisState([0], wires=0),
            qp.QubitDensityMatrix([[1.0, 0.0], [0.0, 0.0]], wires=0),
            qp.AmplitudeDamping(0.1, wires=0),
            qp.DepolarizingChannel(0.1, wires=0),
        ],
    )
    @pytest.mark.parametrize("gates_before", [False, True])
    def test_single_qubit_fusion_preserves_matrix_undefined_ops(self, op, gates_before):
        """Operations without matrices are preserved and stop fusion on their wire."""
        before = [qp.RX(0.1, wires=0), qp.RX(0.2, wires=0)] if gates_before else []
        after = [qp.RX(0.3, wires=0), qp.RX(0.4, wires=0)]
        tape = qp.tape.QuantumScript(before + [op] + after)

        [transformed], _ = single_qubit_fusion(tape)

        assert len(transformed.operations) == len(before) // 2 + 2
        assert transformed.operations[int(gates_before)] is op
        assert isinstance(transformed.operations[-1], qp.Rot)
        assert qp.math.allclose(
            qp.matrix(transformed.operations[-1]), qp.matrix(qp.tape.QuantumScript(after))
        )
        if gates_before:
            assert isinstance(transformed.operations[0], qp.Rot)
            assert qp.math.allclose(
                qp.matrix(transformed.operations[0]), qp.matrix(qp.tape.QuantumScript(before))
            )

    def test_single_qubit_fusion_exclude_gates(self):
        """Test that fusion is correctly skipped for gates explicitly on an
        exclusion list."""

        def qfunc():
            # Excluded gate at the start
            qp.RZ(0.1, wires=0)
            qp.Hadamard(wires=0)
            qp.PauliX(wires=0)
            qp.RZ(0.1, wires=1)
            qp.CNOT(wires=[0, 1])
            qp.Hadamard(wires=0)
            # Excluded gate after another gate
            qp.RZ(0.1, wires=0)
            qp.PauliX(wires=1)
            qp.PauliZ(wires=1)
            # Excluded gate after multiple others
            qp.RZ(0.2, wires=1)

        transformed_qfunc = single_qubit_fusion(qfunc, exclude_gates=["RZ"])
        transformed_ops = qp.tape.make_qscript(transformed_qfunc)().operations

        names_expected = ["RZ", "Rot", "RZ", "CNOT", "Hadamard", "RZ", "Rot", "RZ", "GlobalPhase"]
        wires_expected = (
            [Wires(0)] * 2
            + [Wires(1)]
            + [Wires([0, 1])]
            + [Wires(0)] * 2
            + [Wires(1)] * 2
            + [Wires([])]
        )
        compare_operation_lists(transformed_ops, names_expected, wires_expected)

        # Compare matrices
        matrix_expected = qp.matrix(qfunc, [0, 1])()

        matrix_obtained = qp.matrix(transformed_qfunc, [0, 1])()
        assert check_matrix_equivalence(matrix_expected, matrix_obtained)

    def test_single_qubit_fusion_multiple_qubits(self):
        """Test that all sequences of single-qubit gates across multiple qubits fuse properly."""

        def qfunc():
            qp.RZ(0.3, wires=4)
            qp.RY(0.5, wires=4)
            qp.Rot(0.1, 0.2, 0.3, wires=5)
            qp.RX(0.1, wires=4)
            qp.CNOT(wires=[5, 4])
            qp.SX(wires=5)
            qp.S(wires=5)
            qp.PhaseShift(0.3, wires=5)

        transformed_qfunc = single_qubit_fusion(qfunc)
        transformed_ops = qp.tape.make_qscript(transformed_qfunc)().operations

        names_expected = ["Rot", "Rot", "CNOT", "Rot", "GlobalPhase"]
        wires_expected = [Wires(4), Wires(5), Wires([5, 4]), Wires(5), Wires([])]
        compare_operation_lists(transformed_ops, names_expected, wires_expected)

        # Check matrix representation
        matrix_expected = qp.matrix(qfunc, [4, 5])()

        matrix_obtained = qp.matrix(transformed_qfunc, [4, 5])()

        assert check_matrix_equivalence(matrix_expected, matrix_obtained)


# Example QNode and device for interface testing
dev = qp.device("default.qubit", wires=3)


# Test each of single-qubit, two-qubit, and Rot gates
def qfunc_all_ops(theta):
    qp.Hadamard(wires=0)
    qp.RZ(theta[0], wires=0)
    qp.PauliY(wires=1)
    qp.RZ(theta[1], wires=0)
    qp.CNOT(wires=[1, 2])
    qp.CRY(theta[2], wires=[1, 2])
    qp.PauliZ(wires=0)
    qp.CRY(theta[3], wires=[1, 2])
    qp.Rot(theta[0], theta[1], theta[2], wires=1)
    qp.Rot(theta[2], theta[3], theta[0], wires=1)
    return qp.expval(qp.PauliX(0) @ qp.PauliX(2))


transformed_qfunc_all_ops = single_qubit_fusion(qfunc_all_ops)

expected_op_list = ["Rot", "Rot", "CNOT", "CRY", "CRY", "Rot", "GlobalPhase"]
expected_wires_list = [
    Wires(0),
    Wires(1),
    Wires([1, 2]),
    Wires([1, 2]),
    Wires([1, 2]),
    Wires(1),
    Wires([]),
]


class TestSingleQubitFusionInterfaces:
    """Test that rotation merging works in all interfaces."""

    @pytest.mark.torch
    def test_single_qubit_fusion_broadcasting_torch(self):
        """Test the result and gradient of a broadcasted QNode in torch interface."""
        import torch

        @qp.qnode(dev)
        def circuit(x):
            qp.RX(x, wires=0)
            qp.Hadamard(wires=0)
            qp.RZ(x, wires=0)
            qp.RX(0.3, wires=0)
            return qp.expval(qp.PauliZ(0))

        original_input = torch.tensor([0.1, 0.7, 1.2], requires_grad=True)
        transformed_input = torch.tensor([0.1, 0.7, 1.2], requires_grad=True)

        original_result = circuit(original_input)
        transformed_result = single_qubit_fusion(circuit)(transformed_input)
        assert qp.math.allclose(original_result, transformed_result)

        original_result.sum().backward()
        transformed_result.sum().backward()
        assert qp.math.allclose(original_input.grad, transformed_input.grad)

    @pytest.mark.jax
    @pytest.mark.parametrize("use_jit", [False, True])
    def test_single_qubit_fusion_broadcasting_jax(self, use_jit):
        """Test the result of a broadcasted QNode in JAX interface, with and without jit."""
        import jax

        @qp.qnode(dev)
        def circuit(x):
            qp.RX(x, wires=0)
            qp.Hadamard(wires=0)
            qp.RZ(x, wires=0)
            qp.RX(0.3, wires=0)
            return qp.expval(qp.PauliZ(0))

        x = jax.numpy.array([0.1, 0.7, 1.2])
        transformed_circuit = single_qubit_fusion(circuit)
        if use_jit:
            transformed_circuit = jax.jit(transformed_circuit)
        assert qp.math.allclose(circuit(x), transformed_circuit(x))

    @pytest.mark.torch
    def test_single_qubit_fusion_torch(self):
        """Test QNode and gradient in torch interface."""
        import torch

        original_qnode = qp.QNode(qfunc_all_ops, dev)
        transformed_qnode = qp.QNode(transformed_qfunc_all_ops, dev)

        original_input = torch.tensor([0.1, 0.2, 0.3, 0.4], requires_grad=True)
        transformed_input = torch.tensor([0.1, 0.2, 0.3, 0.4], requires_grad=True)

        original_result = original_qnode(original_input)
        transformed_result = transformed_qnode(transformed_input)

        # Check that the numerical output is the same
        assert qp.math.allclose(original_result, transformed_result.detach().numpy())

        # Check that the gradient is the same
        original_result.backward()
        transformed_result.backward()

        assert qp.math.allclose(original_input.grad, transformed_input.grad)

        # Check operation list
        tape = qp.workflow.construct_tape(transformed_qnode)(transformed_input)
        compare_operation_lists(tape.operations, expected_op_list, expected_wires_list)

    @pytest.mark.jax
    def test_single_qubit_fusion_jax(self):
        """Test QNode and gradient in JAX interface."""
        import jax
        from jax import numpy as jnp

        original_qnode = qp.QNode(qfunc_all_ops, dev)
        transformed_qnode = qp.QNode(transformed_qfunc_all_ops, dev)

        input = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float64)

        # Check that the numerical output is the same
        assert qp.math.allclose(original_qnode(input), transformed_qnode(input))

        # Check that the gradient is the same
        assert qp.math.allclose(jax.grad(original_qnode)(input), jax.grad(transformed_qnode)(input))

        # Check operation list
        tape = qp.workflow.construct_tape(transformed_qnode)(input)
        compare_operation_lists(tape.operations, expected_op_list, expected_wires_list)

    @pytest.mark.jax
    def test_single_qubit_fusion_jax_jit(self):
        """Test QNode and gradient in JAX interface with JIT."""
        import jax
        from jax import numpy as jnp

        original_qnode = qp.QNode(qfunc_all_ops, dev)
        jitted_qnode = jax.jit(original_qnode)

        transformed_qnode = qp.QNode(transformed_qfunc_all_ops, dev)
        jitted_transformed_qnode = jax.jit(transformed_qnode)

        input = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float64)

        # Check that the numerical output is the same
        original_output = original_qnode(input)
        assert qp.math.allclose(jitted_qnode(input), original_output)
        assert qp.math.allclose(transformed_qnode(input), original_output)
        assert qp.math.allclose(jitted_transformed_qnode(input), original_output)

        # Check that the gradients are the same even after jitting
        original_gradient = jax.grad(original_qnode)(input)
        assert qp.math.allclose(jax.grad(jitted_qnode)(input), original_gradient)
        assert qp.math.allclose(jax.grad(transformed_qnode)(input), original_gradient)
        assert qp.math.allclose(jax.grad(jitted_transformed_qnode)(input), original_gradient)

        # Check operation list
        tape = qp.workflow.construct_tape(transformed_qnode)(input)
        compare_operation_lists(tape.operations, expected_op_list, expected_wires_list)

    @pytest.mark.jax
    def test_single_qubit_fusion_abstract_wires(self):
        """Tests that rotations do not merge across operators with abstract wires."""

        import jax

        @jax.jit
        def f(w):
            tape = qp.tape.QuantumScript(
                [
                    qp.RX(0.5, wires=0),
                    qp.CNOT([w, 1]),
                    qp.RY(0.5, wires=0),
                ]
            )
            [tape], _ = single_qubit_fusion(tape)
            return len(tape.operations)

        @jax.jit
        def f2(w):
            tape = qp.tape.QuantumScript(
                [
                    qp.CNOT([w, 1]),
                    qp.RX(0.5, wires=0),
                    qp.RY(0.5, wires=0),
                ]
            )
            [tape], _ = single_qubit_fusion(tape)
            return len(tape.operations)

        assert f(0) == 3
        assert f2(0) == 2
