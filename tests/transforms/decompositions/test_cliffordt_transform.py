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
"""Unit tests for the Clifford+T transform."""

# pylint: disable=too-few-public-methods

import math
from enum import IntEnum
from functools import reduce

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.transforms.decompositions.clifford_t_transform import (
    _CLIFFORD_T_GATES,
    _CachedCallable,
    _map_wires,
    _merge_param_gates,
    _one_qubit_decompose,
    _rot_decompose,
    _two_qubit_decompose,
    check_clifford_t,
    clifford_t_decomposition,
)
from pennylane2.transforms.optimization.optimization_utils import _fuse_global_phases
from pennylane2.wires import Wires


class _IntWire(IntEnum):
    THREE = 3


_SKIP_GATES = (qp.Barrier, qp.Snapshot)
_CLIFFORD_PHASE_GATES = _CLIFFORD_T_GATES + _SKIP_GATES

INVSQ2 = 1 / math.sqrt(2)
PI = math.pi


class CustomOneQubitOperation(qp.operation.Operation):
    num_wires = 1

    @staticmethod
    def compute_matrix():
        return qp.math.conj(qp.math.transpose(qp.S.compute_matrix()))


class CustomTwoQubitOperation(qp.operation.Operation):
    num_wires = 2

    @staticmethod
    def compute_matrix():
        return qp.math.conj(qp.math.transpose(qp.CNOT.compute_matrix()))


def circuit_1():
    """Circuit 1 with quantum chemistry gates"""
    qp.RZ(1.0, wires=[0])
    qp.PhaseShift(1.0, wires=[1])
    qp.SingleExcitation(2.0, wires=[1, 2])
    qp.PauliX(0)
    return qp.expval(qp.PauliZ(1))


def circuit_2():
    """Circuit 2 without chemistry gates"""
    qp.CRX(1, wires=[0, 1])
    qp.ISWAP(wires=[0, 1])
    qp.CSWAP(wires=[0, 1, 2])
    return qp.expval(qp.PauliZ(0))


def circuit_3():
    """Circuit 3 with Clifford gates"""
    qp.GlobalPhase(PI)
    qp.CNOT(wires=[0, 1])
    qp.PauliX(wires=[1])
    qp.ISWAP(wires=[0, 1])
    qp.Hadamard(wires=[0])
    qp.RZ(PI, wires=[0])
    return qp.expval(qp.PauliZ(0))


def circuit_4():
    """Circuit 4 with a Template"""
    qp.RandomLayers(weights=qp.math.array([[0.1, -2.1, 1.4]]), wires=range(2))
    return qp.expval(qp.PauliZ(0))


def circuit_5():
    """Circuit 5 with Qubit Unitaries"""
    qp.DiagonalQubitUnitary(
        [qp.math.exp(1j * 0.1), qp.math.exp(1j * PI), INVSQ2 * (1 + 1j), INVSQ2 * (1 - 1j)],
        wires=[0, 1],
    )
    return qp.expval(qp.PauliZ(0))


def circuit_6():
    """Circuit 6 with adjoint S and T"""
    qp.adjoint(qp.S(wires=0))
    qp.PhaseShift(5 * math.pi / 2, wires=1)
    qp.adjoint(qp.T(wires=2))
    qp.PhaseShift(-3 * math.pi / 4, wires=3)
    return qp.expval(qp.PauliZ(0))


def circuit_7():
    """Circuit 7 with RX, RY, and RZ"""
    qp.RX(PI / 3, wires=0)
    qp.RZ(PI / 5, wires=0)
    qp.RY(PI / 8, wires=0)
    return qp.expval(qp.PauliZ(0))


def circuit_8():
    """Circuit 8 with only RZ and CNOT"""
    qp.RZ(PI / 8, wires=0)
    qp.CNOT(wires=[0, 1])
    qp.RZ(PI / 2, wires=1)
    return qp.expval(qp.PauliZ(1))


def circuit_9(num_repeat, rand_angles):
    """Circuit 9 with a repeated operations"""
    for angle in rand_angles:
        for idx in range(num_repeat):
            qp.RZ(angle, idx)
        for idx in range(num_repeat):
            qp.CNOT([idx, (idx + 1) % num_repeat])
    return qp.expval(qp.Z(0))


def circuit_10():
    """Circuit 10 with two RZs with same parameter that are not merged"""
    qp.RZ(0.5, 0)
    qp.T(0)
    qp.RZ(0.5, 0)
    return qp.expval(qp.Z(0))


class TestCliffordCompile:
    """Unit tests for clifford compilation function."""

    @pytest.mark.parametrize(
        "op, res",
        [
            (qp.DoubleExcitation(2.0, wires=[0, 1, 2, 3]), False),
            (qp.PauliX(wires=[1]), True),
            (qp.RX(3 * PI, wires=[1]), True),
            (qp.adjoint(qp.RX(3 * PI, wires=[1])), True),
            (qp.PhaseShift(2 * PI, wires=[6]), True),
            (qp.ECR(wires=[9, 11]), True),
            (qp.CH(wires=[6, 7]), False),
        ],
    )
    def test_clifford_checker(self, op, res):
        """Test Clifford checker operation for gate"""
        assert check_clifford_t(op) == res
        assert check_clifford_t(op, use_decomposition=True) == res

    @pytest.mark.parametrize("circuit", [circuit_1, circuit_2, circuit_3, circuit_4, circuit_5])
    def test_decomposition(self, circuit):
        """Test decomposition for the Clifford transform."""

        old_tape = qp.tape.make_qscript(circuit)()

        [new_tape], tape_fn = clifford_t_decomposition(old_tape, method="sk", max_depth=3)

        assert all(
            isinstance(op, _CLIFFORD_PHASE_GATES)
            or isinstance(getattr(op, "base", None), _CLIFFORD_PHASE_GATES)
            for op in new_tape.operations
        )

        dev = qp.device("default.qubit")
        transform_program = dev.preprocess_transforms()
        res1, res2 = qp.execute(
            [old_tape, new_tape], device=dev, transform_program=transform_program
        )
        qp.math.isclose(res1, tape_fn([res2]), atol=1e-2)

    @pytest.mark.parametrize("circuit", [circuit_1, circuit_2, circuit_3])
    def test_decomposition_with_rs(self, circuit):
        """Test decomposition for the Clifford transform with Ross-Selinger method."""

        old_tape = qp.tape.make_qscript(circuit)()

        [new_tape], tape_fn = clifford_t_decomposition(old_tape, method="gridsynth")

        assert all(
            isinstance(op, _CLIFFORD_PHASE_GATES)
            or isinstance(getattr(op, "base", None), _CLIFFORD_PHASE_GATES)
            for op in new_tape.operations
        )

        dev = qp.device("default.qubit")
        transform_program = dev.preprocess_transforms()
        res1, res2 = qp.execute(
            [old_tape, new_tape], device=dev, transform_program=transform_program
        )
        qp.math.isclose(res1, tape_fn([res2]), atol=1e-2)

    @pytest.mark.catalyst
    @pytest.mark.jax
    @pytest.mark.parametrize("circuit", [circuit_7, circuit_8, circuit_10])
    def test_decomposition_with_rs_qjit(self, circuit):
        """Test decomposition for the Clifford transform with Ross-Selinger method with QJIT enabled."""

        pytest.importorskip("jax")
        pytest.importorskip("catalyst")

        dev = qp.device("lightning.qubit", wires=4)
        qnode_cir = qp.qnode(dev)(circuit)
        decomp_cir = clifford_t_decomposition(qnode_cir, method="gridsynth")
        qjit_cir = qp.qjit(decomp_cir, capture=False)

        res1, res2 = decomp_cir(), qjit_cir()
        assert qp.math.isclose(res1, res2, atol=1e-2)

    @pytest.mark.catalyst
    @pytest.mark.jax
    @pytest.mark.parametrize(
        "circuit",
        [
            circuit_1,
            circuit_10,
        ],
    )
    def test_decomposition_with_rs_qjit_repeated_decomp(self, circuit):
        """Test decomposition for multiple Clifford transforms with Ross-Selinger method with QJIT enabled with repeated parameters."""

        pytest.importorskip("jax")
        pytest.importorskip("catalyst")

        dev = qp.device("lightning.qubit", wires=4)
        qnode_cir = qp.qnode(dev)(circuit)
        decomp_cir = clifford_t_decomposition(qnode_cir, method="gridsynth")
        qjit_cir = qp.qjit(decomp_cir, capture=False)

        decomp_cir_copy = clifford_t_decomposition(qnode_cir, method="gridsynth")
        qjit_cir_copy = qp.qjit(decomp_cir_copy, capture=False)

        res1, res2 = qjit_cir(), qjit_cir_copy()
        assert qp.math.isclose(res1, res2, atol=1e-2)

    def test_qnode_decomposition(self):
        """Test decomposition for the Clifford transform applied to a QNode."""

        dev = qp.device("default.qubit")

        def qfunc():
            qp.PhaseShift(1.0, wires=[0])
            qp.PhaseShift(2.0, wires=[1])
            qp.ISWAP(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        original_qnode = qp.QNode(qfunc, dev)
        transformed_qnode = qp.QNode(clifford_t_decomposition(qfunc), dev)

        res1, res2 = original_qnode(), transformed_qnode()
        assert qp.math.isclose(res1, res2, atol=1e-2)

        tape = qp.workflow.construct_tape(transformed_qnode)()

        assert all(
            isinstance(op, _CLIFFORD_PHASE_GATES)
            or isinstance(getattr(op, "base", None), _CLIFFORD_PHASE_GATES)
            for op in tape.operations
        )

    def test_phase_shift_decomposition(self):
        """Test decomposition for the Clifford transform applied to the circuits with phase shifts."""
        old_tape = qp.tape.make_qscript(circuit_6)()

        [new_tape], _ = clifford_t_decomposition(old_tape, max_depth=3)

        compiled_ops = new_tape.operations

        assert qp.equal(compiled_ops[0], qp.adjoint(qp.S(0)))
        assert qp.equal(compiled_ops[1], qp.S(1))
        assert qp.equal(compiled_ops[2], qp.adjoint(qp.T(2)))
        assert qp.equal(compiled_ops[3], qp.T(3))

    @pytest.mark.parametrize("epsilon", [2e-2, 5e-2, 7e-2])
    @pytest.mark.parametrize("circuit", [circuit_3, circuit_4, circuit_5])
    def test_total_error(self, epsilon, circuit):
        """Ensure that given a certain epsilon, the total operator error is below the threshold."""
        dev = qp.device("default.qubit")

        qnode_basic = qp.QNode(circuit, dev)
        qnode_transformed = clifford_t_decomposition(
            qnode_basic, epsilon=epsilon, method="sk", max_depth=10, basis_set=("T", "T*", "H")
        )
        mat_exact = qp.matrix(qnode_basic, wire_order=[0, 1])()
        mat_approx = qp.matrix(qnode_transformed, wire_order=[0, 1])()
        phase = qp.math.divide(
            mat_exact,
            mat_approx,
            out=qp.math.zeros_like(mat_exact, dtype=complex),
            where=mat_exact != 0,
        )[qp.math.nonzero(qp.math.round(mat_exact, 10))][0]
        mat_exact /= phase
        diff = mat_exact - mat_approx
        error = qp.math.sqrt(qp.math.real(qp.math.trace(qp.math.conj(diff).T @ diff)) / 2)
        assert error < epsilon

    @pytest.mark.parametrize(
        "op",
        [CustomOneQubitOperation(wires=0)],
    )
    def test_zxz_rotation_decomposition(self, op):
        """Test single-qubit gates are decomposed correctly using ZXZ rotations"""

        def circuit():
            qp.apply(op)
            return qp.probs(wires=0)

        old_tape = qp.tape.make_qscript(circuit)()

        [new_tape], tape_fn = clifford_t_decomposition(old_tape, method="sk", max_depth=3)

        assert all(
            isinstance(op, _CLIFFORD_PHASE_GATES)
            or isinstance(getattr(op, "base", None), _CLIFFORD_PHASE_GATES)
            for op in new_tape.operations
        )

        dev = qp.device("default.qubit")
        transform_program = dev.preprocess_transforms()
        res1, res2 = qp.execute(
            [old_tape, new_tape], device=dev, transform_program=transform_program
        )
        qp.math.isclose(res1, tape_fn([res2]), atol=1e-2)

    @pytest.mark.parametrize(
        "op",
        [CustomTwoQubitOperation(wires=[0, 1])],
    )
    def test_su4_rotation_decomposition(self, op):
        """Test two-qubit gates are decomposed correctly using SU(4) rotations"""

        def circuit():
            qp.apply(op)
            return qp.probs(wires=0)

        old_tape = qp.tape.make_qscript(circuit)()

        [new_tape], tape_fn = clifford_t_decomposition(old_tape)

        assert all(
            isinstance(op, _CLIFFORD_PHASE_GATES)
            or isinstance(getattr(op, "base", None), _CLIFFORD_PHASE_GATES)
            for op in new_tape.operations
        )

        dev = qp.device("default.qubit")
        transform_program = dev.preprocess_transforms()
        res1, res2 = qp.execute(
            [old_tape, new_tape], device=dev, transform_program=transform_program
        )
        qp.math.isclose(res1, tape_fn([res2]), atol=1e-2)

    @pytest.mark.parametrize(
        "op", [qp.RX(1.0, wires=6), qp.U3(1, 2, 3, wires=[1]), qp.PhaseShift(1.0, wires=[2])]
    )
    def test_one_qubit_decomposition(self, op):
        """Test decomposition for the Clifford transform."""

        decomp_ops, global_ops = _one_qubit_decompose(op)
        decomp_ops = _fuse_global_phases(decomp_ops + [global_ops])

        valid_gates = _CLIFFORD_PHASE_GATES + (qp.RZ,)
        assert all(
            isinstance(op, valid_gates) or isinstance(getattr(op, "base", None), valid_gates)
            for op in decomp_ops
        )

        global_op = decomp_ops.pop()
        assert isinstance(global_op, qp.GlobalPhase)

        matrix_op = reduce(
            lambda x, y: x @ y, [qp.matrix(op) for op in decomp_ops][::-1]
        ) * qp.matrix(global_op)

        # check for matrice equivalence up to global phase
        phase = qp.math.divide(
            matrix_op,
            qp.matrix(op),
            out=qp.math.zeros_like(matrix_op, dtype=complex),
            where=matrix_op != 0,
        )[qp.math.nonzero(qp.math.round(matrix_op, 10))]
        assert qp.math.allclose(phase / phase[0], qp.math.ones(qp.math.shape(phase)[0]), atol=1e-5)

    @pytest.mark.parametrize(
        "op",
        [
            qp.PSWAP(1.0, wires=[6, 7]),
            qp.SingleExcitation(1, wires=[1, 2]),
            qp.IsingXX(1.0, wires=[2, 3]),
        ],
    )
    def test_two_qubit_decomposition(self, op):
        """Test decomposition for the Clifford transform."""

        decomp_ops = _fuse_global_phases(_two_qubit_decompose(op))

        valid_gates = _CLIFFORD_PHASE_GATES + (qp.RZ,)
        assert all(
            isinstance(op, valid_gates) or isinstance(getattr(op, "base", None), valid_gates)
            for op in decomp_ops
        )

        global_op = decomp_ops.pop()
        wire_map = {wire: idx for idx, wire in enumerate(op.wires)}
        mapped_op = [qp.map_wires(op, wire_map=wire_map) for op in decomp_ops][::-1]
        matrix_op = reduce(
            lambda x, y: x @ y, [qp.matrix(op, wire_order=[0, 1]) for op in mapped_op]
        ) * qp.matrix(global_op, wire_order=[0, 1])

        # check for matrice equivalence up to global phase
        phase = qp.math.divide(
            matrix_op,
            qp.matrix(op),
            out=qp.math.zeros_like(matrix_op, dtype=complex),
            where=matrix_op != 0,
        )[qp.math.nonzero(qp.math.round(matrix_op, 10))]
        assert qp.math.allclose(phase / phase[0], qp.math.ones(qp.math.shape(phase)[0]))

    @pytest.mark.parametrize(
        "op",
        [
            qp.adjoint(qp.RX(1.0, wires=[7])),
            qp.Rot(1, 2, 3, wires=[2]),
            qp.PhaseShift(1.0, wires=[0]),
            qp.PhaseShift(3 * PI, wires=[0]),
        ],
    )
    def test_rot_decomposition(self, op):
        """Test decomposition for the Clifford transform."""

        decomp_ops = _fuse_global_phases(_rot_decompose(op))

        valid_gates = _CLIFFORD_PHASE_GATES + (qp.RZ,)
        assert all(
            isinstance(op, valid_gates) or isinstance(getattr(op, "base", None), valid_gates)
            for op in decomp_ops
        )

        decomp_ops, global_ops = decomp_ops[:-1], decomp_ops[-1]
        matrix_op = reduce(
            lambda x, y: x @ y, [qp.matrix(op) for op in decomp_ops][::-1]
        ) * qp.matrix(global_ops)

        # check for matrice equivalence up to global phase
        phase = qp.math.divide(
            matrix_op,
            qp.matrix(op),
            out=qp.math.zeros_like(matrix_op, dtype=complex),
            where=matrix_op != 0,
        )[qp.math.nonzero(qp.math.round(matrix_op, 10))]
        assert qp.math.allclose(phase / phase[0], qp.math.ones(qp.math.shape(phase)[0]))

    def test_merge_param_gates(self):
        """Test _merge_param_gates helper function"""
        operations = [
            qp.RX(0.1, wires=0),
            qp.RX(0.2, wires=0),
            qp.RY(0.3, wires=1),
            qp.RY(0.4, wires=1),
            qp.RX(0.5, wires=0),
        ]

        merge_ops = {"RX", "RY"}

        merged_ops, number_ops = _merge_param_gates(operations, merge_ops=merge_ops)

        assert len(merged_ops) == 2
        assert number_ops == 2

        assert isinstance(merged_ops[0], qp.RX)
        assert merged_ops[0].parameters == [0.8]  # 0.1 + 0.2 + 0.5 for wire 0
        assert isinstance(merged_ops[1], qp.RY)
        assert merged_ops[1].parameters == [0.7]  # 0.3 + 0.4 for wire 1

        merge_ops.discard("RY")
        merged_ops, number_ops = _merge_param_gates(operations, merge_ops=merge_ops)

        assert len(merged_ops) == 3
        assert number_ops == 1

        assert isinstance(merged_ops[0], qp.RX)
        assert merged_ops[0].parameters == [0.8]  # 0.1 + 0.2 + 0.5 for wire 0
        assert isinstance(merged_ops[1], qp.RY)
        assert merged_ops[1].parameters == [0.3]  # 0.3 for wire 1
        assert isinstance(merged_ops[1], qp.RY)
        assert merged_ops[2].parameters == [0.4]  # 0.4 for wire 1

    def test_raise_with_cliffordt_decomposition(self):
        """Test that exception is correctly raise when decomposing gates without any decomposition"""

        class SomethingOp(qp.operation.Operation):
            pass

        tape = qp.tape.QuantumScript([SomethingOp(wires=[0, 1, 2])])

        with pytest.raises(ValueError, match="Cannot unroll"):
            clifford_t_decomposition(tape)

    @pytest.mark.parametrize("op", [qp.U1(1.0, wires=[7])])
    def test_raise_with_rot_decomposition(self, op):
        """Test that exception is correctly raise when decomposing parametrized gates for which we already don't have a recipe"""

        with pytest.raises(
            ValueError,
            match="qp.RX, qp.RY, qp.RZ, qp.Rot and qp.PhaseShift",
        ):
            _rot_decompose(op)

    def test_zero_global_phase(self):
        """Test that global phase operation is added only when it is non-zero"""

        with qp.core.queuing.AnnotatedQueue() as tape_queue:
            qp.CNOT([0, 1])

        tape = qp.core.qscript.QuantumScript.from_queue(tape_queue)

        [tape], _ = qp.clifford_t_decomposition(tape)

        assert not sum(isinstance(op, qp.GlobalPhase) for op in tape.operations)

    def test_raise_with_decomposition_method(self):
        """Test that exception is correctly raise when using incorrect decomposing method"""

        def qfunc():
            qp.RX(1.0, wires=[0])
            return qp.expval(qp.PauliZ(0))

        decomposed_qfunc = clifford_t_decomposition(qfunc, method="fast")

        with pytest.raises(
            NotImplementedError,
            match=r"Currently we only support Solovay-Kitaev \('sk'\) and Ross-Selinger \('gridsynth'\) decompositions",
        ):
            decomposed_qfunc()

    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("method, kwargs", [("sk", {"max_depth": 3}), ("gridsynth", {})])
    def test_clifford_decompose_interfaces(self, method, kwargs):
        """Test that unwrap converts lists to lists and interface variables to numpy."""

        dev = qp.device("default.qubit")

        def circuit(x):
            qp.RZ(x[0], wires=[0])
            qp.PhaseShift(x[1], wires=[1])
            qp.SingleExcitation(x[2], wires=[1, 2])
            qp.PauliX(0)
            return qp.expval(qp.PauliZ(1))

        original_qnode = qp.QNode(circuit, dev)
        transfmd_qnode = qp.QNode(clifford_t_decomposition(circuit, method=method, **kwargs), dev)

        import jax
        import torch

        funres = []
        igrads = []
        coeffs = [1.0, 2.0, 3.0]
        for qcirc in [original_qnode, transfmd_qnode]:
            # NumPy forward execution
            A = np.array(coeffs)
            fres_numpy = qcirc(A)

            # Jax Interface
            A = jax.numpy.array(coeffs)
            fres_jax = qcirc(A)
            grad_jax = jax.grad(qcirc, argnums=0)(A)

            # PyTorch Interface
            A = torch.tensor(coeffs, requires_grad=True)
            result = qcirc(A)
            result.backward()
            grad_torch = A.grad
            fres_torch = result

            funres.append([fres_numpy, fres_jax, fres_torch])
            igrads.append([grad_jax, grad_torch])

        # Compare results
        assert all(qp.math.allclose(res1, res2, atol=1e-2) for res1, res2 in zip(*funres))
        assert all(qp.math.allclose(res1, res2, atol=1e-2) for res1, res2 in zip(*igrads))

    @pytest.mark.jax
    def test_abstract_wires(self):
        """Tests that rotations do not merge across operators with abstract wires."""

        import jax

        @jax.jit
        def f(w):
            tape = qp.tape.QuantumScript(
                [
                    qp.RX(0.5, wires=0),
                    qp.CNOT([w, 1]),
                    qp.RX(0.5, wires=0),
                ]
            )
            [tape], _ = clifford_t_decomposition(tape)
            return len(tape.operations)

        @jax.jit
        def f2(w):
            tape = qp.tape.QuantumScript(
                [
                    qp.CNOT([w, 1]),
                    qp.RX(0.5, wires=0),
                    qp.RX(0.5, wires=0),
                ]
            )
            [tape], _ = clifford_t_decomposition(tape)
            return len(tape.operations)

        assert f(0) > f2(0)


class TestCliffordCached:
    """Unit tests for clifford caching function."""

    def test_clifford_cached(self):
        """Test that the cached version of the circuit is equivalent to the original one."""
        # pylint: disable=protected-access

        import pennylane2.transforms.decompositions.clifford_t_transform as clt2

        clt2._CLIFFORD_T_CACHE = None

        num_angles = 1
        rand_angles = qp.math.random.rand(num_angles)
        rand_angles = qp.math.concatenate((rand_angles, -rand_angles))

        num_repeat = 2
        old_tape = qp.tape.make_qscript(circuit_9)(num_repeat, rand_angles)
        _ = clifford_t_decomposition(old_tape, epsilon=10)

        assert isinstance(clt2._CLIFFORD_T_CACHE, _CachedCallable)
        cache_info = clt2._CLIFFORD_T_CACHE.query.cache_info()
        assert cache_info.misses == 2 * num_angles
        assert cache_info.hits == 2 * num_angles * (num_repeat - 1)

        num_repeat = 2
        old_tape = qp.tape.make_qscript(circuit_9)(num_repeat, rand_angles)
        _ = clifford_t_decomposition(old_tape, epsilon=10)

        assert isinstance(clt2._CLIFFORD_T_CACHE, _CachedCallable)
        cache_info = clt2._CLIFFORD_T_CACHE.query.cache_info()
        assert cache_info.misses == 2 * num_angles
        assert cache_info.hits == 2 * num_angles * (2 * num_repeat - 1)

        num_repeat = 2
        old_tape = qp.tape.make_qscript(circuit_9)(num_repeat, rand_angles)
        _ = clifford_t_decomposition(old_tape, cache_size=100)

        assert isinstance(clt2._CLIFFORD_T_CACHE, _CachedCallable)
        cache_info = clt2._CLIFFORD_T_CACHE.query.cache_info()
        assert cache_info.misses == 2 * num_angles
        assert cache_info.hits == 2 * num_angles * (num_repeat - 1)
        assert cache_info.maxsize == 100

    def test_wire_mapping(self):
        """Test that wire mapping is being cached correctly."""
        _map_wires.cache_clear()  # Clear the cache before testing

        for wire in range(5):
            assert _map_wires(qp.X(0), wire) == qp.X(wire)
        assert _map_wires.cache_info().hits == 0
        assert _map_wires.cache_info().misses == 5

        for wire in range(10):
            assert _map_wires(qp.X(0), wire) == qp.X(wire)
        assert _map_wires.cache_info().hits == 5
        assert _map_wires.cache_info().misses == 10

    def test_cached_with_rtol(self):
        """Test that caches are correctly identified as compatible or
        incompatible with a relative threshold for epsilon."""

        import pennylane2.transforms.decompositions.clifford_t_transform as clt2

        clt2._CLIFFORD_T_CACHE = None  # pylint: disable=protected-access

        cache1 = _CachedCallable(method="gridsynth", epsilon=1e-5, cache_size=100)

        assert cache1.compatible(
            method="gridsynth", epsilon=1e-3, cache_size=100, cache_eps_rtol=99, is_qjit=False
        )

        assert not cache1.compatible(
            method="gridsynth", epsilon=9e-6, cache_size=100, cache_eps_rtol=99, is_qjit=False
        )

        assert not cache1.compatible(
            method="gridsynth", epsilon=1e-4, cache_size=100, cache_eps_rtol=1e-1, is_qjit=False
        )


class TestCatalyst:
    """Unit tests for catalyst integration."""

    @pytest.mark.catalyst
    def test_catalyst_integration(self):
        """Test that the catalyst integration is working correctly."""

        import catalyst

        @qp.qjit(capture=False)
        @qp.qnode(qp.device("lightning.qubit", wires=3))
        @qp.clifford_t_decomposition
        def circuit():
            qp.RX(math.pi, [0])
            qp.RX(2 * math.pi, [1])
            return (catalyst.measure(0), catalyst.measure(1))

        results = circuit()
        assert results[0] and not results[1]

    @pytest.mark.catalyst
    @pytest.mark.jax
    def test_decomposition_with_rs_qjit_dynamic_param(self):
        """Test clifford T decomposition with qjit and dynamic parameters."""

        pytest.importorskip("jax")
        pytest.importorskip("catalyst")

        def circuit(angle, qb):
            qp.H(qb)
            qp.CNOT([qb, qb + 1])
            qp.RX(angle * 0.37, qb)
            qp.RZ(angle * 0.27, qb + 1)
            qp.RY(angle * 0.73, qb)
            qp.CNOT([qb + 1, qb])
            qp.H(qb)
            return qp.expval(qp.Z(0) @ qp.Z(1))

        dev = qp.device("lightning.qubit", wires=2)
        decomposed_cir = qp.QNode(clifford_t_decomposition(circuit, method="gridsynth"), dev)
        qjit_cir = qp.qjit(decomposed_cir, capture=False)

        angle, qb = PI, 0
        default_res, qjit_res = decomposed_cir(angle, qb), qjit_cir(angle, qb)

        assert qp.math.allclose(default_res, qjit_res, atol=1e-2)

    @pytest.mark.catalyst
    def test_decomposition_with_sk_qjit_raise(self):
        """Test decomposition for the Clifford transform with Solovay-Kitaev method
        with QJIT enabled raises an error."""

        pytest.importorskip("jax")
        pytest.importorskip("catalyst")

        dev = qp.device("lightning.qubit", wires=4)
        qnode_cir = qp.qnode(dev)(circuit_7)
        decomp_cir = clifford_t_decomposition(qnode_cir, method="sk")
        with pytest.raises(RuntimeError, match=r"Solovay-Kitaev decomposition"):
            _ = qp.qjit(decomp_cir, capture=False)()


@pytest.mark.parametrize(
    ("alt_wire", "int_wire"),
    [
        (True, 1),
        (False, 0),
        (np.int64(3), 3),
        (_IntWire.THREE, 3),
    ],
)
def test_map_wires_cache_distinguishes_wire_types(alt_wire, int_wire):
    """Cached _map_wires calls do not leak wire label types across equal-valued keys."""
    expected_alt_wire = Wires(alt_wire)[0]
    try:
        _map_wires.cache_clear()
        op_alt_first = _map_wires(qp.H(0), alt_wire)
        op_int_second = _map_wires(qp.H(0), int_wire)
        assert type(op_alt_first.wires[0]) is type(expected_alt_wire)
        assert op_alt_first.wires[0] == alt_wire
        assert type(op_int_second.wires[0]) is type(int_wire)
        assert op_int_second.wires[0] == int_wire

        _map_wires.cache_clear()
        op_int_first = _map_wires(qp.H(0), int_wire)
        op_alt_second = _map_wires(qp.H(0), alt_wire)
        assert type(op_int_first.wires[0]) is type(int_wire)
        assert op_int_first.wires[0] == int_wire
        assert type(op_alt_second.wires[0]) is type(expected_alt_wire)
        assert op_alt_second.wires[0] == alt_wire
    finally:
        _map_wires.cache_clear()
