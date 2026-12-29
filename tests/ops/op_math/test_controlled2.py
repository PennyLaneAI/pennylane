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

"""Tests for Controlled2, ControlledOp2 and the public ctrl transform."""

# pylint: disable=too-few-public-methods

import copy
import pickle
from functools import partial
from typing import override

import numpy as np
import pytest
from helpers.decomposition_helpers import first_applicable_decomposition
from scipy import sparse

import pennylane2 as qp
from pennylane2.core import Operator2
from pennylane2.core.qscript import QuantumScript
from pennylane2.decomposition import gate_sets
from pennylane2.operation import abstractify
from pennylane2.ops.op_math.controlled import Controlled, ControlledOp
from pennylane2.ops.op_math.controlled2 import Controlled2, ControlledOp2
from pennylane2.testing.operators import _check_eigendecomposition
from pennylane2.transforms import _tape_decompose as decompose
from pennylane2.typing import Bool, Float, Wire
from pennylane2.wires import Wires
from tests.core.operator.operator2_utils import DynOp, OneWireDynOp


class CustomBase(Operator2):
    """A custom base op."""

    arg_specs = {"wires": Wire[1]}

    def __init__(self, wires):  # pylint: disable=useless-parent-delegation
        super().__init__(wires)

    @override
    def pow(self, z):
        if z % 2:
            return [CustomBase(self.wires)]
        return []


class CustomControlled(Controlled2):
    """A custom controlled op based on CustomBase."""

    arg_specs = {"wires": Wire[2]}

    def __init__(self, wires):
        super().__init__(CustomBase(wires[1]), wires[0])


class TestControlled2:
    """Unit tests for the Controlled2 interface."""

    def test_non_parametrized_custom_controlled_op(self):
        """Tests non-parametrized custom controlled op that directly inherits Controlled2"""

        class CH2(Controlled2):
            """A new CH."""

            wire_argnames = ("wires",)

            arg_specs = {"wires": Wire[2]}

            def __init__(self, wires):
                super().__init__(qp.H(wires[1]), wires[0])

            @override
            def adjoint(self):
                return CH2(self.wires)

        op = CH2([0, 1])
        assert op.wires == Wires([0, 1])
        assert op.base == qp.H(1)
        assert op.target_wires == Wires([1])
        assert op.control_wires == Wires([0])
        assert op.control_values == [True]
        assert op.work_wires == Wires([])
        assert op.work_wire_type == "borrowed"
        assert op.dynamic_args == {}
        assert op.wire_args == {"wires": Wires([0, 1])}
        assert op.hybrid_args == {}
        assert op.has_adjoint
        assert op.has_matrix
        assert op.has_sparse_matrix
        assert op.has_diagonalizing_gates

    def test_custom_pow_override(self):
        """Tests the override of the custom `pow` method."""

        op = CustomControlled([0, 1])
        assert op.pow(2) == []
        assert op.pow(5) == [ControlledOp2(CustomBase(1), control_wires=[0])]

    def test_queuing(self):
        """Tests that the base op is properly dequeued."""

        with qp.queuing.AnnotatedQueue() as q:
            CustomControlled([0, 1])

        assert q.queue == [CustomControlled([0, 1])]

    @pytest.mark.capture
    def test_capture(self):
        """Tests that the base operator is removed from the jaxpr."""

        import jax

        from pennylane2.testing import assert_eqn_matches_op

        def circuit():
            CustomControlled([0, 1])

        jaxpr = jax.make_jaxpr(circuit)()
        assert len(jaxpr.eqns) == 1
        assert_eqn_matches_op(jaxpr.eqns[0], CustomControlled)

    def test_parametric_custom_controlled_op(self):
        """Tests parametric op that inherits from Controlled2."""

        class CRot2(Controlled2):
            """A new CRot."""

            dynamic_argnames = ("phi", "theta", "omega")

            wire_argnames = ("wires",)

            arg_specs = {"wires": Wire[2]}

            def __init__(self, phi, theta, omega, wires):
                super().__init__(qp.Rot(phi, theta, omega, wires=wires[1]), control_wires=wires[0])

            @override
            def adjoint(self):
                return CRot2(-self.omega, -self.theta, -self.phi, wires=self.wires)

        op = CRot2(0.1, 0.2, 0.3, wires=[0, 1])
        assert op.wires == Wires([0, 1])
        assert op.base == qp.Rot(0.1, 0.2, 0.3, wires=[1])
        assert op.target_wires == Wires([1])
        assert op.control_wires == Wires([0])
        assert op.control_values == [True]
        assert op.work_wires == Wires([])
        assert op.work_wire_type == "borrowed"
        assert op.dynamic_args == {"phi": 0.1, "theta": 0.2, "omega": 0.3}
        assert op.wire_args == {"wires": Wires([0, 1])}
        assert op.hybrid_args == {}
        assert op.has_adjoint
        assert op.has_matrix
        assert op.has_sparse_matrix

    def test_custom_controlled_op_abstract(self):
        """Test creating an abstract custom controlled op."""

        class Rot2(Operator2):
            """A new Rot."""

            dynamic_argnames = ("phi", "theta", "omega")

            wire_argnames = ("wires",)

            arg_specs = {"phi": Float, "theta": Float, "omega": Float, "wires": Wire[1]}

            # pylint: disable-next=useless-parent-delegation
            def __init__(self, phi, theta, omega, wires):
                super().__init__(phi, theta, omega, wires)

        class CRot2(Controlled2):
            """A new CRot."""

            dynamic_argnames = ("phi", "theta", "omega")

            wire_argnames = ("wires",)

            arg_specs = {"phi": Float, "theta": Float, "omega": Float, "wires": Wire[2]}

            def __init__(self, phi, theta, omega, wires):
                super().__init__(Rot2(phi, theta, omega, wires=wires[1]), control_wires=wires[0])

        op = CRot2(Float, Float, Float, wires=Wire[2])
        assert op.phi == Float
        assert op.theta == Float
        assert op.omega == Float
        assert op.wires == Wire[2]
        assert op.control_wires == Wire[1]
        assert op.control_values == np.array([True])

    def test_custom_controlled_op_default_compute_methods(self):
        """Tests that custom controlled ops can use the default compute_xxx methods."""

        class CRot2(Controlled2):
            """A new CRot."""

            dynamic_argnames = ("phi", "theta", "omega")

            wire_argnames = ("wires",)

            arg_specs = {"wires": Wire[2]}

            def __init__(self, phi, theta, omega, wires):
                super().__init__(qp.Rot(phi, theta, omega, wires=wires[1]), control_wires=wires[0])

            @override
            def adjoint(self):
                return CRot2(-self.omega, -self.theta, -self.phi, wires=self.wires)

        op = CRot2(0.1, 0.2, 0.3, wires=[0, 1])

        matrix = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, np.exp(-0.2j) * np.cos(0.1), -np.exp(-0.1j) * np.sin(0.1)],
                [0, 0, np.exp(0.1j) * np.sin(0.1), np.exp(0.2j) * np.cos(0.1)],
            ]
        )
        assert qp.math.allclose(op.matrix(), matrix)
        assert qp.math.allclose(CRot2.compute_matrix(**op.arguments), matrix)
        assert qp.math.allclose(op.sparse_matrix(), matrix)
        assert qp.math.allclose(CRot2.compute_sparse_matrix(**op.arguments), matrix)

        eigvals = np.linalg.eigvals(matrix)
        assert qp.math.allclose(sorted(op.eigvals()), sorted(eigvals))
        assert qp.math.allclose(sorted(CRot2.compute_eigvals(**op.arguments)), sorted(eigvals))

        class CRX2(Controlled2):
            """A new CRX2."""

            dynamic_argnames = ("theta",)

            wire_argnames = ("wires",)

            arg_specs = {"wires": Wire[2]}

            def __init__(self, theta, wires):
                super().__init__(qp.RX(theta, wires[1]), control_wires=wires[0])

        op = CRX2(0.5, wires=[0, 1])
        expected = qp.CRX.compute_matrix(0.5)
        assert qp.math.allclose(op.sparse_matrix(), expected)
        assert qp.math.allclose(CRX2.compute_sparse_matrix(**op.arguments), expected)

        class CH2(Controlled2):
            """A new CH."""

            wire_argnames = ("wires",)

            arg_specs = {"wires": Wire[2]}

            def __init__(self, wires):
                super().__init__(qp.H(wires[1]), wires[0])

        op = CH2([0, 1])
        gates = [qp.RY(-np.pi / 4, wires=1)]
        assert op.diagonalizing_gates() == gates
        assert CH2.compute_diagonalizing_gates(**op.arguments) == gates

    def test_custom_op_compute_methods_queuing(self):
        """Tests the default compute methods for custom controlled ops doesn't queue extra ops."""

        class CRX2(Controlled2):
            """A new CRX2."""

            dynamic_argnames = ("theta",)

            wire_argnames = ("wires",)

            arg_specs = {"wires": Wire[2]}

            def __init__(self, theta, wires):
                super().__init__(qp.RX(theta, wires[1]), control_wires=wires[0])

        op = CRX2(0.5, wires=[0, 1])
        with qp.queuing.AnnotatedQueue() as q:
            CRX2.compute_matrix(**op.arguments)
            CRX2.compute_eigvals(**op.arguments)
            CRX2.compute_sparse_matrix(**op.arguments)

        assert q.queue == []

    @pytest.mark.capture
    def test_custom_op_compute_methods_capture(self):
        """Tests the default compute methods custom controlled ops doesn't capture extra ops."""

        import jax

        class CH2(Controlled2):
            """A new CH."""

            wire_argnames = ("wires",)

            arg_specs = {"wires": Wire[2]}

            def __init__(self, wires):
                super().__init__(qp.H(wires[1]), wires[0])

        op = CH2(wires=[0, 1])

        def f():
            CH2.compute_matrix(**op.arguments)
            CH2.compute_eigvals(**op.arguments)
            CH2.compute_sparse_matrix(**op.arguments)

        jaxpr = jax.make_jaxpr(f)()
        assert len(jaxpr.eqns) == 0

    def test_custom_controlled_op_own_compute_methods(self):
        """Tests when a custom controlled op override its own compute_xxx methods."""

        class CH2(Controlled2):
            """A new CH."""

            wire_argnames = ("wires",)

            arg_specs = {"wires": Wire[2]}

            def __init__(self, wires):
                super().__init__(qp.H(wires[1]), wires[0])

            @override
            def adjoint(self):
                return CH2(self.wires)

            @staticmethod
            @override
            def compute_matrix(wires):  # pylint: disable=unused-argument
                return np.array(
                    [
                        [1, 0, 0, 0],
                        [0, 1, 0, 0],
                        [0, 0, 1 / np.sqrt(2), 1 / np.sqrt(2)],
                        [0, 0, 1 / np.sqrt(2), -1 / np.sqrt(2)],
                    ]
                )

        op = CH2([0, 1])

        matrix = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1 / np.sqrt(2), 1 / np.sqrt(2)],
                [0, 0, 1 / np.sqrt(2), -1 / np.sqrt(2)],
            ]
        )
        assert qp.math.allclose(op.matrix(), matrix)
        assert qp.math.allclose(CH2.compute_matrix(**op.arguments), matrix)

    def test_subclass_hook(self):
        """Tests that Controlled2 operators are also considered instances of Controlled."""

        base = qp.H(0)
        op = ControlledOp2(base, control_wires=[1, 2])
        assert issubclass(ControlledOp2, Controlled)
        assert issubclass(ControlledOp2, ControlledOp)
        assert isinstance(op, Controlled)
        assert isinstance(op, ControlledOp)

    @pytest.mark.parametrize("op_type", (qp.CNOT, qp.MultiControlledX, qp.Toffoli, qp.CZ))
    def test_subclass_hook_does_not_match_specific_controlled_ops(self, op_type):
        """Test that ControlledOp2 does not pretend to be a concrete controlled gate."""

        op = ControlledOp2(qp.X(0), control_wires=[1])
        assert not issubclass(ControlledOp2, op_type)
        assert not isinstance(op, op_type)

    def test_simplify(self):
        """Tests the simplify method."""

        base = qp.MultiRZ(0.0, wires=[0, 1, 2])
        op = ControlledOp2(base, control_wires=[3, 4])

        simplified_op = op.simplify()
        assert isinstance(simplified_op, qp.Identity)

        base = qp.MultiRZ(0.5 + np.pi * 4, wires=[0, 1, 2])
        op = ControlledOp2(base, control_wires=[3, 4])

        simplified_op = op.simplify()
        qp.assert_equal(simplified_op, qp.ctrl(qp.MultiRZ(0.5, [0, 1, 2]), control=[3, 4]))

    def test_simplify_nested_controlled(self):
        """Tests the simplify method with nested controlled operators."""

        base = ControlledOp2(qp.MultiRZ(0.0, wires=[0, 1, 2]), control_wires=[5])
        op = ControlledOp2(base, control_wires=[3, 4])

        simplified_op = op.simplify()
        assert isinstance(simplified_op, qp.Identity)

        base = ControlledOp2(qp.MultiRZ(0.5 + np.pi * 4, wires=[0, 1, 2]), control_wires=[5])
        op = ControlledOp2(base, control_wires=[3, 4])

        simplified_op = op.simplify()
        qp.assert_equal(simplified_op, qp.ctrl(qp.MultiRZ(0.5, [0, 1, 2]), control=[3, 4, 5]))

    @pytest.mark.parametrize("control_values", [None, [1, 1, 1], [0, 1, 0]])
    def test_compute_eigvals_with_control_values(self, control_values):
        """Tests that controlled operators with control values pass the eigvals test."""

        op = qp.MultiControlledX([0, 1, 2, 3], control_values=control_values)
        expected = Controlled2.compute_eigvals(qp.X(3), [0, 1, 2], control_values=control_values)
        assert qp.math.allclose(op.eigvals(), expected)
        _check_eigendecomposition(op)

        op2 = qp.ctrl(qp.SWAP([0, 1]), control=[2, 3, 4], control_values=control_values)
        _check_eigendecomposition(op2)


class TestControlledOp2:
    """Tests the ControlledOp2 class."""

    def test_initialization(self):
        """Tests initializing a general controlled operator."""

        base = qp.H(0)
        op = ControlledOp2(
            base,
            control_wires=[1, 2],
            control_values=[0, 1],
            work_wires=[3],
            work_wire_type="zeroed",
        )

        assert op.base == base
        assert op.wires == Wires([1, 2, 0])
        assert op.control_wires == Wires([1, 2])
        assert op.control_values.tolist() == [False, True]
        assert op.target_wires == Wires([0])
        assert op.work_wires == Wires([3])
        assert op.work_wire_type == "zeroed"

    def test_hash(self):
        """Verify that a controlled op is hashable."""

        base = qp.H(0)
        op = ControlledOp2(
            base,
            control_wires=[1, 2],
            control_values=[0, 1],
            work_wires=[3],
            work_wire_type="zeroed",
        )
        base2 = qp.H(0)
        op2 = ControlledOp2(
            base2,
            control_wires=[1, 2],
            control_values=[0, 1],
            work_wires=[3],
            work_wire_type="zeroed",
        )
        assert hash(op) == hash(op2)

    def test_representations(self):
        """Tests the representation methods."""

        base = qp.H(0)
        op = ControlledOp2(
            base,
            control_wires=[1, 2],
            control_values=[0, 1],
            work_wires=[3],
            work_wire_type="zeroed",
        )
        assert op.name == "C(Hadamard)"
        assert (
            repr(op)
            == "Controlled(H(0), control_wires=[1, 2], work_wires=[3], control_values=[False, True])"
        )
        assert op.label() == "H"

    def test_default_arguments(self):
        """Tests default values of the arguments."""

        base = qp.H(0)
        op = ControlledOp2(base, control_wires=[1, 2])
        assert op.control_values.tolist() == [True, True]
        assert op.work_wires == Wires([])

    def test_single_control_value(self):
        """Tests that a single control value is wrapped."""

        base = qp.H(0)
        op = ControlledOp2(base, control_wires=[1], control_values=0)
        assert op.control_values.tolist() == [False]

    def test_comparison(self):
        """Tests comparing the equality of controlled operators."""

        base = DynOp(0.5, wires=[0, 1])
        op = qp.ctrl(base, control=[2, 3], control_values=[0, 1])
        op2 = qp.ctrl(base, control=[3, 2], control_values=[1, 0])
        qp.assert_equal(op, op2)

        op2 = qp.ctrl(base, control=[3, 2], control_values=[0, 1])
        assert not qp.equal(op, op2)
        assert abstractify(op) == abstractify(op2)

    def test_invalid_arguments(self):
        """Tests that the correct error is raised from invalid init arguments."""

        base = qp.H(0)

        with pytest.raises(ValueError, match="must not overlap"):
            _ = ControlledOp2(base, control_wires=[0, 1])

        with pytest.raises(ValueError, match="must not overlap"):
            _ = ControlledOp2(base, control_wires=[1, 2], work_wires=[2, 3])

        with pytest.raises(ValueError, match="work_wire_type must be"):
            _ = ControlledOp2(base, control_wires=[1, 2], work_wires=[3], work_wire_type="hello")

        with pytest.raises(ValueError, match="control_values should be the same length"):
            _ = ControlledOp2(base, control_wires=[2, 1], control_values=[True])

    def test_default_compute_methods(self):
        """Tests the default implementation of compute methods."""

        base = qp.H(0)
        op = ControlledOp2(base, control_wires=[1])

        matrix = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1 / np.sqrt(2), 1 / np.sqrt(2)],
                [0, 0, 1 / np.sqrt(2), -1 / np.sqrt(2)],
            ]
        )
        assert qp.math.allclose(op.matrix(), matrix)
        assert qp.math.allclose(ControlledOp2.compute_matrix(**op.arguments), matrix)

        assert qp.math.allclose(op.eigvals(), [1, 1, 1, -1])
        assert qp.math.allclose(ControlledOp2.compute_eigvals(**op.arguments), [1, 1, 1, -1])

        gates = [qp.RY(-np.pi / 4, wires=0)]
        assert op.diagonalizing_gates() == gates
        assert ControlledOp2.compute_diagonalizing_gates(**op.arguments) == gates

    @pytest.mark.pl2do("we'll come back to parameter batching later")
    def test_batching(self):
        """Tests parameter batching."""

        base = qp.Rot([0.1, 0.1], [0.2, 0.2], [0.3, 0.3], wires=1)
        op = ControlledOp2(base, control_wires=[0])

        single_matrix = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, np.exp(-0.2j) * np.cos(0.1), -np.exp(-0.1j) * np.sin(0.1)],
                [0, 0, np.exp(0.1j) * np.sin(0.1), np.exp(0.2j) * np.cos(0.1)],
            ]
        )
        matrix = np.stack([single_matrix, single_matrix])
        assert qp.math.allclose(op.matrix(), matrix)
        assert qp.math.allclose(ControlledOp2.compute_matrix(**op.arguments), matrix)

    def test_other_methods(self):
        """Tests other operator methods for ControlledOp2."""

        base = qp.H(0)
        op = ControlledOp2(base, control_wires=[1])

        assert op.adjoint() == ControlledOp2(qp.H(0), [1])

        base = qp.RX(0.5, wires=0)
        op = ControlledOp2(base, control_wires=[1])

        assert op.adjoint() == ControlledOp2(qp.RX(-0.5, wires=0), [1])
        assert op.has_generator

        generator = qp.Projector([1], wires=1) @ qp.Hamiltonian([-0.5], [qp.PauliX(0)])
        qp.assert_equal(op.generator(), generator)

    def test_create_abstract_op(self):
        """Tests creating an abstract operator."""

        op = ControlledOp2(
            OneWireDynOp(Float, Wire[1]),
            control_wires=Wire[2],
            work_wires=Wire[0],
            control_values=Bool[2],
        )
        assert op.control_wires == Wire[2]
        assert op.target_wires == Wire[1]
        assert op.control_values == Bool[2]
        assert op.work_wires == Wire[0]
        assert op.wires == Wire[3]

        op = ControlledOp2(OneWireDynOp(Float, Wire[1]), Wire[2], control_values=[0, 1])
        assert qp.math.allclose(op.control_values, [0, 1])

    def test_create_controlled_op2(self):
        """Tests qp.ctrl on Operator2 creates a ControlledOp2."""

        base = OneWireDynOp(0.5, wires=[0])
        op = qp.ctrl(base, control=[1], control_values=0)
        assert isinstance(op, ControlledOp2)
        assert op.base is base
        assert op.control_values.tolist() == [False]

    @pytest.mark.parametrize(
        "copy_fn", (copy.copy, copy.deepcopy, lambda obj: pickle.loads(pickle.dumps(obj)))
    )
    @pytest.mark.parametrize(
        "base", [DynOp(0.5, 0), qp.prod(qp.X(0), qp.X(1)), qp.ctrl(qp.X(0), 1), qp.ctrl(qp.H(0), 1)]
    )
    def test_copy_roundtrip(self, copy_fn, base):
        """Copying and pickling preserve the wrapped operation and work wires."""
        op = ControlledOp2(base, control_wires=2, work_wires=[3])
        qp.assert_equal(copy_fn(op), op)

    @pytest.mark.capture
    def test_control_values_traced(self):
        """Tests that control values can be traced."""

        import jax

        def circ(cvals):
            qp.ctrl(qp.H(0), control=[1, 2], control_values=cvals)
            qp.ctrl(qp.CH([0, 1]), control=[2, 3], control_values=cvals)
            op = qp.ctrl(qp.H(0), control=[1, 2], control_values=cvals)
            qp.ctrl(op, control=[3, 4], control_values=[0, 1])
            op2 = qp.ctrl(qp.H(0), control=[1, 2], control_values=[1, 0])
            qp.ctrl(op2, control=[3, 4], control_values=cvals)
            qp.ctrl(qp.H(0), control=[1, 2], control_values=[True, cvals[0]])
            qp.ctrl(qp.H(0), control=[1, 2], control_values=[cvals[0], True])

        jaxpr = jax.make_jaxpr(circ)(jax.numpy.array([True, False]))
        tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts, jax.numpy.array([False, True]))
        assert tape.operations == [
            qp.ctrl(qp.H(0), control=[1, 2], control_values=[0, 1]),
            qp.ctrl(qp.H(1), control=[2, 3, 0], control_values=[0, 1, 1]),
            qp.ctrl(qp.H(0), control=[3, 4, 1, 2], control_values=[0, 1, 0, 1]),
            qp.ctrl(qp.H(0), control=[3, 4, 1, 2], control_values=[0, 1, 1, 0]),
            qp.ctrl(qp.H(0), control=[1, 2], control_values=[1, 0]),
            qp.ctrl(qp.H(0), control=[1, 2], control_values=[0, 1]),
        ]


special_par_op_decomps = [
    (qp.RZ(0.123, 0), [1], "to_rz_mcx", qp.CRZ(0.123, [1, 0])),
    (qp.PhaseShift(0.123, 1), [0], "to_pauli_rot", qp.ControlledPhaseShift(0.123, [0, 1])),
    (qp.GlobalPhase(0.123), [0], "to_controlled_phaseshift", qp.PhaseShift(-0.123, 0)),
    (
        qp.GlobalPhase(0.123),
        [0, 1],
        "to_controlled_phaseshift",
        qp.ctrl(qp.PhaseShift(-0.123, 1), 0),
    ),
    (
        qp.GlobalPhase(0.123),
        [0, 1, 2],
        "to_controlled_phaseshift",
        qp.ctrl(qp.PhaseShift(-0.123, 2), [0, 1]),
    ),
]

custom_ctrl_op_decomps = [
    (qp.Identity(3), [0, 1, 2], "null_decomp", qp.Identity([0, 1, 2, 3])),
    *special_par_op_decomps,
]


class TestDecomposition:
    """Registered rules for controlled Operator2 instances."""

    def test_controlled_isingxx_basis_change(self):
        """ControlledOp2 preserves the change of basis in the IsingXX decomposition."""
        op = qp.ctrl(qp.IsingXX(0.123, wires=[0, 1]), control=2)
        change_of_basis = qp.change_op_basis(
            qp.CNOT(wires=[0, 1]),
            qp.RX(0.123, wires=[0]),
            qp.CNOT(wires=[0, 1]),
        )

        assert first_applicable_decomposition(op, "controlled(to_cnot_rx_cnot)") == [
            qp.ctrl(change_of_basis, control=2)
        ]

    def test_crz_decomposition(self):
        """CRZ uses two opposite half rotations and two CNOTs."""

        theta = 1.2
        op = qp.CRZ(np.array(theta), wires=[1, 0])
        decomp = first_applicable_decomposition(op, "to_rz_cnot")

        assert decomp == [
            qp.RZ(theta / 2, 0),
            qp.CNOT([1, 0]),
            qp.RZ(-theta / 2, 0),
            qp.CNOT([1, 0]),
        ]

        decomp_mat = qp.matrix(QuantumScript(decomp), wire_order=op.wires)
        assert qp.math.allclose(op.matrix(), decomp_mat)

    @pytest.mark.parametrize(
        "op, theta, wires",
        [
            (qp.ctrl(qp.RZ(np.array(1.2), 0), (1, 2, 3, 4)), 1.2, [1, 2, 3, 4, 0]),
            (qp.ctrl(qp.ctrl(qp.RZ(0.123, 0), 1), 2), 0.123, [2, 1, 0]),
        ],
    )
    def test_multi_controlled_rz_decomposition(self, op, theta, wires):
        """Direct and nested controls preserve wire order in the two MCX gates."""
        gates = first_applicable_decomposition(op, "to_rz_mcx")
        assert gates == [
            qp.RZ(theta / 2, 0),
            qp.MultiControlledX(wires),
            qp.RZ(-theta / 2, 0),
            qp.MultiControlledX(wires),
        ]
        assert qp.math.allclose(qp.matrix(gates, wire_order=wires), op.matrix())

    @pytest.mark.parametrize("base, controls, rule_name, expected", custom_ctrl_op_decomps)
    def test_decomposition_custom_ops(self, base, controls, rule_name, expected, tol):
        """The controlled rule implements the corresponding specialized gate."""
        op = qp.ctrl(base, control=controls)
        tape = QuantumScript(first_applicable_decomposition(op, rule_name))
        actual = qp.matrix(tape, wire_order=op.wires)
        assert np.allclose(actual, expected.matrix(wire_order=op.wires), atol=tol, rtol=0)

    @pytest.mark.parametrize("base, controls, rule_name, expected", special_par_op_decomps)
    def test_decomposition_custom_par_ops_broadcasted(
        self, base, controls, rule_name, expected, tol
    ):
        """Broadcasting preserves both controlled gate matrices."""
        angle = base.data[0]
        base = qp.ops.functions.bind_new_parameters(base, [np.array([angle, -angle])])
        op = qp.ctrl(base, control=controls)
        tape = QuantumScript(first_applicable_decomposition(op, rule_name))
        actual = qp.matrix(tape, wire_order=op.wires)
        matrix = expected.matrix(wire_order=op.wires)
        reference = np.stack([matrix, matrix.conj().T])
        assert actual.shape == reference.shape
        assert np.allclose(actual, reference, atol=tol, rtol=0)

    @pytest.mark.parametrize("base, controls, rule_name, expected", custom_ctrl_op_decomps)
    def test_control_on_zero_custom_ops(self, base, controls, rule_name, expected):
        """Zero controls flip the control wires around the specialized gate."""
        op = qp.ctrl(base, control=controls, control_values=[False] * len(controls))
        if isinstance(base, qp.Identity):
            gates = []
        elif isinstance(base, qp.GlobalPhase) and len(controls) == 1:
            gates = [qp.PhaseShift(base.data[0], controls[0]), base]
        else:
            flips = [qp.X(wire) for wire in controls]
            gates = [*flips, expected, *flips]

        assert first_applicable_decomposition(op, rule_name) == gates


class TestCtrl:
    """Tests for the ctrl transform."""

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("op", [qp.RX(0.123, wires=0), qp.RX])
    def test_empty_controls(self, op):
        """Empty controls return the original operator or callable."""
        assert qp.ctrl(op, control=[]) is op

    def test_empty_controls_queueing(self):
        """Empty controls apply the original operator exactly once."""
        with qp.queuing.AnnotatedQueue() as queue:
            base = qp.RX(0.123, wires=0)
            op = qp.ctrl(base, control=[])

        assert queue.queue == [op]
        qp.assert_equal(op, base)

    def test_sparse_qubit_unitary(self):
        """Test that the controlled sparse QubitUnitary works correctly"""
        data = sparse.csr_matrix(qp.Y.compute_matrix())
        op = qp.QubitUnitary(data, wires=2)
        c_op = qp.ctrl(op, 3)

        data_dense = data.toarray()
        op_dense = qp.QubitUnitary(data_dense, wires=2)
        c_op_dense = qp.ctrl(op_dense, 3)

        assert qp.math.allclose(c_op.sparse_matrix(), c_op_dense.matrix())

    def test_no_redundant_queue(self):
        """Controlling an existing unitary replaces the base in the queue."""
        with qp.queuing.AnnotatedQueue() as q:
            qp.ctrl(qp.QubitUnitary(np.eye(2), 0), 1)

        [op] = q.queue
        assert isinstance(op, ControlledOp2)
        assert isinstance(op.base, qp.QubitUnitary)

    def test_invalid_input_error(self):
        """Test that a ValueError is raised upon invalid inputs."""
        with pytest.raises(ValueError, match=r"<class 'int'> is not an Operator or callable."):
            qp.ctrl(1, control=2)

    def test_None_input_error(self):
        """Test that a special error is raised if the input is None."""

        with pytest.raises(ValueError, match="apply ctrl to the output of a Subroutine"):
            qp.ctrl(None, control=2)

    def test_ctrl_barrier_queueing(self):
        """Test that a ctrl Barrier is queued where the ctrl happens."""

        with qp.queuing.AnnotatedQueue() as q:
            op = qp.Barrier()
            qp.X(0)
            qp.ctrl(op, [1])

        assert len(q.queue) == 2
        assert q.queue[0] == qp.X(0)
        assert q.queue[1] == qp.Barrier()

    def test_nested_controls(self):
        """Flattening three controls keeps the outer wires first and queues only the result."""
        with qp.queuing.AnnotatedQueue() as queue:
            inner = qp.ctrl(qp.S(0), control=1)
            middle = qp.ctrl(inner, control=2, control_values=0)
            op = qp.ctrl(middle, control=3)

        [queued] = queue.queue
        assert queued is op
        assert op.base == qp.S(0)
        assert op.control_wires == Wires([3, 2, 1])
        assert op.control_values.tolist() == [True, False, True]

    @pytest.mark.parametrize(
        "inner_work_wires, inner_type, outer_work_wires, outer_type, expected_type",
        [
            # Only one side has work wires: its type wins, regardless of the other
            # (wireless, hence irrelevant) side's type.
            ([], "borrowed", [5], "zeroed", "zeroed"),
            ([5], "zeroed", [], "borrowed", "zeroed"),
            # Both sides have work wires: "borrowed" poisons the result, else "zeroed".
            ([5], "borrowed", [6], "zeroed", "borrowed"),
            ([5], "zeroed", [6], "borrowed", "borrowed"),
            # Neither side has any work wires: falls back to the type being newly applied
            # (outer). Must not spuriously flip a "borrowed" default to "zeroed" (#8718) nor
            # collapse an explicit "zeroed" down to "borrowed".
            ([], "borrowed", [], "borrowed", "borrowed"),
            ([], "borrowed", [], "zeroed", "zeroed"),
        ],
    )
    def test_nested_controls_work_wires(
        self, inner_work_wires, inner_type, outer_work_wires, outer_type, expected_type
    ):
        """Tests that nested ``ctrl`` wraps merge work wire types via ``resolve_work_wire_type``
        the same way as a single wrap that already specifies both sets of work wires."""

        op = qp.ctrl(
            qp.ctrl(
                qp.H(0), control=[1, 2], work_wires=inner_work_wires, work_wire_type=inner_type
            ),
            control=[3, 4],
            work_wires=outer_work_wires,
            work_wire_type=outer_type,
        )
        assert op.work_wires == Wires(outer_work_wires + inner_work_wires)
        assert op.work_wire_type == expected_type

    @pytest.mark.parametrize(
        "controlled, base",
        [
            (qp.CRX(0.123, [1, 0]), qp.RX(0.123, 0)),
            (qp.CRY(0.123, [1, 0]), qp.RY(0.123, 0)),
            (qp.CRZ(0.123, [1, 0]), qp.RZ(0.123, 0)),
            (qp.CRot(0.123, 0.234, 0.456, [1, 0]), qp.Rot(0.123, 0.234, 0.456, 0)),
            (qp.ControlledPhaseShift(0.123, [1, 0]), qp.PhaseShift(0.123, 0)),
            (qp.CNOT([1, 0]), qp.X(0)),
            (
                qp.ControlledQubitUnitary(qp.X.compute_matrix(), wires=[1, 0]),
                qp.QubitUnitary(qp.X.compute_matrix(), wires=0),
            ),
        ],
    )
    def test_nested_custom_controls(self, controlled, base):
        """Control a specialized gate twice and check the flattened base and control order."""
        op = qp.ctrl(qp.ctrl(controlled, control=2, control_values=0), control=3)
        assert isinstance(op, ControlledOp2)
        qp.assert_equal(op.base, base)
        assert op.control_wires == Wires([3, 2, 1])
        assert op.control_values.tolist() == [True, False, True]

    @pytest.mark.parametrize("work_wire_type", ["zeroed", "borrowed"])
    def test_qfunc_ctrl_forwards_work_wire_type(self, work_wire_type):
        """``qp.ctrl`` of a qfunc must pass ``work_wire_type`` to each inner operator."""

        def f():
            qp.X(0)
            qp.X(1)

        with qp.queuing.AnnotatedQueue() as q:
            qp.ctrl(f, control=[2, 3], work_wires=[4], work_wire_type=work_wire_type)()

        assert len(q.queue) == 2
        for i, op in enumerate(q.queue):
            assert op.base == qp.X(i)
            assert op.control_wires == Wires([2, 3])
            assert op.work_wire_type == work_wire_type
            assert op.work_wires == Wires([4])

    def test_correct_queued_operators(self):
        """Test that args and kwargs do not add operators to the queue."""

        with qp.queuing.AnnotatedQueue() as q:
            qp.ctrl(qp.QSVT, control=0)(qp.X(1), [qp.Z(1)])
            qp.ctrl(qp.QSVT(qp.X(1), [qp.Z(1)]), control=0)
        callable_op, instance_op = q.queue
        assert isinstance(callable_op, ControlledOp2)
        assert isinstance(callable_op.base, qp.QSVT)
        qp.assert_equal(callable_op, instance_op)

    def test_ctrl_on_abstract_controlled_op(self):
        """Tests that applying `ctrl` on abstract controlled op works."""

        op = qp.ctrl(DynOp(Float, Wire[2]), control=[0], control_values=1)
        assert isinstance(op, ControlledOp2)
        assert op.base == DynOp(Float, Wire[2])
        assert op.wires == Wire[3]
        assert op.control_wires == Wires([0])
        assert op.control_values.tolist() == [True]

        new_op = qp.ctrl(op, control=[3, 4], work_wires=[5])
        assert isinstance(new_op, ControlledOp2)
        assert new_op.base == DynOp(Float, Wire[2])
        assert new_op.wires == Wire[5]
        assert new_op.control_wires == Wires([3, 4, 0])
        assert qp.math.allclose(new_op.control_values, [1, 1, 1])
        assert new_op.work_wires == Wires([5])


unitaries = (
    qp.PauliX.compute_matrix(),
    qp.PauliY.compute_matrix(),
    qp.PauliZ.compute_matrix(),
    qp.Hadamard.compute_matrix(),
    np.array(
        [
            [1 + 2j, -3 + 4j],
            [3 + 4j, 1 - 2j],
        ]
    )
    * 30**-0.5,
)


class TestTapeExpansionWithControlled:
    """Expansion of controlled gates and quantum functions."""

    def test_control_on_zero_qfunc(self):
        """One pair of X gates around the entire function implements a zero control."""

        def make_ops():
            qp.RX(0.123, wires=0)
            qp.RY(0.456, wires=2)
            qp.RX(0.789, wires=0)
            qp.Rot(0.111, 0.222, 0.333, wires=2)
            qp.PauliX(wires=2)
            qp.PauliY(wires=4)
            qp.PauliZ(wires=0)

        with qp.queuing.AnnotatedQueue() as q_tape:
            qp.ctrl(make_ops, control=1, control_values=0)()

        tape = QuantumScript.from_queue(q_tape)

        expected = [
            qp.X(1),
            qp.CRX(0.123, [1, 0]),
            qp.CRY(0.456, [1, 2]),
            qp.CRX(0.789, [1, 0]),
            qp.CRot(0.111, 0.222, 0.333, [1, 2]),
            qp.CNOT([1, 2]),
            qp.CY([1, 4]),
            qp.CZ([1, 0]),
            qp.X(1),
        ]
        assert len(tape) == len(expected)
        assert tape[0] == tape[-1] == qp.X(1)
        [expanded], _ = decompose(
            tape, gate_set={"X", "RZ", "RY", "CNOT", "PhaseShift", "GlobalPhase"}
        )
        actual_matrix = qp.matrix(expanded, wire_order=[0, 1, 2, 3, 4])
        expected_matrix = qp.matrix(expected, wire_order=[0, 1, 2, 3, 4])
        assert qp.math.allclose(actual_matrix, expected_matrix)

    def test_adjoint_of_ctrl(self):
        """Tests that adjoint(qp.ctrl(fn)) and qp.ctrl(adjoint(fn)) are equivalent"""

        def my_op(a, b, c):
            qp.RX(a, wires=2)
            qp.RY(b, wires=3)
            qp.RZ(c, wires=0)

        with qp.queuing.AnnotatedQueue() as q1:
            # Execute controlled and adjoint version of my_op.
            cmy_op_dagger = qp.simplify(qp.adjoint(qp.ctrl(my_op, 5)))
            cmy_op_dagger(0.789, 0.123, c=0.456)
        tape1 = QuantumScript.from_queue(q1)

        with qp.queuing.AnnotatedQueue() as q2:
            # Execute adjoint and controlled version of my_op.
            cmy_op_dagger = qp.simplify(qp.ctrl(qp.adjoint(my_op), 5))
            cmy_op_dagger(0.789, 0.123, c=0.456)
        tape2 = QuantumScript.from_queue(q2)

        expected = [
            qp.CRZ(-0.456, wires=[5, 0]),
            qp.CRY(-0.123, wires=[5, 3]),
            qp.CRX(-0.789, wires=[5, 2]),
        ]
        expected_matrix = qp.matrix(expected, wire_order=[0, 1, 2, 3, 4, 5])

        [tape1], _ = decompose(tape1, max_expansion=1, gate_set=gate_sets.ROTATIONS_PLUS_CNOT)
        actual_matrix = qp.matrix(tape1, wire_order=[0, 1, 2, 3, 4, 5])
        assert qp.math.allclose(actual_matrix, expected_matrix)

        [tape2], _ = decompose(tape2, max_expansion=1, gate_set=gate_sets.ROTATIONS_PLUS_CNOT)
        actual_matrix = qp.matrix(tape2, wire_order=[0, 1, 2, 3, 4, 5])
        assert qp.math.allclose(actual_matrix, expected_matrix)

    def test_ctrl_with_qnode(self):
        """Compare a controlled quantum function with its explicit controlled gates."""
        dev = qp.device("default.qubit", wires=3)

        def my_ansatz(params):
            qp.RY(params[0], wires=0)
            qp.RY(params[1], wires=1)
            qp.CNOT(wires=[0, 1])
            qp.RX(params[2], wires=1)
            qp.RX(params[3], wires=0)
            qp.CNOT(wires=[1, 0])

        def controlled_ansatz(params):
            qp.CRY(params[0], wires=[2, 0])
            qp.CRY(params[1], wires=[2, 1])
            qp.Toffoli(wires=[2, 0, 1])
            qp.CRX(params[2], wires=[2, 1])
            qp.CRX(params[3], wires=[2, 0])
            qp.Toffoli(wires=[2, 1, 0])

        def circuit(ansatz, params):
            qp.RX(np.pi / 4.0, wires=2)
            ansatz(params)
            return qp.state()

        params = [0.123, 0.456, 0.789, 1.345]
        circuit1 = qp.qnode(dev)(partial(circuit, ansatz=qp.ctrl(my_ansatz, 2)))
        circuit2 = qp.qnode(dev)(partial(circuit, ansatz=controlled_ansatz))
        res1 = circuit1(params=params)
        res2 = circuit2(params=params)
        assert qp.math.allclose(res1, res2)

    def test_ctrl_within_ctrl(self):
        """Test using ctrl on a method that uses ctrl."""

        def ansatz(params):
            qp.RX(params[0], wires=0)
            qp.ctrl(qp.PauliX, control=0)(wires=1)
            qp.RX(params[1], wires=0)

        controlled_ansatz = qp.ctrl(ansatz, 2)

        with qp.queuing.AnnotatedQueue() as q_tape:
            controlled_ansatz([0.123, 0.456])

        tape = QuantumScript.from_queue(q_tape)
        [tape], _ = decompose(tape, max_expansion=1, gate_set=gate_sets.ROTATIONS_PLUS_CNOT)
        assert tape.circuit == [
            qp.CRX(0.123, wires=[2, 0]),
            qp.MultiControlledX(wires=[2, 0, 1]),
            qp.CRX(0.456, wires=[2, 0]),
        ]

    @pytest.mark.parametrize("ctrl_values", [[0, 0], [0, 1], [1, 0], [1, 1]])
    def test_multi_ctrl_values(self, ctrl_values):
        """One layer of controlled S flips only the zero controls around a phase shift."""
        controls = [3, 7]
        with qp.queuing.AnnotatedQueue() as queue:
            qp.ctrl(qp.S, control=controls, control_values=ctrl_values)(wires=0)
        tape = QuantumScript.from_queue(queue)
        [op] = tape.operations
        assert isinstance(op, ControlledOp2)
        [expanded], _ = decompose(tape, max_expansion=1, gate_set=gate_sets.ROTATIONS_PLUS_CNOT)
        flips = [qp.X(wire) for wire, value in zip(controls, ctrl_values, strict=True) if not value]
        phase = ControlledOp2(qp.PhaseShift(np.pi / 2, 0), controls)
        assert expanded.operations == [*flips, phase, *flips]

    def test_diagonal_ctrl(self):
        """Controlling the diagonal unitary constructor queues a single controlled gate."""
        diagonal = np.array([-1.0, 1.0j])
        with qp.queuing.AnnotatedQueue() as queue:
            qp.ctrl(qp.DiagonalQubitUnitary, 1)(diagonal, wires=0)
        [op] = queue.queue
        qp.assert_equal(op, ControlledOp2(qp.DiagonalQubitUnitary(diagonal, 0), 1))

    @pytest.mark.parametrize("M", unitaries)
    def test_qubit_unitary(self, M):
        """Expanding a controlled unitary preserves its matrix including the relative phase."""
        with qp.queuing.AnnotatedQueue() as queue:
            qp.ctrl(qp.QubitUnitary, 1)(M, wires=0)
        tape = QuantumScript.from_queue(queue)
        [op] = tape.operations
        qp.assert_equal(op, ControlledOp2(qp.QubitUnitary(M, 0), [1]))
        [expanded], _ = decompose(
            tape,
            max_expansion=3,
            gate_set=gate_sets.ROTATIONS_PLUS_CNOT,
            stopping_condition=lambda gate: not isinstance(gate, Controlled2),
        )
        assert op not in expanded.operations
        assert qp.math.allclose(qp.matrix(expanded, wire_order=[1, 0]), op.matrix())

    @pytest.mark.parametrize("M", unitaries)
    def test_controlled_qubit_unitary(self, M):
        """An additional control joins the existing control register after one step."""

        with qp.queuing.AnnotatedQueue() as q_tape:
            qp.ctrl(qp.ControlledQubitUnitary, 1)(M, wires=[2, 0])

        tape = QuantumScript.from_queue(q_tape)
        [tape], _ = decompose(
            tape,
            max_expansion=1,
            gate_set=gate_sets.ROTATIONS_PLUS_CNOT,
            stopping_condition=lambda op: not isinstance(op, Controlled2),
        )

        expected = [qp.ControlledQubitUnitary(M, wires=[1, 2, 0])]
        assert tape.circuit == expected

    def test_ctrl_qft(self):
        """Expansion of a controlled QFT preserves the Fourier transform on the active branch."""
        with qp.queuing.AnnotatedQueue() as queue:
            qp.ctrl(qp.QFT, 2)(wires=[0, 1])
        tape = QuantumScript.from_queue(queue)
        [op] = tape.operations
        assert isinstance(op, ControlledOp2)
        [expanded], _ = decompose(tape, max_expansion=2, gate_set=gate_sets.ROTATIONS_PLUS_CNOT)
        assert op not in expanded.operations
        assert qp.math.allclose(qp.matrix(expanded, wire_order=[2, 0, 1]), op.matrix())

    def test_ctrl_template_and_operations(self):
        """A controlled function applies the same control to a gate and a legacy template."""

        weights = np.ones([3, 2])

        def ansatz(weights, wires):
            qp.PauliX(wires=wires[0])
            qp.templates.BasicEntanglerLayers(weights, wires=wires)

        with qp.queuing.AnnotatedQueue() as q_tape:
            qp.ctrl(ansatz, 0)(weights, wires=[1, 2])

        tape = QuantumScript.from_queue(q_tape)
        [tape], _ = decompose(
            tape,
            max_expansion=1,
            gate_set=gate_sets.ROTATIONS_PLUS_CNOT,
            stopping_condition=lambda op: not isinstance(op, Controlled),
        )
        layer = [qp.ctrl(qp.RX(1.0, 1), 0), qp.ctrl(qp.RX(1.0, 2), 0), qp.ctrl(qp.X(2), [0, 1])]
        assert tape.operations == [qp.MultiControlledX([0, 1]), *layer, *layer, *layer]


@pytest.mark.parametrize("diff_method", ["backprop", "parameter-shift", "finite-diff"])
class TestCtrlTransformDifferentiation:
    """Tests for differentiation"""

    @pytest.mark.torch
    def test_torch(self, diff_method):
        """Test differentiation using torch"""
        import torch

        dev = qp.device("default.qubit", wires=2)
        init_state = torch.tensor(
            [1.0, -1.0], requires_grad=False, dtype=torch.complex128
        ) / np.sqrt(2)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(b):
            qp.StatePrep(init_state, wires=0)
            qp.ctrl(qp.RY, control=0)(b, wires=[1])
            return qp.expval(qp.PauliX(0))

        b = torch.tensor(0.123, requires_grad=True, dtype=torch.float64)
        loss = circuit(b)
        loss.backward()

        res = b.grad.detach()
        expected = np.sin(b.detach() / 2) / 2

        assert np.allclose(res, expected)

    @pytest.mark.jax
    @pytest.mark.parametrize("control_callable", [True, False])
    @pytest.mark.parametrize("jax_interface", ["auto", "jax"])
    def test_jax(self, diff_method, jax_interface, control_callable):
        """Test differentiation using JAX"""

        import jax

        jnp = jax.numpy

        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev, diff_method=diff_method, interface=jax_interface)
        def circuit(b):
            init_state = np.array([1.0, -1.0]) / np.sqrt(2)
            qp.StatePrep(init_state, wires=0)
            if control_callable:
                qp.ctrl(qp.RY, control=0)(b, wires=[1])
            else:
                qp.ctrl(qp.RY(b, wires=1), control=0)
            return qp.expval(qp.PauliX(0))

        b = jnp.array(0.123)
        res = jax.grad(circuit)(b)
        expected = np.sin(b / 2) / 2

        assert np.allclose(res, expected)
