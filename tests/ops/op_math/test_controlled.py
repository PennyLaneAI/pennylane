# Copyright 2018-2022 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the legacy Controlled and ControlledOp wrappers."""

# pylint: disable=too-few-public-methods

import pickle
from copy import copy

import numpy as np
import pytest
from gate_data import CH, CNOT, CSWAP, ControlledPhaseShift, CRot3, CRotx, CRoty, CRotz, Toffoli
from scipy import sparse

import pennylane2 as qp
from pennylane2.core.operator import Operation, Operator
from pennylane2.core.qscript import QuantumScript
from pennylane2.decomposition import gate_sets
from pennylane2.decomposition.decomposition_rule import register_resources
from pennylane2.exceptions import DecompositionUndefinedError
from pennylane2.gradients import parameter_frequencies
from pennylane2.ops.op_math.controlled import Controlled, ControlledOp, ctrl
from pennylane2.transforms import _tape_decompose as decompose
from pennylane2.wires import Wires


class TempOperator(Operator):
    num_wires = 1


class TempOperation(Operation):
    num_wires = 1


class OpWithDecomposition(Operation):
    @staticmethod
    def compute_decomposition(*params, wires=None, **_):
        return [
            qp.Hadamard(wires=wires[0]),
            qp.S(wires=wires[1]),
            qp.RX(params[0], wires=wires[0]),
        ]


class TestControlledInheritance:
    """Test the inheritance structure modified through dynamic __new__ method."""

    def test_plain_operator(self):
        """Test when base directly inherits from Operator only inherits from Operator."""

        base = TempOperator(1.234, wires=0)
        op = Controlled(base, 46)

        assert isinstance(op, Controlled)
        assert isinstance(op, Operator)
        assert not isinstance(op, Operation)
        assert not isinstance(op, ControlledOp)

    def test_operation(self):
        """When the operation inherits from `Operation`, then a `ControlledOp` should
        be created instead and the Controlled should now have Operation functionality."""

        class CustomOp(Operation):
            num_wires = 1
            num_params = 1

        base = CustomOp(1.234, wires=0)
        op = Controlled(base, 47)

        assert type(op) is ControlledOp  # pylint: disable=unidiomatic-typecheck

        assert isinstance(op, Controlled)
        assert isinstance(op, Operator)
        assert isinstance(op, Operation)
        assert isinstance(op, ControlledOp)

    def test_controlledop_new(self):
        """Test that if a `ControlledOp` is directly requested, it is created
        even if the base isn't an operation."""

        base = TempOperator(1.234, wires=37)
        op = ControlledOp(base, 39)

        assert type(op) is ControlledOp  # pylint: disable=unidiomatic-typecheck

    @pytest.mark.parametrize(
        "base",
        [
            qp.ops.Prod(qp.X(0), qp.X(1)),
            qp.X(0) + qp.Y(1),
            2.0 * qp.X(0),
        ],
    )
    def test_pickle_roundtrip_composite_base(self, base):
        """Unpickling a plain Controlled calls __new__ without a base argument."""
        op = Controlled(base, control_wires=[2], work_wires=[3])
        assert op.__class__ is Controlled

        roundtripped = pickle.loads(pickle.dumps(op))
        qp.assert_equal(op, roundtripped)


class TestControlledInit:
    """Test the initialization process and standard properties."""

    temp_op = TempOperator(37)

    def test_nonparametric_ops(self):
        """Test pow initialization for a non parameteric operation."""

        op = Controlled(self.temp_op, (0, 1), control_values=[True, False], work_wires=38)

        assert op.base is self.temp_op
        assert op.hyperparameters["base"] is self.temp_op

        assert op.wires == Wires((0, 1, 37))

        assert op.control_wires == Wires((0, 1))
        assert op.hyperparameters["control_wires"] == Wires((0, 1))

        assert op.target_wires == Wires(37)

        assert op.control_values == [True, False]
        assert op.hyperparameters["control_values"] == [True, False]

        assert op.work_wires == Wires(38)

        assert op.name == "C(TempOperator)"

        assert op.num_params == 0
        assert op.parameters == []
        assert op.data == ()

        assert op.num_wires == 3

    def test_default_control_values(self):
        """Test assignment of default control_values."""
        op = Controlled(self.temp_op, (0, 1))
        assert op.control_values == [True, True]

    def test_zero_one_control_values(self):
        """Test assignment of provided control_values."""
        op = Controlled(self.temp_op, (0, 1), control_values=[0, 1])
        assert op.control_values == [False, True]

    @pytest.mark.parametrize("control_values", [True, False, 0, 1])
    def test_scalar_control_values(self, control_values):
        """Test assignment of provided control_values."""
        op = Controlled(self.temp_op, 0, control_values=control_values)
        assert op.control_values == [control_values]

    def test_tuple_control_values(self):
        """Test assignment of provided control_values."""
        op = Controlled(self.temp_op, (0, 1), control_values=(0, 1))
        assert op.control_values == [False, True]

    def test_non_boolean_control_values(self):
        """Test control values are converted to booleans."""
        op = Controlled(self.temp_op, (0, 1, 2), control_values=["", None, 5])
        assert op.control_values == [False, False, True]

    def test_control_values_wrong_length(self):
        """Test checking control_values length error."""
        with pytest.raises(ValueError, match="control_values should be the same length"):
            Controlled(self.temp_op, (0, 1), [True])

    def test_target_control_wires_overlap(self):
        """Test checking overlap of target wires and control_wires"""
        with pytest.raises(ValueError, match="The control wires must be different"):
            Controlled(self.temp_op, 37)

    def test_work_wires_overlap_target(self):
        """Test checking work wires are not in target wires."""
        with pytest.raises(ValueError, match="Work wires must be different"):
            Controlled(self.temp_op, 39, work_wires=37)

    def test_work_wires_overlap_control(self):
        """Test checking work wires are not in contorl wires."""
        with pytest.raises(ValueError, match="Work wires must be different."):
            Controlled(self.temp_op, control_wires=39, work_wires=39)

    def test_work_wire_type(self):
        """Tests that work_wire_type must be correct."""
        with pytest.raises(ValueError, match="work_wire_type must be either"):
            Controlled(self.temp_op, control_wires=39, work_wires=40, work_wire_type="foo")

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize(
        "base",
        [
            qp.ops.Prod(qp.X(0), qp.X(1), qp.X(2)),
            qp.X(0) + qp.Y(1),
        ],
    )
    def test_standard_validity_composite_base(self, base):
        """``assert_valid`` should pass for ``Controlled`` wrapping a CompositeOp."""
        op = Controlled(base, control_wires=[3, 4, 5], work_wires=[6, 7, 8])
        qp.testing.assert_valid(op)


class DummyHadamard(qp.operation.Operator):
    resource_keys = set({})
    num_wires = 1


class TestControlledProperties:
    """Test the properties of the ``Controlled`` symbolic operator."""

    def test_resource_params(self):
        """Tests that a controlled op has the correct resource params."""

        op = Controlled(
            DummyHadamard(wires=[0]),
            control_wires=[1, 2],
            control_values=[True, False],
            work_wires=[3],
        )
        assert op.resource_params == {
            "base_class": DummyHadamard,
            "base_params": {},
            "num_control_wires": 2,
            "num_zero_control_values": 1,
            "num_work_wires": 1,
            "work_wire_type": "borrowed",
        }

    def test_data(self):
        """Test that Controlled data is read-only."""

        x = np.array(1.234)

        base = qp.RX(x, wires=37)
        op = Controlled(base, (0, 1))

        assert op.data == (x,)

        with pytest.raises(
            AttributeError, match="property 'data' of 'ControlledOp' object has no setter"
        ):
            setattr(op, "data", (np.array(2.3454),))

    @pytest.mark.parametrize(
        "val, arr", ((4, [1, 0, 0]), (6, [1, 1, 0]), (1, [0, 0, 1]), (5, [1, 0, 1]))
    )
    def test_control_int(self, val, arr):
        """Test private `_control_int` property converts control_values to integer representation."""
        op = Controlled(TempOperator(5), (0, 1, 2), control_values=arr)
        assert op._control_int == val  # pylint: disable=protected-access

    @pytest.mark.parametrize("value", (True, False))
    def test_has_matrix(self, value):
        """Test that Controlled defers has_matrix to base operator."""

        class DummyOp(Operator):
            num_wires = 1
            has_matrix = value

        op = Controlled(DummyOp(1), 0)
        assert op.has_matrix is value

    @pytest.mark.parametrize(
        "base", (qp.RX(1.23, 0), qp.Rot(1.2, 2.3, 3.4, 0), qp.QubitUnitary([[0, 1], [1, 0]], 0))
    )
    def test_ndim_params(self, base):
        """Test that Controlled defers to base ndim_params"""

        op = Controlled(base, 1)
        assert op.ndim_params == base.ndim_params

    @pytest.mark.parametrize("cwires, cvalues", [(0, [0]), ([3, 0, 2], [1, 1, 0])])
    def test_has_decomposition_true_via_control_values(self, cwires, cvalues):
        """Test that Controlled claims `has_decomposition` to be true if there are
        any negated control values."""

        op = Controlled(TempOperation(0.2, wires=1), cwires, cvalues)
        assert op.has_decomposition is True

    def test_has_decomposition_true_via_base_has_ctrl_single_cwire(self):
        """Test that Controlled claims `has_decomposition` to be true if
        only one control wire is used and the base has a `_controlled` method."""

        class CustomOp(TempOperation):
            def _controlled(self, wire):
                return qp.CNOT([wire, self.wires[0]])

        op = Controlled(CustomOp(wires=1), 4)
        assert op.has_decomposition is True

    def test_has_decomposition_multicontrolled_special_unitary(self):
        """Test that a one qubit special unitary with any number of control
        wires has a decomposition."""
        op = Controlled(qp.RX(1.234, wires=0), (1, 2, 3, 4, 5))
        assert op.has_decomposition

    def test_has_decomposition_true_via_base_has_decomp(self):
        """Legacy Controlled can decompose when its base defines a decomposition."""
        op = Controlled(OpWithDecomposition(0.123, wires=[1, 3]), [0, 4])
        assert op.has_decomposition is True

    def test_has_decomposition_false_single_cwire(self):
        """Test that Controlled claims `has_decomposition` to be false if
        no path of decomposition would work, here we use a single control wire."""

        # all control values are 1, there is only one control wire but TempOperator does
        # not have `_controlled`, is not `PauliX`, doesn't have a ZYZ decomposition,
        # and reports `has_decomposition=False`
        op = Controlled(TempOperator(0.5, 1), 0)
        assert op.has_decomposition is False

    def test_has_decomposition_false_multi_cwire(self):
        """Test that Controlled claims `has_decomposition` to be false if
        no path of decomposition would work, here we use multiple control wires."""

        # all control values are 1, there are multiple control wires,
        # `TempOperator` is not `PauliX`, and reports `has_decomposition=False`
        op = Controlled(TempOperator(0.5, 1), [0, 5])
        assert op.has_decomposition is False

    @pytest.mark.parametrize("value", (True, False))
    def test_has_adjoint(self, value):
        """Test that Controlled defers has_adjoint to base operator."""

        class DummyOp(Operator):
            num_wires = 1
            has_adjoint = value

        op = Controlled(DummyOp(1), 0)
        assert op.has_adjoint is value

    @pytest.mark.parametrize("value", (True, False))
    def test_has_diagonalizing_gates(self, value):
        """Test that Controlled defers has_diagonalizing_gates to base operator."""

        class DummyOp(Operator):
            num_wires = 1
            has_diagonalizing_gates = value

        op = Controlled(DummyOp(1), 0)
        assert op.has_diagonalizing_gates is value

    @pytest.mark.parametrize("value", (True, False))
    def test_is_hermitian(self, value):
        """Test that Controlled defers `is_hermitian` to base operator."""

        class DummyOp(Operator):
            num_wires = 1
            is_verified_hermitian = value

        op = Controlled(DummyOp(1), 0)
        assert op.is_verified_hermitian is value

    @pytest.mark.parametrize("work_wire_type", ["zeroed", "borrowed"])
    def test_map_wires(self, work_wire_type):
        """Test that we can get and set private wires."""

        base = qp.IsingXX(1.234, wires=(0, 1))
        op = Controlled(base, (3, 4), work_wires=38, work_wire_type=work_wire_type)

        assert op.wires == Wires((3, 4, 0, 1))

        op = op.map_wires(wire_map={3: 37, 4: 39, 0: 40, 1: 42, 38: 43})

        assert op.base.wires == Wires((40, 42))
        assert op.control_wires == Wires((37, 39))
        assert op.work_wires == Wires(43)
        assert op.work_wire_type == work_wire_type


class TestControlledMiscMethods:
    """Test miscellaneous minor Controlled methods."""

    def test_repr(self):
        """Test __repr__ method."""
        assert repr(Controlled(qp.S(0), [1])) == "Controlled(S(0), control_wires=[1])"

        base = qp.S(0) + qp.T(1)
        op = Controlled(base, [2])
        assert repr(op) == "Controlled(S(0) + T(1), control_wires=[2])"

        op = Controlled(base, [2, 3], control_values=[True, False], work_wires=[4])
        assert (
            repr(op)
            == "Controlled(S(0) + T(1), control_wires=[2, 3], work_wires=[4], control_values=[True, False])"
        )

    def test_flatten_unflatten(self):
        """Tests the _flatten and _unflatten methods."""
        # pylint: disable=protected-access
        target = qp.S(0)
        control_wires = qp.wires.Wires((1, 2))
        control_values = (0, 0)
        work_wires = qp.wires.Wires(3)

        op = Controlled(target, control_wires, control_values=control_values, work_wires=work_wires)

        data, metadata = op._flatten()
        assert data[0] is target
        assert len(data) == 1

        assert metadata == (control_wires, control_values, work_wires, "borrowed")

        # make sure metadata is hashable
        assert hash(metadata)

        new_op = type(op)._unflatten(*op._flatten())
        qp.assert_equal(op, new_op)
        assert new_op._name == "C(S)"  # make sure initialization was called

    def test_copy(self):
        """Test that a copy of a controlled oeprator can have its parameters updated
        independently of the original operator."""

        param1 = 1.234
        base_wire = 37
        control_wires = [0, 1]
        base = qp.RX(param1, base_wire)
        op = Controlled(base, control_wires, control_values=[0, 1])

        copied_op = copy(op)

        assert copied_op.__class__ is op.__class__
        assert copied_op.control_wires == op.control_wires
        assert copied_op.control_values == op.control_values
        assert copied_op.data == (param1,)

        copied_op = qp.ops.functions.bind_new_parameters(copied_op, (6.54,))

        assert copied_op.data == (6.54,)
        assert op.data == (param1,)

    def test_label(self):
        """Test that the label method defers to the label of the base."""
        base = qp.U1(1.23, wires=0)
        op = Controlled(base, 37)

        assert op.label() == base.label()
        assert op.label(decimals=2) == base.label(decimals=2)
        assert op.label(base_label="hi") == base.label(base_label="hi")

    def test_label_matrix_param(self):
        """Test that the label method simply returns the label of the base and updates the cache."""
        U = np.eye(2)
        base = qp.QubitUnitary(U, wires=0)
        op = Controlled(base, [37, 39])

        cache = {"matrices": []}
        assert op.label(cache=cache) == base.label(cache=cache)
        assert cache["matrices"] == [U]

    def test_eigvals(self):
        """Test the eigenvalues against the matrix eigenvalues."""
        base = qp.IsingXX(1.234, wires=(0, 1))
        op = Controlled(base, (2, 3))

        mat = op.matrix()
        mat_eigvals = np.sort(qp.math.linalg.eigvals(mat))

        eigs = op.eigvals()
        sort_eigs = np.sort(eigs)

        assert qp.math.allclose(mat_eigvals, sort_eigs)

    def test_has_generator_true(self):
        """Test `has_generator` property carries over when base op defines generator."""
        base = qp.RX(0.5, 0)
        op = Controlled(base, (39, 40))

        assert op.has_generator is True

    def test_has_generator_false(self):
        """Test `has_generator` property carries over when base op does not define a generator."""
        base = qp.PauliX(0)
        op = Controlled(base, (39, 40))

        assert op.has_generator is False

    def test_generator(self):
        """Test that the generator is a tensor product of projectors and the base's generator."""

        base = qp.RZ(-0.123, wires=37)
        control_values = [0, 1]
        op = Controlled(base, (39, 40), control_values=control_values)

        base_gen, base_gen_coeff = qp.generator(base, format="prefactor")
        gen_tensor, gen_coeff = qp.generator(op, format="prefactor")

        assert base_gen_coeff == gen_coeff

        for wire, val in zip(op.control_wires, control_values):
            ob = list(op for op in gen_tensor.operands if op.wires == qp.wires.Wires(wire))
            assert len(ob) == 1
            assert ob[0].data == ([val],)

        ob = list(op for op in gen_tensor.operands if op.wires == base.wires)
        assert len(ob) == 1
        assert ob[0].__class__ is base_gen.__class__

        expected = qp.exp(op.generator(), 1j * op.data[0])
        assert qp.math.allclose(
            expected.matrix(wire_order=[37, 39, 40]), op.matrix(wire_order=[37, 39, 40])
        )

    def test_diagonalizing_gates(self):
        """Test that the Controlled diagonalizing gates is the same as the base diagonalizing gates."""
        base = qp.PauliX(0)
        op = Controlled(base, (1, 2))

        op_gates = op.diagonalizing_gates()
        base_gates = base.diagonalizing_gates()

        assert len(op_gates) == len(base_gates)

        for op1, op2 in zip(op_gates, base_gates):
            assert op1.__class__ is op2.__class__
            assert op1.wires == op2.wires

    def test_hash(self):
        """Test that hash(op) uniquely describes an op up to work wires."""

        base = qp.RY(1.2, wires=0)
        # different control wires
        op1 = Controlled(base, (1, 2), [0, 1])
        op2 = Controlled(base, (2, 1), [0, 1])
        assert hash(op1) != hash(op2)

        # different control values
        op3 = Controlled(base, (1, 2), [1, 0])
        assert hash(op1) != hash(op3)
        assert hash(op2) != hash(op3)

        # all variations on default control_values
        op4 = Controlled(base, (1, 2))
        op5 = Controlled(base, (1, 2), [True, True])
        op6 = Controlled(base, (1, 2), [1, 1])
        assert hash(op4) == hash(op5)
        assert hash(op4) == hash(op6)

        # work wires
        op7 = Controlled(base, (1, 2), [0, 1], work_wires=38)
        assert hash(op7) != hash(op1)


class TestControlledOperationProperties:
    """Test ControlledOp specific properties."""

    @pytest.mark.parametrize("gm", (None, "A", "F"))
    def test_grad_method(self, gm):
        """Check grad_method defers to that of the base operation."""

        class DummyOp(Operation):
            num_wires = 1
            grad_method = gm

        base = DummyOp(1)
        op = Controlled(base, 2)
        assert op.grad_method == gm

    @pytest.mark.parametrize(
        "base, expected",
        [
            (qp.RX(1.23, wires=0), [(0.5, 1.0)]),
            (qp.PhaseShift(-2.4, wires=0), [(1,)]),
            (qp.IsingZZ(-9.87, (0, 1)), [(0.5, 1.0)]),
            (qp.DoubleExcitationMinus(0.7, [0, 1, 2, 3]), [(0.5, 1.0)]),
        ],
    )
    def test_parameter_frequencies(self, base, expected):
        """Test parameter-frequencies against expected values."""

        op = Controlled(base, (4, 5))
        assert parameter_frequencies(op) == expected

    def test_parameter_frequencies_no_generator_error(self):
        """An error should be raised if the base doesn't have a generator."""
        base = TempOperation(1.234, 1)
        op = Controlled(base, 2)

        with pytest.raises(
            qp.operation.ParameterFrequenciesUndefinedError,
            match=r"does not have parameter frequencies",
        ):
            parameter_frequencies(op)

    def test_parameter_frequencies_multiple_params_error(self):
        """An error should be raised if the base has more than one parameter."""
        base = TempOperation(1.23, 2.234, 1)
        op = Controlled(base, (2, 3))

        with pytest.raises(
            qp.operation.ParameterFrequenciesUndefinedError,
            match=r"does not have parameter frequencies",
        ):
            parameter_frequencies(op)


class TestControlledSimplify:
    """Test qp.sum simplify method and depth property."""

    def test_depth_property(self):
        """Test depth property."""
        controlled_op = Controlled(qp.RZ(1.32, wires=0) + qp.Identity(wires=0), control_wires=1)
        assert controlled_op.arithmetic_depth == 2

    def test_simplify_method(self):
        """Test that the simplify method reduces complexity to the minimum."""
        controlled_op = Controlled(
            qp.RZ(1.32, wires=0) + qp.Identity(wires=0) + qp.RX(1.9, wires=1), control_wires=2
        )
        final_op = Controlled(
            qp.sum(qp.RZ(1.32, wires=0), qp.Identity(wires=0), qp.RX(1.9, wires=1)),
            control_wires=2,
        )
        simplified_op = controlled_op.simplify()

        assert isinstance(simplified_op, Controlled)
        for s1, s2 in zip(final_op.base.operands, simplified_op.base.operands):
            qp.assert_equal(s1, s2)

    def test_simplify_nested_controlled_ops(self):
        """Test the simplify method with nested control operations on different wires."""
        controlled_op = Controlled(Controlled(qp.Hadamard(0), 1), 2)
        final_op = Controlled(qp.Hadamard(0), [2, 1])
        simplified_op = controlled_op.simplify()
        qp.assert_equal(simplified_op, final_op)


class TestControlledQueuing:
    """Test that Controlled operators queue and update base metadata."""

    def test_queuing(self):
        """Test that `Controlled` is queued upon initialization and updates base metadata."""
        with qp.queuing.AnnotatedQueue() as q:
            base = qp.Rot(1.234, 2.345, 3.456, wires=2)
            op = Controlled(base, (0, 1))

        assert base not in q
        qp.assert_equal(q.queue[0], op)

    def test_queuing_base_defined_outside(self):
        """Test that base isn't added to queue if its defined outside the recording context."""

        base = qp.IsingXX(1.234, wires=(0, 1))
        with qp.queuing.AnnotatedQueue() as q:
            op = Controlled(base, (37, 39))

        assert len(q) == 1
        assert q.queue[0] is op


base_num_control_mats = [
    (qp.PauliX(37), 1, CNOT),
    (qp.PauliX(37), 2, Toffoli),
    (qp.CNOT([37, 39]), 1, Toffoli),
    (qp.SWAP((37, 39)), 1, CSWAP),
    (qp.Hadamard(37), 1, CH),
    (qp.RX(1.234, 39), 1, CRotx(1.234)),
    (qp.RY(-0.432, 37), 1, CRoty(-0.432)),
    (qp.RZ(6.78, 37), 1, CRotz(6.78)),
    (qp.Rot(1.234, -0.432, 9.0, 37), 1, CRot3(1.234, -0.432, 9.0)),
    (qp.PhaseShift(1.234, wires=37), 1, ControlledPhaseShift(1.234)),
]


class TestMatrix:
    """Tests of Controlled.matrix and Controlled.sparse_matrix"""

    def test_correct_matrix_dimensions_with_batching(self):
        """Test batching returns a matrix of the correct dimensions"""

        x = np.array([1.0, 2.0, 3.0])
        base = qp.RX(x, 0)
        op = Controlled(base, 1)
        matrix = op.matrix()
        assert matrix.shape == (3, 4, 4)

    @pytest.mark.parametrize("base, num_control, mat", base_num_control_mats)
    def test_matrix_compare_with_gate_data(self, base, num_control, mat):
        """Test the matrix against matrices provided by `gate_data` file."""
        op = Controlled(base, list(range(num_control)))
        assert qp.math.allclose(op.matrix(), mat)

    def test_aux_wires_included(self):
        """Test that matrix expands to have identity on work wires."""

        base = qp.PauliX(1)
        op = Controlled(
            base,
            0,
            work_wires=38,
        )
        mat = op.matrix()
        assert mat.shape == (4, 4)

    def test_wire_order(self):
        """Test that the ``wire_order`` keyword argument alters the matrix as expected."""
        base = qp.RX(-4.432, wires=1)
        op = Controlled(base, 0)

        method_order = op.matrix(wire_order=(1, 0))
        function_order = qp.math.expand_matrix(op.matrix(), op.wires, (1, 0))

        assert qp.math.allclose(method_order, function_order)

    @pytest.mark.parametrize("control_values", ([0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]))
    def test_control_values(self, control_values):
        """Test that the matrix with specified control_values is the same as using PauliX flips
        to reverse the control values."""
        control_wires = (0, 1, 2)

        base = qp.RX(3.456, wires=3)
        op = Controlled(base, control_wires, control_values=control_values)

        mat = op.matrix()
        with qp.queuing.AnnotatedQueue() as q:
            # pylint: disable-next=expression-not-assigned
            [qp.PauliX(w) for w, val in zip(control_wires, control_values) if not val]
            Controlled(base, control_wires, control_values=[1, 1, 1])
            # pylint: disable-next=expression-not-assigned
            [qp.PauliX(w) for w, val in zip(control_wires, control_values) if not val]
        tape = qp.tape.QuantumScript.from_queue(q)
        decomp_mat = qp.matrix(tape, wire_order=op.wires)

        assert qp.math.allclose(mat, decomp_mat)

    def test_sparse_matrix_base_defines(self):
        """Check that an op that defines a sparse matrix has it used in the controlled
        sparse matrix."""

        Hmat = (1.0 * qp.PauliX(0)).sparse_matrix()
        H_sparse = qp.SparseHamiltonian(Hmat, wires=12)
        op = Controlled(H_sparse, 37)

        sparse_mat = op.sparse_matrix()
        assert isinstance(sparse_mat, sparse.csr_matrix)
        assert qp.math.allclose(sparse_mat.toarray(), op.matrix())
        assert op.has_sparse_matrix

    @pytest.mark.parametrize("control_values", ([0, 0, 0], [0, 1, 0], [0, 1, 1], [1, 1, 1]))
    def test_sparse_matrix_only_matrix_defined(self, control_values):
        """Check that an base doesn't define a sparse matrix but defines a dense matrix
        still provides a controlled sparse matrix."""
        control_wires = (0, 1, 2)
        base = qp.U2(1.234, -3.2, wires=3)
        op = Controlled(base, control_wires, control_values=control_values)

        sparse_mat = op.sparse_matrix()
        assert isinstance(sparse_mat, sparse.csr_matrix)
        assert qp.math.allclose(op.sparse_matrix().toarray(), op.matrix())
        assert op.has_sparse_matrix

    def test_sparse_matrix_wire_order(self):
        """Check if the user requests specific wire order, sparse_matrix() returns the same as matrix()."""
        control_wires = (0, 1, 2)
        base = qp.U2(1.234, -3.2, wires=3)
        op = Controlled(base, control_wires)

        op_sparse = op.sparse_matrix(wire_order=[3, 2, 1, 0])
        op_dense = op.matrix(wire_order=[3, 2, 1, 0])

        assert qp.math.allclose(op_sparse.toarray(), op_dense)

    def test_no_matrix_defined_sparse_matrix_error(self):
        """Check that if the base gate defines neither a sparse matrix nor a dense matrix, a
        SparseMatrixUndefined error is raised."""

        base = TempOperator(1)
        op = Controlled(base, 2)
        assert not op.has_sparse_matrix

        with pytest.raises(qp.operation.SparseMatrixUndefinedError):
            op.sparse_matrix()

    def test_sparse_matrix_format(self):
        """Test format keyword determines output type of sparse matrix."""
        base = qp.PauliX(0)
        op = Controlled(base, 1)

        lil_mat = op.sparse_matrix(format="lil")
        assert isinstance(lil_mat, sparse.lil_matrix)


class TestDecomposition:
    """Test decomposition of Controlled."""

    def test_legacy_controlled_decomposition(self):
        """Legacy Controlled applies control to each operation in the base decomposition."""
        op = qp.ctrl(OpWithDecomposition(0.123, wires=[0, 1]), control=2)

        assert op.decomposition() == [
            ctrl(qp.H(0), control=2),
            ctrl(qp.S(wires=1), control=2),
            ctrl(qp.RX(0.123, wires=0), control=2),
        ]

    def test_decomposition_undefined(self):
        """Tests error raised when decomposition is undefined"""
        op = Controlled(TempOperator(0), (1, 2))
        with pytest.raises(DecompositionUndefinedError):
            op.decomposition()

    def test_control_on_zero(self):
        """Test decomposition applies PauliX gates to flip any control-on-zero wires."""

        control_wires = (0, 1, 2)
        control_values = [True, False, False]

        base = TempOperator(37)
        op = Controlled(base, control_wires, control_values)

        decomp = op.decomposition()

        qp.assert_equal(decomp[0], qp.PauliX(1))
        qp.assert_equal(decomp[1], qp.PauliX(2))

        assert isinstance(decomp[2], Controlled)
        assert decomp[2].control_values == [True, True, True]

        qp.assert_equal(decomp[3], qp.PauliX(1))
        qp.assert_equal(decomp[4], qp.PauliX(2))


class TestArithmetic:
    """Test arithmetic decomposition methods."""

    control_wires = qp.wires.Wires((3, 4))
    work_wires = qp.wires.Wires(38)
    control_values = [True, False]

    def test_adjoint(self):
        """Test the adjoint method for Controlled Operators."""

        class DummyOp(Operator):
            num_wires = 1

            def adjoint(self):
                return DummyOp("adjointed", self.wires)

        base = DummyOp("basic", 2)
        op = Controlled(base, self.control_wires, self.control_values, self.work_wires)

        adj_op = op.adjoint()
        assert isinstance(adj_op, Controlled)
        assert adj_op.base.parameters == ["adjointed"]

        assert adj_op.control_wires == self.control_wires
        assert adj_op.control_values == self.control_values
        assert adj_op.work_wires == self.work_wires

    @pytest.mark.parametrize("z", (2, -1, 0.5))
    def test_pow(self, z):
        """Test the pow method for Controlled Operators."""

        class DummyOp(Operator):
            num_wires = 1

            def pow(self, z):
                return [DummyOp(z, self.wires)]

        base = DummyOp(wires=0)
        op = Controlled(base, self.control_wires, self.control_values, self.work_wires)

        pow_op = op.pow(z)[0]
        assert isinstance(pow_op, Controlled)
        assert pow_op.base.parameters == [z]

        assert pow_op.control_wires == self.control_wires
        assert pow_op.control_values == self.control_values
        assert pow_op.work_wires == self.work_wires


@pytest.mark.parametrize("diff_method", ["backprop", "parameter-shift", "finite-diff"])
class TestDifferentiation:
    """Gradients of an explicitly constructed legacy Controlled operation."""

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
            Controlled(qp.RY(b, wires=1), control_wires=0)
            return qp.expval(qp.PauliX(0))

        b = torch.tensor(0.123, requires_grad=True, dtype=torch.float64)
        loss = circuit(b)
        loss.backward()

        res = b.grad.detach()
        expected = np.sin(b.detach() / 2) / 2

        assert np.allclose(res, expected)


class TestControlledSupportsBroadcasting:
    """Test that the Controlled version of qubit operations with the ``supports_broadcasting`` attribute
    actually support broadcasting."""

    single_scalar_single_wire_ops = [
        "RX",
        "RY",
        "RZ",
        "PhaseShift",
        "U1",
    ]

    single_scalar_multi_wire_ops = [
        "ControlledPhaseShift",
        "CRX",
        "CRY",
        "CRZ",
        "IsingXX",
        "IsingYY",
        "IsingZZ",
        "IsingXY",
        "SingleExcitation",
        "SingleExcitationPlus",
        "SingleExcitationMinus",
        "DoubleExcitation",
        "DoubleExcitationPlus",
        "DoubleExcitationMinus",
        "OrbitalRotation",
        "FermionicSWAP",
    ]

    two_scalar_single_wire_ops = [
        "U2",
    ]

    three_scalar_single_wire_ops = [
        "Rot",
        "U3",
    ]

    three_scalar_multi_wire_ops = [
        "CRot",
    ]

    # When adding an operation to the following list, you
    # actually need to write a new test!
    separately_tested_ops = [
        "QubitUnitary",
        "ControlledQubitUnitary",
        "PauliRot",
        "MultiRZ",
        "StatePrep",
        "AmplitudeEmbedding",
        "AngleEmbedding",
        "IQPEmbedding",
        "QAOAEmbedding",
    ]

    @pytest.mark.parametrize("name", single_scalar_single_wire_ops)
    def test_controlled_of_single_scalar_single_wire_ops(self, name):
        """Test that a Controlled operation whose base is a single-scalar-parameter operations
        on a single wire marked as supporting parameter broadcasting actually do support broadcasting.
        """
        par = np.array([0.25, 2.1, -0.42])
        wires = [44]

        cls = getattr(qp, name)
        base = cls(par, wires=wires)
        op = Controlled(base, 45)

        mat = op.matrix()
        single_mats = [Controlled(cls(p, wires=wires), 45).matrix() for p in par]

        assert qp.math.allclose(mat, single_mats)

    @pytest.mark.parametrize("name", single_scalar_multi_wire_ops)
    def test_controlled_single_scalar_multi_wire_ops(self, name):
        """Test that a Controlled operation whose base is a single-scalar-parameter operations
        on multiple wires marked as supporting parameter broadcasting actually do support broadcasting.
        """
        par = np.array([0.25, 2.1, -0.42])
        cls = getattr(qp, name)

        # Provide up to 6 wires and take as many as the class requires
        # This assumes that the class does *not* have `num_wires=None`
        wires = [44, 5, 41, 48, 1, 9][: cls.num_wires]
        base = cls(par, wires=wires)
        op = Controlled(base, 45)

        mat = op.matrix()
        single_mats = [Controlled(cls(p, wires=wires), 45).matrix() for p in par]

        assert qp.math.allclose(mat, single_mats)

    @pytest.mark.parametrize("name", two_scalar_single_wire_ops)
    def test_controlled_two_scalar_single_wire_ops(self, name):
        """Test that a Controlled operation whose base is a two-scalar-parameter operations
        on a single wire marked as supporting parameter broadcasting actually do support broadcasting.
        """
        par = (np.array([0.25, 2.1, -0.42]), np.array([-6.2, 0.12, 0.421]))
        wires = [44]

        cls = getattr(qp, name)
        base = cls(*par, wires=wires)
        op = Controlled(base, 45)

        mat = op.matrix()
        single_pars = [tuple(p[i] for p in par) for i in range(3)]
        single_mats = [Controlled(cls(*p, wires=wires), 45).matrix() for p in single_pars]

        assert qp.math.allclose(mat, single_mats)

    @pytest.mark.parametrize("name", three_scalar_single_wire_ops)
    def test_controlled_three_scalar_single_wire_ops(self, name):
        """Test that a Controlled operation whose base is a three-scalar-parameter operations
        on a single wire marked as supporting parameter broadcasting actually do support broadcasting.
        """
        par = (
            np.array([0.25, 2.1, -0.42]),
            np.array([-6.2, 0.12, 0.421]),
            np.array([0.2, 1.1, -5.2]),
        )
        wires = [44]

        cls = getattr(qp, name)
        base = cls(*par, wires=wires)
        op = Controlled(base, 45)

        mat = op.matrix()
        single_pars = [tuple(p[i] for p in par) for i in range(3)]
        single_mats = [Controlled(cls(*p, wires=wires), 45).matrix() for p in single_pars]

        assert qp.math.allclose(mat, single_mats)

    @pytest.mark.parametrize("name", three_scalar_multi_wire_ops)
    def test_controlled_three_scalar_multi_wire_ops(self, name):
        """Test that a Controlled operation whose base is a three-scalar-parameter operations
        on multiple wires marked as supporting parameter broadcasting actually do support broadcasting.
        """
        par = (
            np.array([0.25, 2.1, -0.42]),
            np.array([-6.2, 0.12, 0.421]),
            np.array([0.2, 1.1, -5.2]),
        )
        wires = [44, 214]

        cls = getattr(qp, name)
        base = cls(*par, wires=wires)
        op = Controlled(base, 45)

        mat = op.matrix()
        single_pars = [tuple(p[i] for p in par) for i in range(3)]
        single_mats = [Controlled(cls(*p, wires=wires), 45).matrix() for p in single_pars]

        assert qp.math.allclose(mat, single_mats)

    @pytest.mark.pl2do(reason="PL 2.0: Parameter broadcasting will be re-visited.")
    def test_controlled_diagonal_qubit_unitary(self):
        """Test that a Controlled operation whose base is a DiagonalQubitUnitary, which is marked
        as supporting parameter broadcasting, actually does support broadcasting."""
        diag = np.array([[1j, 1, 1, -1j], [-1j, 1j, 1, -1], [1j, -1j, 1.0, -1]])
        wires = [37, 5]

        base = qp.DiagonalQubitUnitary(diag, wires=wires)
        op = Controlled(base, 45)

        mat = op.matrix()
        single_mats = [
            Controlled(qp.DiagonalQubitUnitary(d, wires=wires), 45).matrix() for d in diag
        ]

        assert qp.math.allclose(mat, single_mats)

    @pytest.mark.parametrize("pauli_word, wires", [("XYZ", [0, 13, 1]), ("II", [1, 5]), ("X", [7])])
    def test_controlled_pauli_rot(self, pauli_word, wires):
        """Test that a Controlled operation whose base is PauliRot, which is marked as supporting
        parameter broadcasting, actually does support broadcasting."""
        par = np.array([0.25, 2.1, -0.42])

        base = qp.PauliRot(par, pauli_word, wires=wires)
        op = Controlled(base, 45)

        mat = op.matrix()
        single_mats = [
            Controlled(qp.PauliRot(p, pauli_word, wires=wires), 45).matrix() for p in par
        ]

        assert qp.math.allclose(mat, single_mats)

    @pytest.mark.parametrize("wires", [[0, 13, 1], [1, 5], [7]])
    def test_controlled_multi_rz(self, wires):
        """Test that a Controlled operation whose base is MultiRZ, which is marked as supporting
        parameter broadcasting, actually does support broadcasting."""
        par = np.array([0.25, 2.1, -0.42])

        base = qp.MultiRZ(par, wires=wires)
        op = Controlled(base, 45)

        mat = op.matrix()
        single_mats = [Controlled(qp.MultiRZ(p, wires=wires), 45).matrix() for p in par]

        assert qp.math.allclose(mat, single_mats)

    @pytest.mark.parametrize(
        "state_, num_wires",
        [([1.0, 0.0], 1), ([0.5, -0.5j, 0.5, -0.5], 2), (np.ones(8) / np.sqrt(8), 3)],
    )
    def test_controlled_qubit_state_vector(self, state_, num_wires):
        """Test that StatePrep, which is marked as supporting parameter broadcasting,
        actually does support broadcasting."""

        state = np.array([state_])
        base = qp.StatePrep(state, wires=list(range(num_wires)))
        op = Controlled(base, 45)

        assert op.batch_size == 1
        qp.StatePrep.compute_decomposition(state, list(range(num_wires)))
        op.decomposition()

        state = np.array([state_] * 3)
        base = qp.StatePrep(state, wires=list(range(num_wires)))
        op = Controlled(base, 45)
        assert op.batch_size == 3
        qp.StatePrep.compute_decomposition(state, list(range(num_wires)))
        op.decomposition()

    @pytest.mark.parametrize(
        "state, num_wires",
        [([1.0, 0.0], 1), ([0.5, -0.5j, 0.5, -0.5], 2), (np.ones(8) / np.sqrt(8), 3)],
    )
    def test_controlled_amplitude_embedding(self, state, num_wires):
        """Test that AmplitudeEmbedding, which is marked as supporting parameter broadcasting,
        actually does support broadcasting."""

        features = np.array([state])
        base = qp.AmplitudeEmbedding(features, wires=list(range(num_wires)))
        op = Controlled(base, 45)
        assert op.batch_size == 1
        qp.AmplitudeEmbedding.compute_decomposition(features, list(range(num_wires)))
        op.decomposition()

        features = np.array([state] * 3)
        base = qp.AmplitudeEmbedding(features, wires=list(range(num_wires)))
        op = Controlled(base, 45)
        assert op.batch_size == 3
        qp.AmplitudeEmbedding.compute_decomposition(features, list(range(num_wires)))
        op.decomposition()

    @pytest.mark.parametrize(
        "angles, num_wires",
        [
            (np.array([[0.5], [2.1]]), 1),
            (np.array([[0.5, -0.5], [0.2, 1.5]]), 2),
            (np.ones((2, 5)), 5),
        ],
    )
    def test_controlled_angle_embedding(self, angles, num_wires):
        """Test that AngleEmbedding, which is marked as supporting parameter broadcasting,
        actually does support broadcasting."""

        base = qp.AngleEmbedding(angles, wires=list(range(num_wires)))
        op = Controlled(base, 45)
        assert op.batch_size == 2
        qp.AngleEmbedding.compute_decomposition(angles, list(range(num_wires)), rotation=qp.RX)
        op.decomposition()

    @pytest.mark.parametrize(
        "features, weights, num_wires, batch_size",
        [
            (np.array([[0.5], [2.1]]), np.array([[0.61], [0.3]]), 1, 2),
            (np.array([[0.5, -0.5], [0.2, 1.5]]), np.ones((2, 4, 3)), 2, 2),
            (np.array([0.5, -0.5, 0.2]), np.ones((3, 2, 6)), 3, 3),
        ],
    )
    def test_controlled_qaoa_embedding(self, features, weights, num_wires, batch_size):
        """Test that QAOAEmbedding, which is marked as supporting parameter broadcasting,
        actually does support broadcasting."""

        base = qp.QAOAEmbedding(features, weights, wires=list(range(num_wires)))
        op = Controlled(base, 45)
        assert op.batch_size == batch_size
        op.decomposition()


def test_ctrl_non_boolean_control_values():
    """Test that qp.ctrl converts control values using Python truth values."""
    op = qp.ctrl(TempOperator(37), (0, 1, 2), control_values=["", None, 5])
    assert op.control_values == [False, False, True]


class TestCtrl:
    """Public control dispatch for legacy operations."""

    @pytest.mark.usefixtures("enable_and_disable_capture")
    def test_empty_controls(self):
        """Empty controls preserve the original legacy operation."""
        op = TempOperation(wires=0)
        assert qp.ctrl(op, control=[]) is op

    def test_nested_controls(self):
        """Flattening a legacy controlled operation preserves mixed control values."""
        base = TempOperation(wires=0)
        inner = Controlled(base, control_wires=[1, 2], control_values=[0, 1])
        op = qp.ctrl(inner, control=3)
        assert op.base is base
        assert op.control_wires == Wires([3, 1, 2])
        assert op.control_values == [True, False, True]


class _Rot(Operation):
    """Legacy rotation with no special handling for controlled Rot gates."""


class TestTapeExpansionWithControlled:
    """Expansion of controlled legacy operations and templates."""

    @pytest.mark.parametrize(
        "op",
        [
            qp.ctrl(qp.ctrl(_Rot, 7), 3),  # nested control
            qp.ctrl(_Rot, [3, 7]),  # multi-wire control
        ],
    )
    def test_nested_ctrl(self, op, tol):
        """Tests that nested controlled ops are expanded correctly"""

        with qp.queuing.AnnotatedQueue() as q_tape:
            op(0.1, 0.2, 0.3, wires=0)

        tape = QuantumScript.from_queue(q_tape)

        @register_resources({qp.RZ: 2, qp.RY: 1}, name="rot_to_rz_ry_rz")
        def _rot_to_rz_ry_rz(phi, theta, omega, wires, **__):
            qp.RZ(phi, wires=wires)
            qp.RY(theta, wires=wires)
            qp.RZ(omega, wires=wires)

        qp.add_decomps(_Rot, _rot_to_rz_ry_rz)
        [tape], _ = decompose(tape, max_expansion=1, gate_set=gate_sets.ROTATIONS_PLUS_CNOT)

        assert tape.circuit == [
            qp.ctrl(qp.RZ(0.1, 0), control=[3, 7]),
            qp.ctrl(qp.RY(0.2, 0), control=[3, 7]),
            qp.ctrl(qp.RZ(0.3, 0), control=[3, 7]),
        ]

        [actual], _ = decompose(tape, gate_set=gate_sets.ROTATIONS_PLUS_CNOT)
        expected = qp.ctrl(qp.CRot(0.1, 0.2, 0.3, wires=[7, 0]), control=3)
        actual_mat = qp.matrix(actual, wire_order=[3, 7, 0])
        expected_mat = qp.matrix(expected, wire_order=[3, 7, 0])
        assert qp.math.allclose(actual_mat, expected_mat, atol=tol, rtol=0)

    def test_ctrl_template(self):
        """A legacy entangler template expands into three controlled layers."""
        weights = np.ones([3, 2])
        with qp.queuing.AnnotatedQueue() as queue:
            qp.ctrl(qp.BasicEntanglerLayers, 2)(weights, wires=[0, 1])
        tape = QuantumScript.from_queue(queue)
        [expanded], _ = decompose(tape, max_expansion=1, gate_set=gate_sets.ROTATIONS_PLUS_CNOT)
        layer = [qp.ctrl(qp.RX(1.0, 0), 2), qp.ctrl(qp.RX(1.0, 1), 2), qp.ctrl(qp.X(1), [2, 0])]
        assert expanded.operations == layer * 3
