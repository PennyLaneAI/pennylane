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
"""Unit tests for the SymbolicOp class of qubit operations"""

# pylint: disable=too-few-public-methods

from copy import copy

import pytest

import pennylane2 as qp
from pennylane2 import numpy as np
from pennylane2.core.operator import Operator
from pennylane2.ops.op_math import ScalarSymbolicOp, SymbolicOp
from pennylane2.wires import Wires


class TempScalar(ScalarSymbolicOp):
    """Temporary scalar symbolic op class."""

    _name = "TempScalar"

    @staticmethod
    def _matrix(scalar, mat):
        pass


class TempScalarCopy(ScalarSymbolicOp):
    """Copy of temporary scalar symbolic op class."""

    _name = "TempScalarCopy"

    @staticmethod
    def _matrix(scalar, mat):
        pass


def test_initialization():
    """Test initialization for a SymbolicOp"""
    base = Operator(6)

    op = SymbolicOp(base)

    assert op.base is base
    assert op.hyperparameters["base"] is base
    assert op.name == "Symbolic"


def test_copy():
    """Test that a copy can be rebound independently of the original."""
    param1 = 1.234
    base = Operator(param1, 6)
    op = SymbolicOp(base)

    copied_op = copy(op)

    assert copied_op.__class__ is op.__class__
    assert copied_op.data == (param1,)
    assert copied_op.base is not op.base

    copied_op = qp.ops.functions.bind_new_parameters(copied_op, (6.54,))

    assert copied_op.data == (6.54,)
    assert op.data == (param1,)


def test_map_wires():
    """Test the map_wires method."""
    base = Operator(6)
    op = SymbolicOp(base)
    # pylint: disable-next=protected-access
    op._pauli_rep = qp.pauli.PauliSentence({qp.pauli.PauliWord({6: "X"}): 1})
    wire_map = {6: 5}
    mapped_op = op.map_wires(wire_map=wire_map)
    assert op.wires == Wires(6)
    assert op.base.wires == Wires(6)
    assert mapped_op.wires == Wires(5)
    assert mapped_op.base.wires == Wires(5)
    assert mapped_op.pauli_rep is not op.pauli_rep
    assert mapped_op.pauli_rep == qp.pauli.PauliSentence({qp.pauli.PauliWord({5: "X"}): 1})


class TestProperties:
    """Test the properties of the symbolic op."""

    def test_data(self):
        """Test that the data property for symbolic ops is read-only."""
        x = np.array(1.234)

        base = Operator(x, 6)
        op = SymbolicOp(base)

        assert op.data == (x,)

        with pytest.raises(
            AttributeError, match="property 'data' of 'SymbolicOp' object has no setter"
        ):
            setattr(op, "data", (np.array(2.345),))

    def test_parameters(self):
        """Test parameter property is a list of the base's trainable parameters."""
        x = np.array(9.876)
        base = Operator(x, 7)
        op = SymbolicOp(base)
        assert op.parameters == [x]

    def test_num_params(self):
        """Test symbolic ops defer num-params to those of the base operator."""
        base = Operator(1.234, 3.432, 0.5490, 8.789453, wires=7)
        op = SymbolicOp(base)

        assert op.num_params == base.num_params == 4

    @pytest.mark.parametrize("has_mat", (True, False))
    def test_has_matrix(self, has_mat):
        """Test that a symbolic op has a matrix if its base has a matrix."""

        class DummyOp(Operator):
            has_matrix = has_mat

        base = DummyOp(7)
        op = SymbolicOp(base)
        assert op.has_matrix == has_mat

    def test_has_matrix_hamiltonian(self):
        """Test that it has a matrix if the base is a hamiltonian."""

        H = qp.Hamiltonian([1.0], [qp.PauliX(0)])
        op = TempScalar(H, 2)
        assert op.has_matrix

    @pytest.mark.parametrize("is_herm", (True, False))
    def test_is_hermitian(self, is_herm):
        """Test that symbolic op is hermitian if the base is hermitian."""

        class DummyOp(Operator):
            is_verified_hermitian = is_herm

        base = DummyOp(7)
        op = SymbolicOp(base)
        assert op.is_verified_hermitian == is_herm

    def test_map_wires(self):
        """Test that base wires can be set through the operator's private `_wires` property."""
        w = qp.wires.Wires(6)
        base = Operator(w)
        op = SymbolicOp(base)

        new_op = op.map_wires(wire_map={6: 8})

        assert new_op.wires == Wires(8)

    def test_num_wires(self):
        """Test that the number of wires is the length of the `wires` property, rather
        than the `num_wires` set by the base."""

        t = Operator(wires=(0, 1, 2))
        op = SymbolicOp(t)
        assert op.num_wires == 3

    def test_pauli_rep(self):
        """Test that pauli_rep is None by default"""
        base = Operator(6)
        op = SymbolicOp(base)
        assert op.pauli_rep is None

    def test_raise_error_with_mcm_input(self):
        """Test that symbolic ops of mid-circuit measurements are not supported."""
        mcm = qp.ops.MidMeasure(0)
        with pytest.raises(ValueError, match="Symbolic operators of mid-circuit"):
            _ = SymbolicOp(mcm)
        ppm = qp.ops.PauliMeasure("XY", wires=[0, 1])
        with pytest.raises(ValueError, match="Symbolic operators of mid-circuit"):
            _ = SymbolicOp(ppm)


class TestQueuing:
    """Test that Symbolic Operators queue and update base metadata."""

    def test_queuing(self):
        """Test symbolic op queues and updates base metadata."""
        with qp.queuing.AnnotatedQueue() as q:
            base = Operator(6)
            op = SymbolicOp(base)

        assert base not in q
        assert q.queue[0] is op
        assert len(q) == 1

    def test_queuing_base_defined_outside(self):
        """Test symbolic op queues without adding base to the queue if it isn't already in the queue."""

        base = Operator(7)
        with qp.queuing.AnnotatedQueue() as q:
            op = SymbolicOp(base)

        assert len(q) == 1
        assert q.queue[0] is op


class TestBatchingProperties:
    """Tests that the broadcasting properties are always defined for symbolic ops."""

    def test_ndim_params_with_batched_base(self):
        """Test that ``ndim_params`` can be accessed once the batch size is known."""
        base = qp.RX(np.array([1.2, 2.3, 3.4]), wires=0)
        op = SymbolicOp(base)

        assert op.batch_size == 3
        assert op.ndim_params == base.ndim_params

    def test_scalar_symbolic_op_ndim_params_with_batched_scalar(self):
        """Test that ``ndim_params`` reports the declared number of dimensions of the data."""
        base = qp.RX(1.2, wires=0)
        op = TempScalar(base, np.array([1.2, 2.3, 3.4]))

        assert op.batch_size == 3
        assert op.ndim_params == (0, 0)

    def test_scalar_symbolic_op_ndim_params_with_unbatched_scalar(self):
        """Test that ``ndim_params`` is not affected by inferring the batch size."""
        base = qp.RX(1.2, wires=0)
        op = TempScalar(base, 0.5)

        assert op.batch_size is None
        assert op.ndim_params == (0, 0)

    def test_scalar_symbolic_op_ndim_params_with_composite_base(self):
        """Test that the operands of a base without ``ndim_params`` provide the dimensions."""
        base = qp.s_prod(np.array([0.3, 0.8]), qp.Z(0)) + qp.Y(0)
        op = TempScalar(base, 0.5)

        assert op.batch_size == 2
        assert op.ndim_params == (0, 0)

    @pytest.mark.parametrize(
        "make_op, expected",
        [
            (lambda base: qp.exp(base, 0.5), (0, 0, 0)),
            (lambda base: qp.s_prod(0.5, base), (0, 0, 0)),
            (lambda base: qp.adjoint(base), (0, 0)),
            (lambda base: qp.pow(base, 2), (0, 0)),
        ],
    )
    def test_ndim_params_with_linear_combination_base(self, make_op, expected):
        """Test that a base setting ``ndim_params`` to ``None`` still reports a tuple.

        ``LinearCombination`` defines ``ndim_params = None`` at the class level, so an
        operator whose ``ndim_params`` is present but ``None`` must fall back to the
        dimensions of its data, just like an operator without the attribute.
        """
        base = qp.Hamiltonian([0.5, 1.5], [qp.Z(0), qp.I(0)])
        assert base.ndim_params is None

        op = make_op(base)
        assert op.ndim_params == expected
        assert isinstance(op.ndim_params, tuple)
        assert len(op.ndim_params) == len(op.data)

    def test_scalar_symbolic_op_ndim_params_with_batched_linear_combination_base(self):
        """Test that a batched combination keeps the scalar coefficient's dimension."""
        base = qp.Hamiltonian(np.array([0.5, 1.5]), [qp.Z(0), qp.I(0)])
        op = qp.exp(base, np.array([0.5, 0.8]))

        assert op.batch_size == 2
        assert op.ndim_params == (0, 0, 0)

    def test_ndim_params_with_matrix_observables_in_linear_combination(self):
        """Test that the dimensions follow the data of a combination with matrix observables."""
        matrix = np.array([[1.0, 0.0], [0.0, 1.0j]])
        base = qp.Hamiltonian([0.5], [qp.QubitUnitary(matrix, wires=0)])
        assert base.ndim_params is None

        # the data are the coefficient followed by the matrix of the observable
        assert tuple(qp.math.ndim(p) for p in base.data) == (0, 2)
        assert qp.exp(base, 0.5).ndim_params == (0, 0, 2)


class TestScalarSymbolicOp:
    """Tests for the ScalarSymbolicOp class."""

    def test_init(self):
        base = Operator(1.1, wires=[0])
        scalar = 2.2
        op = TempScalar(base, scalar)
        assert isinstance(op.scalar, float)
        assert op.scalar == 2.2
        assert op.data == (2.2, 1.1)

        base = Operator(1.1, wires=[0])
        scalar = [2.2, 3.3]
        op = TempScalar(base, scalar)
        assert isinstance(op.scalar, np.ndarray)
        assert np.all(op.scalar == [2.2, 3.3])
        assert np.all(op.data[0] == op.scalar)
        assert op.data[1] == 1.1

    def test_data(self):
        """Test that the data property is read-only."""
        op = TempScalar(Operator(1.1, wires=[0]), 2.2)
        assert op.scalar == 2.2
        assert op.data == (2.2, 1.1)

        with pytest.raises(
            AttributeError, match="property 'data' of 'TempScalar' object has no setter"
        ):
            setattr(op, "data", (3.3, 4.4))

    def test_hash(self):
        """Test that a hash correctly identifies ScalarSymbolicOps."""
        op0 = TempScalar(Operator(1.1, wires=[0]), 0.3)
        op1 = TempScalar(Operator(1.1, wires=[0]), 0.3)
        op2 = TempScalar(Operator(1.1, wires=[0]), 0.6)
        op3 = TempScalar(Operator(1.2, wires=[0]), 0.3)
        op4 = TempScalarCopy(Operator(1.1, wires=[0]), 0.3)
        assert hash(op0) == hash(op1)
        for second_op in [op2, op3, op4]:
            assert hash(op0) != hash(second_op)
