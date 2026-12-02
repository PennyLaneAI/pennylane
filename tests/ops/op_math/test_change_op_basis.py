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
"""
Unit tests for the ChangeOpBasis arithmetic class of qubit operations
"""

# pylint: disable=too-few-public-methods

import re
from functools import partial

import numpy as np
import pytest

import pennylane2 as qp
import pennylane2.numpy as qnp
from pennylane2.core.operator import abstractify
from pennylane2.core.operator.base import LegacyOperator, Operator1
from pennylane2.exceptions import DeviceError
from pennylane2.ops.op_math import ChangeOpBasis, change_op_basis
from pennylane2.ops.op_math.change_op_basis import _convert_to_prod, _validate_callable
from pennylane2.templates import Subroutine
from pennylane2.testing import assert_decomposable
from pennylane2.typing import Float, Wire
from pennylane2.wires import Wires
from tests.core.operator.operator2_utils import NonParametricOp

X, Y, Z = qp.PauliX, qp.PauliY, qp.PauliZ


class Z1(Operator1):

    def adjoint(self):
        return Z1(self.wires)


class X1(Operator1):

    def adjoint(self):
        return X1(self.wires)


class H1(Operator1):

    def adjoint(self):
        return H1(self.wires)


class CNOT1(Operator1):

    def adjoint(self):
        return CNOT1(self.wires)


class RX1(Operator1):

    def adjoint(self):
        return RX1(self.data[0], self.wires)


class S1(Operator1):

    num_wires = 1

    @staticmethod
    def compute_matrix():
        return np.diag([1, 1j])


ops = (
    (Z1(0), X1(0), Z1(0)),
    (H1(wires=0), Z1(wires=0), H1(wires=0)),
    (CNOT1(wires=[0, 1]), RX1(1.23, wires=1), CNOT1(wires=[0, 1])),
)


class DummyOp(qp.core.Operator1):
    pass


@pytest.mark.usefixtures("disable_capture")
@pytest.mark.jax
def test_basic_validity():
    """Run basic validity checks on a change_op_basis operator."""
    op1 = qp.PauliZ(0)
    op2 = DummyOp(0)
    op3 = qp.PauliZ(0)
    op = qp.change_op_basis(op1, op2, op3)
    qp.testing.assert_valid(op)


def test_change_op_basis_callables():
    """Tests that partials can be provided to change_op_basis."""

    @partial(Subroutine, static_argnames="a", wire_argnames=("reg1", "reg2"))
    def f(a, reg1, reg2):
        qp.BasisState(np.zeros(len(reg2)), reg2)
        qp.QFT(reg1)
        qp.RX(a, reg1[0])

    def g(wires):
        qp.PauliX(wires[0])

    @partial(Subroutine, static_argnames="a", wire_argnames="reg1")
    def h(a, reg1):
        qp.adjoint(qp.RX)(a, reg1[0])
        qp.adjoint(qp.QFT)(reg1)
        qp.adjoint(qp.BasisState)(np.zeros(len(reg1)), reg1)

    cob = qp.change_op_basis(
        partial(f, 0.1, Wires([0]), Wires([1])),
        partial(g, Wires([0])),
        partial(h, 0.2, Wires([0])),
    )

    qp.assert_equal(cob.operands[2], f.operator(0.1, Wires([0]), Wires([1])))
    assert isinstance(cob.operands[1], qp.PauliX)
    qp.assert_equal(cob.operands[0], h.operator(0.2, Wires([0])))


def test_change_op_basis_with_none():
    """Tests that, with capture disabled, the uncompute_op can be omitted."""

    @partial(Subroutine, static_argnames="a", wire_argnames=("reg1", "reg2"))
    def f(a, reg1, reg2):
        qp.BasisState(np.zeros(len(reg2)), reg2)
        qp.QFT(reg1)
        qp.RX(a, reg1[0])

    def g(wires):
        qp.PauliX(wires[0])

    cob = qp.change_op_basis(partial(f, 0.1, Wires([0]), Wires([1])), partial(g, Wires([0])))

    qp.assert_equal(cob.operands[2], f.operator(0.1, Wires([0]), Wires([1])))
    assert isinstance(cob.operands[1], qp.PauliX)
    qp.assert_equal(cob.operands[0], qp.adjoint(f)(0.1, Wires([0]), Wires([1])))


def test_convert_to_prod_raises():
    """Test that _convert_to_prod raises for inputs that are neither Operators nor Callables."""
    with pytest.raises(
        TypeError, match="The parameters to change_op_basis must be LegacyOperator or Callable"
    ):
        _convert_to_prod(5)


def test_change_op_basis_raises():
    """Tests that we appropriately raise from change_op_basis."""

    with pytest.raises(
        TypeError, match="The parameters to change_op_basis must be LegacyOperator or Callable"
    ):
        qp.change_op_basis("X", "Y")

    @partial(Subroutine, static_argnames="a", wire_argnames="reg1")
    def f(a, reg1):
        qp.adjoint(qp.RX)(a, reg1[0])

    with pytest.raises(
        TypeError,
        match="change_op_basis requires that Callable inputs have no unbound mandatory parameters",
    ):
        qp.change_op_basis(f, qp.X(0), qp.RX(0.1, 0))


@pytest.mark.capture
@pytest.mark.parametrize("position", range(3))
@pytest.mark.parametrize("invalid", ("X", 1, [0]))
def test_non_operator_capture(position, invalid):
    """Test that invalid operands fail before construction of the captured composite."""

    def circuit():
        operands = [qp.X(0), qp.Y(0), qp.X(0)]
        operands[position] = invalid
        qp.change_op_basis(*operands)

    with pytest.raises(TypeError, match="must be of type LegacyOperator"):
        qp.capture.make_plxpr(circuit)()


@pytest.mark.capture
@pytest.mark.parametrize("position", (0, 1))
def test_missing_required_operator_capture(position):
    """Test that only the uncompute operand may be None."""

    def circuit():
        operands = [qp.X(0), qp.Y(0)]
        operands[position] = None
        qp.change_op_basis(*operands)

    with pytest.raises(TypeError, match="must be of type LegacyOperator"):
        qp.capture.make_plxpr(circuit)()


@pytest.mark.capture
@pytest.mark.parametrize("position", range(3))
@pytest.mark.parametrize("kind", ("function", "partial", "operator_class"))
def test_callable_capture(position, kind):
    """Test that callables in every operand are rejected without running their bodies."""

    def quantum_function():
        raise AssertionError("The callable must not be executed.")

    invalid = {
        "function": quantum_function,
        "partial": partial(quantum_function),
        "operator_class": qp.X,
    }[kind]

    def circuit():
        operands = [qp.X(0), qp.Y(0), qp.X(0)]
        operands[position] = invalid
        qp.change_op_basis(*operands)

    with pytest.raises(TypeError, match=r"qp\.subcircuit"):
        qp.capture.make_plxpr(circuit)()


def test_change_op_basis_with_mixed_types():
    """Tests we can pass mixed types to change_op_basis."""

    @partial(Subroutine, static_argnames="a", wire_argnames=("reg1", "reg2"))
    def f(a, reg1, reg2):
        qp.BasisState(np.zeros(len(reg2)), reg2)
        qp.QFT(reg1)
        qp.RX(a, reg1[0])

    cob = qp.change_op_basis(partial(f, 0.1, Wires([0]), Wires([1])), qp.PauliX(0))

    qp.assert_equal(cob.operands[2], f.operator(0.1, Wires([0]), Wires([1])))
    assert isinstance(cob.operands[1], qp.PauliX)
    qp.assert_equal(cob.operands[0], qp.adjoint(f)(0.1, Wires([0]), Wires([1])))


@pytest.mark.parametrize(
    "compute_op, target_op, uncompute_op",
    (
        (X1, Z1, X1),  # Operator1 only
        (NonParametricOp, NonParametricOp, NonParametricOp),  # Operator only
        (X1, NonParametricOp, X1),  # Operator1 compute and Operator target
        (NonParametricOp, X1, NonParametricOp),  # Operator compute and Operator1 target
        (X1, Z1, None),  # Operator1 default uncompute
        (NonParametricOp, X1, None),  # Mixed default uncompute
    ),
)
@pytest.mark.capture
def test_change_op_basis_capture(compute_op, target_op, uncompute_op):
    """Test that legacy and Operator remain inside one captured basis-change operator."""

    def circuit():
        uncompute = uncompute_op(0) if uncompute_op else None
        qp.change_op_basis(compute_op(0), target_op(1), uncompute)

    jaxpr = qp.capture.make_plxpr(circuit)()
    tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts)
    assert len(tape.operations) == 1
    with qp.capture.pause():
        expected_uncompute = uncompute_op(0) if uncompute_op else qp.adjoint(compute_op(0))
        expected = (expected_uncompute, target_op(1), compute_op(0))
    assert tape.operations[0].operands == expected
    expected_cls = (
        qp.ops.ChangeOpBasis2 if compute_op is target_op is NonParametricOp else ChangeOpBasis
    )
    assert isinstance(tape.operations[0], expected_cls)


@pytest.mark.capture
@pytest.mark.parametrize("legacy_position", range(3))
def test_prebuilt_mixed_operands_can_be_retraced(legacy_position):
    """Test that prebuilt operands do not retain operator tracers between captured programs."""
    with qp.capture.pause():
        operands = [qp.RX(0.2, 0), qp.RY(0.4, 1), qp.RX(-0.2, 0)]
        operands[legacy_position] = X1(1)

    for _ in range(2):

        def circuit():
            qp.change_op_basis(*operands)

        jaxpr = qp.capture.make_plxpr(circuit, autograph=False)()
        tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts)
        assert len(tape.operations) == 1
        assert tape.operations[0].operands == tuple(reversed(operands))


class MyOp(qp.RX):
    """Variant of qp.RX that claims to not have `adjoint` or a matrix defined."""

    has_matrix = False
    has_adjoint = False
    has_decomposition = False
    has_diagonalizing_gates = False


class TestInitialization:
    """Test the initialization."""

    def test_init_change_op_basis_op(self):
        """Test the initialization of a ChangeOpBasis operator."""
        change_op_basis_op = ChangeOpBasis(qp.PauliX(wires=0), qp.RZ(0.23, wires=6))

        assert change_op_basis_op.wires == Wires((0, 6))
        assert change_op_basis_op.num_wires == 2
        assert change_op_basis_op.name == "ChangeOpBasis"

        assert change_op_basis_op.data == (0.23,)
        assert change_op_basis_op.parameters == [0.23]
        assert change_op_basis_op.num_params == 1

    def test_hash(self):
        """Testing some situations for the hash property."""
        # test not the same hash if different order
        op1 = ChangeOpBasis(qp.PauliX(6), qp.PauliY(6), qp.PauliX(1))
        op2 = ChangeOpBasis(qp.PauliY(6), qp.PauliX(6), qp.PauliX(1))
        assert hash(op1) != hash(op2)

    def test_batch_size(self):
        """Test that batch size returns the batch size of a base operation if it is batched."""
        x = qp.numpy.array([1.0, 2.0, 3.0])
        change_op_basis_op = ChangeOpBasis(qp.PauliX(0), qp.RX(x, wires=0))
        assert change_op_basis_op.batch_size == 3

    def test_batch_size_None(self):
        """Test that the batch size is none if no factors have batching."""
        change_op_basis_op = ChangeOpBasis(qp.PauliX(0), qp.RX(1.0, wires=0))
        assert change_op_basis_op.batch_size is None

    @pytest.mark.parametrize(
        "factors",
        (
            [qp.PauliX(wires=0), qp.PauliZ(wires=0)],
            [qp.PauliX(wires=0), qp.RZ(0.612, 7)],
            [qp.PauliZ(wires=0), qp.PauliX(wires=0)],
            [MyOp(3.1, 0), qp.CNOT([0, 2])],
        ),
    )
    def test_has_adjoint_true_always(self, factors):
        """Test that a change_op_basis of operators that have `has_adjoint=True`
        has `has_adjoint=True` as well."""

        change_op_basis_op = ChangeOpBasis(*factors)
        assert change_op_basis_op.has_adjoint is True

    @pytest.mark.parametrize(
        "factors",
        (
            [qp.PauliX(wires=0), qp.PauliZ(wires=0)],
            [qp.PauliX(wires=0), qp.RZ(0.612, 7)],
            [qp.PauliZ(wires=0), qp.PauliX(wires=0)],
            [MyOp(3.1, 0), qp.CNOT([0, 2])],
        ),
    )
    def test_has_decomposition_true_always(self, factors):
        """Test that a change_op_basis of operators that have `has_decomposition=True`
        has `has_decomposition=True` as well."""

        change_op_basis_op = change_op_basis(*factors)
        assert change_op_basis_op.has_decomposition is True

    def test_has_diagonalizing_gates_false_via_factor(self):
        """Test that a change_op_basis of operators of which one has
        `has_diagonalizing_gates=False` has `has_diagonalizing_gates=False` as well."""

        change_op_basis_op = change_op_basis(MyOp(3.1, 0), qp.PauliX(2))
        assert change_op_basis_op.has_diagonalizing_gates is False


class TestProperties:
    """Test class properties."""

    @pytest.mark.parametrize("ops_lst", list(ops))
    def test_adjoint(self, ops_lst):
        """Tests the adjoint of a ChangeOpBasis is correct."""
        change_op_basis_op = ChangeOpBasis(*ops_lst)
        adjoint_ops = []
        for op in change_op_basis_op:
            adjoint_ops.append(op.adjoint())
        for i, op in enumerate(change_op_basis_op.adjoint()):
            assert op == adjoint_ops[i]

    @pytest.mark.parametrize("ops_lst", list(ops))
    def test_is_hermitian(self, ops_lst):
        """Test is_hermitian property updates correctly."""
        middle_op = ops_lst[1]
        change_op = change_op_basis(*ops_lst)
        assert middle_op.is_verified_hermitian == change_op.is_verified_hermitian

    @pytest.mark.parametrize(
        "target_op, expected",
        [
            (qp.PauliZ(0), True),  # hermitian target
            (qp.S(0), False),  # non-hermitian target
        ],
    )
    def test_is_verified_hermitian(self, target_op, expected):
        """Test that a ChangeOpBasis's is_verified_hermitian delegates to its target op."""
        op = ChangeOpBasis(qp.Hadamard(0), target_op, qp.Hadamard(0))
        assert op.is_verified_hermitian is target_op.is_verified_hermitian
        assert op.is_verified_hermitian is expected


class TestWrapperFunc:
    """Test wrapper function."""

    def test_op_change_op_basis_top_level(self):
        """Test that the top level function constructs an identical instance to one
        created using the class."""

        class DummyOp1(LegacyOperator):
            pass

        class DummyOp2(LegacyOperator):
            pass

        factors = (DummyOp1(0), DummyOp2(1))

        change_op_basis_func_op = change_op_basis(*factors)
        change_op_basis_class_op = ChangeOpBasis(*factors)
        qp.assert_equal(change_op_basis_func_op, change_op_basis_class_op)


class TestIntegration:
    """Integration tests for the ChangeOpBasis class."""

    def test_non_supported_obs_not_supported(self):
        """Test that non-supported ops in a measurement process will raise an error."""
        wires = [0, 1]
        dev = qp.device("default.qubit", wires=wires)
        change_op_basis_op = ChangeOpBasis(qp.RX(1.23, wires=0), qp.Identity(wires=1))

        @qp.qnode(dev)
        def my_circ():
            qp.PauliX(0)
            return qp.expval(change_op_basis_op)

        with pytest.raises(
            DeviceError,
            match=re.escape(
                "Measurement expval((Adjoint(RX(1.23, wires=[0]))) @ I(1) @ RX(1.23, wires=[0])) not accepted for analytic simulation on default.qubit"
            ),
        ):
            my_circ()

    def test_params_can_be_considered_trainable(self):
        """Tests that the parameters of a ChangeOpBasis are considered trainable."""
        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x, U):
            qp.RX(x, 0)
            return qp.expval(qp.change_op_basis(qp.Hermitian(U, 0), qp.PauliX(1)))

        x = qnp.array(0.1, requires_grad=False)
        U = qnp.array([[1.0, 0.0], [0.0, -1.0]], requires_grad=True)

        tape = qp.workflow.construct_tape(circuit)(x, U)
        assert tape.trainable_params == [1, 2]


class TestDecomposition:
    def test_resource_keys(self):
        """Test that the resource keys of `ChangeOpBasis` are op_reps."""
        assert ChangeOpBasis.resource_keys == frozenset({"compute_op", "target_op", "uncompute_op"})
        change_op_basis_op = ChangeOpBasis(qp.X(0), qp.Y(1), qp.X(2))
        assert change_op_basis_op.resource_params == {
            "compute_op": abstractify(qp.X),
            "target_op": abstractify(qp.Y),
            "uncompute_op": abstractify(qp.X),
        }

    def test_registered_decomp(self):
        """Test that the decomposition of change_op_basis is registered."""

        decomps = qp.decomposition.list_decomps(ChangeOpBasis)

        default_decomp = decomps[0]
        _ops = [qp.X(0), qp.MultiRZ(0.5, wires=(0, 1)), qp.X(0)]
        resources = {abstractify(qp.X): 2, qp.MultiRZ(Float, Wire[2]): 1}

        resource_obj = default_decomp.compute_resources(
            compute_op=abstractify(qp.X),
            target_op=qp.MultiRZ(Float, Wire[2]),
            uncompute_op=abstractify(qp.X),
        )

        assert resource_obj.num_gates == 3
        assert resource_obj.gate_counts == resources

        with qp.queuing.AnnotatedQueue() as q:
            default_decomp(operands=_ops)

        assert q.queue == _ops

    @pytest.mark.parametrize("ops_lst", ops)
    def test_decomposition(self, ops_lst):
        """Test the decomposition of a change_op_basis of operators is a list
        of the provided factors."""
        change_op_basis_op = change_op_basis(*ops_lst)
        decomposition = change_op_basis_op.decomposition()
        true_decomposition = list(ops_lst)  # reversed list of factors

        assert isinstance(decomposition, list)
        for op1, op2 in zip(decomposition, true_decomposition):
            qp.assert_equal(op1, op2)

    @pytest.mark.usefixtures("disable_capture")
    @pytest.mark.parametrize("ops_lst", ops)
    def test_decomposition_new(self, ops_lst):
        """Test the qfunc decomposition."""
        change_op_basis_op = ChangeOpBasis(*ops_lst)

        assert_decomposable(change_op_basis_op)

    @pytest.mark.parametrize("ops_lst", ops)
    @pytest.mark.capture
    def test_decomposition_new_capture(self, ops_lst):
        """Test that prebuilt operands remain inside the captured basis-change operator."""

        jaxpr = qp.capture.make_plxpr(lambda: change_op_basis(*ops_lst))()
        tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts)

        assert len(tape.operations) == 1
        assert tape.operations[0].operands == tuple(reversed(ops_lst))

    @pytest.mark.usefixtures("disable_capture")
    @pytest.mark.parametrize("ops_lst", ops)
    def test_controlled_decomposition_new(self, ops_lst):
        """Tests the decomposition rule implemented with the new system."""
        control_wires = [4]
        work_wires = [2, 3]
        op = qp.ctrl(
            change_op_basis(*ops_lst),
            control_wires,
            [1],
            work_wires=work_wires,
        )
        assert_decomposable(op)

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize(
        "uncompute_op, expected_names",
        [
            (None, ["S1", "Adjoint(CNOT)", "Adjoint(S1)"]),
            (qp.SX(0), ["Adjoint(SX)", "Adjoint(CNOT)", "Adjoint(S1)"]),
        ],
    )
    def test_adjoint_decomposition_new(self, uncompute_op, expected_names):
        """Test that the adjoint rule inverts and swaps the compute and uncompute operators,
        also when the uncompute operator is not the adjoint of the compute operator."""
        with qp.capture.pause():
            ops_lst = [S1(0), qp.CNOT([0, 1]), uncompute_op or qp.adjoint(S1(0))]
            expected = qp.matrix(qp.tape.QuantumScript(ops_lst), wire_order=[0, 1]).conj().T
            op = qp.adjoint(change_op_basis(S1(0), qp.CNOT([0, 1]), uncompute_op))
        assert isinstance(op.base, ChangeOpBasis)
        assert_decomposable(op)

        rule = qp.list_decomps(op)["adjoint_target"]
        tape = qp.testing.decomp_rule_to_tape(op, rule)
        assert [gate.name for gate in tape.operations] == expected_names
        with qp.capture.pause():
            assert np.allclose(qp.matrix(tape, wire_order=[0, 1]), expected)

    @pytest.mark.parametrize("ops_lst", ops)
    def test_decomposition_on_tape(self, ops_lst):
        """Test the decomposition of a change_op_basis of operators is a list
        of the provided factors on a tape."""
        change_op_basis_op = change_op_basis(*ops_lst)
        true_decomposition = list(ops_lst)  # reversed list of factors
        with qp.queuing.AnnotatedQueue() as q:
            change_op_basis_op.decomposition()

        tape = qp.tape.QuantumScript.from_queue(q)
        for op1, op2 in zip(tape.operations, true_decomposition):
            qp.assert_equal(op1, op2)


def test_callable_validation_doesnt_hide_bugs_with_typeerror():
    """Regression test for sc-121194."""

    def f():
        # Create TypeError
        wire = "0" + 1
        qp.X(wire)

    with pytest.raises(TypeError, match="can only concatenate"):
        change_op_basis(f, qp.Y(0))


def blah(a, b, c=3):  # pylint: disable=unused-argument
    pass


partially_bound_func = partial(blah, a=1)
partially_bound_with_opt_kwarg_func = partial(blah, a=1, b=2)
fully_bound_func = partial(blah, a=1, b=2, c=3)


@pytest.mark.parametrize(
    "f, valid",
    [
        # Standard
        pytest.param(lambda: None, True, id="no_params"),
        pytest.param(lambda a: None, False, id="single_arg"),
        pytest.param(lambda a, b=None: None, False, id="mixed_arg_kwarg"),
        pytest.param(lambda a=None, b=None: None, True, id="only_kwargs"),
        # *args, **kwargs special cases
        pytest.param(lambda *args: None, True, id="star_args"),
        pytest.param(lambda **kwargs: None, True, id="star_kwargs"),
        pytest.param(lambda *args, **kwargs: None, True, id="mixed_star_args_star_kwargs"),
        # Partial integration
        pytest.param(partially_bound_func, False, id="partially_bound_function"),
        pytest.param(
            partially_bound_with_opt_kwarg_func, True, id="partially_bound_function_with_opt_kwarg"
        ),
        pytest.param(fully_bound_func, True, id="fully_bound_function"),
    ],
)
def test_validate_callable_helper(f, valid):
    """Tests helpers ability to validate callables."""
    if valid:
        _validate_callable(f)
    else:
        with pytest.raises(TypeError):
            _validate_callable(f)
