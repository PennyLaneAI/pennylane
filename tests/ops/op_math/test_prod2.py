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
"""Tests for the ``Prod2`` operator."""

from functools import reduce

import numpy as np
import pytest
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix

import pennylane2 as qp
from pennylane2.core.operator import Operator2
from pennylane2.exceptions import SparseMatrixUndefinedError
from pennylane2.ops.op_math import prod
from pennylane2.ops.op_math.prod import Prod
from pennylane2.ops.op_math.prod2 import Prod2
from pennylane2.testing import assert_decomposable
from pennylane2.typing import Float, Wire
from tests.core.operator.operator2_utils import NonParametricOp


def _product_matrix(factors, wire_order):
    """Independent reference matrix: the ordered matrix product of the factors."""
    mats = [qp.matrix(f, wire_order=wire_order) for f in factors]
    return reduce(np.matmul, mats)


class TestProdDispatch:
    """qp.prod must return Prod2 iff every operator is an Operator2."""

    def test_all_operator2_dispatches_to_prod2(self):
        assert isinstance(prod(NonParametricOp(0), NonParametricOp(1)), Prod2)

    def test_single_operand_returns_unchanged(self):
        op = NonParametricOp(0)
        assert prod(op) is op

    def test_empty_operands_returns_legacy_prod(self):
        assert isinstance(prod(), Prod)

    def test_mixed_operators_stays_legacy(self):
        class LegacyOp(qp.core.operator.Operator):  # pylint: disable=too-few-public-methods
            pass

        assert not isinstance(LegacyOp(0), Operator2)
        assert isinstance(prod(LegacyOp(0), NonParametricOp(0)), Prod)
        assert isinstance(prod(LegacyOp(0), LegacyOp(1)), Prod)

    def test_matmul_dunder_dispatches(self):
        assert isinstance(NonParametricOp(0) @ NonParametricOp(1), Prod2)

    def test_qfunc_dispatches(self):
        def f():
            NonParametricOp(0)
            NonParametricOp(1)

        assert isinstance(prod(f)(), Prod2)

    @pytest.mark.capture
    @pytest.mark.parametrize("lazy", (True, False))
    def test_no_leftover_product_eqn(self, lazy):
        import jax

        def f():
            inner = prod(qp.RX(0.1, 0), qp.RY(0.2, 1))

            return prod(inner, qp.RZ(0.3, 2), lazy=lazy)

        cjaxpr = jax.make_jaxpr(f)()

        prod_eqns = [eqn for eqn in cjaxpr.eqns if eqn.params["op_cls"] is Prod2]
        assert len(prod_eqns) == 1


class TestInitialization:
    """Test construction and basic container behaviour."""

    def test_construction_and_operands(self):
        """Test the operands, length, iteration and indexing of a product."""
        op = Prod2([qp.X(0), qp.Z(1)])
        assert op.operands == [qp.X(0), qp.Z(1)]
        assert len(op) == 2
        assert list(op) == [qp.X(0), qp.Z(1)]
        assert op[0] == qp.X(0)

    def test_wires(self):
        """Test that the wires are the union of the operands' wires."""
        op = Prod2([qp.X(0), qp.Z(1), qp.Y(0)])
        assert op.wires == qp.wires.Wires([0, 1])
        assert op.num_wires == 2

    def test_repr(self):
        """Test the string representation of a product."""
        assert repr(Prod2([qp.X(0), qp.Z(1)])) == "X(0) @ Z(1)"

    @pytest.mark.parametrize(
        "operands, expected_depth",
        [
            ([qp.X(0), qp.Z(1)], 1),
            ([Prod2([qp.X(0), qp.Z(1)]), qp.Y(2)], 2),
            ([Prod2([qp.X(0), qp.Z(1)]), qp.Y(2)], 2),
            ([Prod2([Prod2([qp.X(0), qp.Z(1)]), qp.Y(2)]), qp.S(3)], 3),
        ],
    )
    def test_arithmetic_depth(self, operands, expected_depth):
        """Test the arithmetic depth of flat and nested products."""
        assert Prod2(operands).arithmetic_depth == expected_depth

    def test_mcm_operands_raises(self):
        """Test that a product of mid-circuit measurements raises an error."""
        m = qp.ops.MidMeasure(qp.wires.Wires([0]))
        with pytest.raises(ValueError, match="mid-circuit measurements"):
            Prod2([qp.X(1), m])


class TestProperties:
    """Tests for various properties of Prod2."""

    @pytest.mark.parametrize(
        "operands, expected_params",
        [
            ([qp.RZ(0.5, 0), qp.PhaseShift(0.3, 1), qp.X(2)], (0.5, 0.3)),
            ([qp.Rot(0.5, 1.5, 2.5, 0), qp.Z(1), qp.X(2)], (0.5, 1.5, 2.5)),
            ([qp.S(4), qp.Y(2), qp.Z(1), qp.X(2)], ()),
        ],
    )
    def test_data_and_num_params(self, operands, expected_params):
        """Test that ``data`` and ``num_params`` are gathered from the operands."""
        op = Prod2(operands)
        assert op.num_params == len(expected_params)
        assert qp.math.allclose(op.data, expected_params)

    def test_hermitian_non_overlapping(self):
        """Test that a product of Hermitian operators on distinct wires is Hermitian."""
        assert Prod2([qp.X(0), qp.Z(1)]).is_verified_hermitian is True

    def test_not_hermitian_overlapping_wires(self):
        """Test that operands sharing wires are not verified Hermitian."""
        assert Prod2([qp.X(0), qp.Z(0)]).is_verified_hermitian is False

    def test_not_hermitian_non_hermitian_operand(self):
        """Test that a non-Hermitian operand makes the product not verified Hermitian."""
        assert Prod2([qp.RX(0.5, 0), qp.Z(1)]).is_verified_hermitian is False

    def test_pauli_rep(self):
        """Test the Pauli representation of a product."""
        assert Prod2([qp.X(0), qp.Z(1)]).pauli_rep == qp.pauli.PauliSentence(
            {qp.pauli.PauliWord({0: "X", 1: "Z"}): 1}
        )


class TestMethods:
    """Test decomposition, adjoint, map_wires and queuing."""

    def test_decomposition_reverses_operands(self):
        """Test that the decomposition reverses the operand order."""
        op = Prod2([qp.X(0), qp.Z(1)])
        assert op.decomposition() == [qp.Z(1), qp.X(0)]

    def test_adjoint(self):
        """Test that the adjoint is a ``Prod2`` whose matrix is the conjugate transpose."""
        op = Prod2([qp.RZ(0.5, 0), qp.PhaseShift(0.3, 1)])
        adj = op.adjoint()
        assert isinstance(adj, Prod2)
        expected = qp.matrix(op, wire_order=[0, 1]).conj().T
        assert np.allclose(qp.matrix(adj, wire_order=[0, 1]), expected)

    def test_map_wires(self):
        """Test that ``map_wires`` relabels the operands' wires."""
        op = Prod2([qp.X(0), qp.Z(1)]).map_wires({0: 2, 1: 3})
        assert op == Prod2([qp.X(2), qp.Z(3)])

    def test_queuing_dequeues_operands(self):
        """Test that constructing a product dequeues its operands."""
        with qp.queuing.AnnotatedQueue() as q:
            factors = [qp.X(0), qp.Z(1)]
            op = Prod2(factors)
        assert q.queue == [op]

    @pytest.mark.parametrize(
        "factors",
        [
            [qp.X(0), qp.Z(1)],
            [qp.RZ(1.23, 0), qp.X(0), qp.Z(1)],
            [qp.Hadamard(0), qp.CNOT([0, 1])],
            # merging overlapping groups reorders the wires relative to the ``Prod2`` op's wires.
            [qp.Hadamard(1), qp.Hadamard(0), qp.CNOT([2, 1]), qp.CNOT([1, 0])],
        ],
    )
    def test_matrix(self, factors):
        """Test that the matrix is the ordered matrix product of the factors."""
        wire_order = qp.wires.Wires.all_wires([f.wires for f in factors])
        mat = qp.matrix(Prod2(factors), wire_order=wire_order)
        assert np.allclose(mat, _product_matrix(factors, wire_order))

    def test_matrix_batched(self):
        """Test that a broadcasted product's matrix is stacked over the batch dimension."""
        x = np.array([0.1, 0.2, 0.3])
        y = np.array([0.4, 0.5, 0.6])
        op = Prod2([qp.RX(x, 0), qp.RY(y, 1)])
        assert op.batch_size == 3
        mat = qp.matrix(op, wire_order=[0, 1])
        # operands act on distinct wires, so each broadcasted matrix is a Kronecker product
        expected = np.stack(
            [np.kron(qp.matrix(qp.RX(xi, 0)), qp.matrix(qp.RY(yi, 1))) for xi, yi in zip(x, y)]
        )
        assert mat.shape == (3, 4, 4)
        assert np.allclose(mat, expected)

    @pytest.mark.parametrize(
        "factors",
        (
            (qp.H(1), qp.H(0), qp.CNOT([2, 1]), qp.CNOT([1, 0])),
            (qp.CNOT([1, 3]), qp.X(0), qp.CNOT([3, 2]), qp.Toffoli([2, 0, 1])),
        ),
    )
    @pytest.mark.parametrize("wire_order", [None, [0, 1, 2, 3], [3, 2, 0, 1]])
    def test_matrix_merged_overlapping_groups(self, wire_order, factors):
        """Test the matrix when merging overlapping groups reorders the wires relative to
        the wires of the ``Prod2`` op, and we need to reorder them back."""
        prod_op = Prod2(factors)
        mat = prod_op.matrix(wire_order=wire_order)
        if wire_order is None:
            wire_order = prod_op.wires
        expected = reduce(np.matmul, [factor.matrix(wire_order=wire_order) for factor in factors])
        assert np.allclose(mat, expected)

    @pytest.mark.parametrize(
        "_format,_type", [("csr", csr_matrix), ("csc", csc_matrix), ("coo", coo_matrix)]
    )
    def test_sparse_matrix(self, _format, _type):
        """Test that the sparse matrix is the ordered matrix product of the factors."""
        factors = [qp.X(0), qp.Z(1)]
        sp_mat = Prod2(factors).sparse_matrix(wire_order=[0, 1], format=_format)
        assert isinstance(sp_mat, _type)

        mat = sp_mat.todense()
        assert np.allclose(mat, _product_matrix(factors, [0, 1]))

    @pytest.mark.parametrize(
        "_format,_type", [("csr", csr_matrix), ("csc", csc_matrix), ("coo", coo_matrix)]
    )
    def test_sparse_matrix_overlapping(self, _format, _type):
        """Test the sparse matrix of non-Pauli operands sharing a wire (overlapping branch)."""
        op = Prod2([qp.RX(0.5, 0), qp.RX(0.3, 0)])
        # forces the overlapping-wires branch: no Pauli rep and shared wires
        assert op.pauli_rep is None
        assert op.has_overlapping_wires

        # RX(0.5) @ RX(0.3) composes to a single RX(0.8) rotation on the shared wire
        sp_mat = op.sparse_matrix(wire_order=[0], format=_format)
        assert isinstance(sp_mat, _type)

        mat = sp_mat.todense()
        assert np.allclose(mat, qp.matrix(qp.RX(0.8, 0)))

    @pytest.mark.parametrize("_format", ["csr", "csc", "coo"])
    def test_sparse_matrix_batched_raises(self, _format):
        """Test that a broadcasted product's sparse matrix raises (scipy sparse is 2D only)."""
        x = np.array([0.1, 0.2, 0.3])
        op = Prod2([qp.RX(x, 0), qp.RY(x, 1)])
        assert op.batch_size == 3

        with pytest.raises(SparseMatrixUndefinedError, match="batched operators"):
            _ = op.sparse_matrix(wire_order=[0, 1], format=_format)


class TestEqualityAndHash:
    """Test equality and hashing, including commuting operands."""

    def test_equal(self):
        """Test that equal products compare equal."""
        assert Prod2([qp.X(0), qp.Z(1)]) == Prod2([qp.X(0), qp.Z(1)])

    def test_qp_equal_dispatch(self):
        """Test that ``qp.equal`` dispatches correctly for two ``Prod2`` operators."""
        assert qp.equal(Prod2([qp.X(0), qp.Z(1)]), Prod2([qp.X(0), qp.Z(1)]))
        assert not qp.equal(Prod2([qp.X(0), qp.Z(1)]), Prod2([qp.X(0), qp.Y(1)]))

    def test_equal_commuting_operands(self):
        """Test that products of commuting operands compare equal."""
        # operands on distinct wires commute and are treated as equal
        assert Prod2([qp.X(0), qp.Z(1)]) == Prod2([qp.Z(1), qp.X(0)])

    def test_equal_wireless_operand(self):
        """Test that ``qp.equal`` works when the operands don't have wires."""
        op1 = Prod2([qp.GlobalPhase(0.5), qp.RX(0.3, 0)])
        op2 = Prod2([qp.RX(0.3, 0), qp.GlobalPhase(0.5)])
        assert op1.pauli_rep is None
        assert qp.equal(op1, op2)
        # a different global phase must not compare equal
        assert not qp.equal(op1, Prod2([qp.RX(0.3, 0), qp.GlobalPhase(0.9)]))

    def test_hash_commuting_operands(self):
        """Test that products of commuting operands hash equally."""
        assert hash(Prod2([qp.X(0), qp.Z(1)])) == hash(Prod2([qp.Z(1), qp.X(0)]))

    def test_not_equal_different_operands(self):
        """Test that products with different operands compare unequal."""
        assert Prod2([qp.X(0), qp.Z(1)]) != Prod2([qp.X(0), qp.Y(1)])


class TestSorting:  # pylint: disable=too-few-public-methods
    """Tests for the insertion sort of the product factors."""

    def test_sorting_operators_with_wire_map(self):
        """Test that the sorting algorithm orders factors by their mapped wire labels."""
        op_list = [qp.Z(11), qp.X(10), qp.RX(0.5, 12)]

        # Wire 10 is mapped before wire 11, so the first two commuting factors get swapped
        # pylint: disable-next=protected-access
        sorted_list = Prod2._sort(op_list, wire_map={10: 0, 11: 1, 12: 2})
        for expected, actual in zip([qp.X(10), qp.Z(11), qp.RX(0.5, 12)], sorted_list, strict=True):
            qp.assert_equal(expected, actual)

        # The reversed map orders the factors by wires 12, 11, then 10
        # pylint: disable-next=protected-access
        sorted_list = Prod2._sort(op_list, wire_map={10: 2, 11: 1, 12: 0})
        for expected, actual in zip([qp.RX(0.5, 12), qp.Z(11), qp.X(10)], sorted_list, strict=True):
            qp.assert_equal(expected, actual)


class TestTerms:  # pylint: disable=too-few-public-methods
    """Tests for ``Prod2.terms``."""

    def test_terms_with_sum_and_scalar_factors(self):
        """Test that ``terms`` distributes over a ``Sum`` factor and harvests scalar factors."""
        factors = [qp.RX(0.5, 0), qp.s_prod(2.0, qp.RY(0.3, 1)) + qp.RY(0.4, 1)]
        op = Prod2(factors)
        # no Pauli rep, so the factors are grouped and distributed explicitly
        assert op.pauli_rep is None

        coeffs, ops = op.terms()

        assert qp.math.allclose(coeffs, [2.0, 1.0])
        qp.assert_equal(ops[0], Prod2([qp.RY(0.3, 1), qp.RX(0.5, 0)]))
        qp.assert_equal(ops[1], Prod2([qp.RY(0.4, 1), qp.RX(0.5, 0)]))

        # the legacy ``Prod`` is the reference implementation
        legacy_coeffs, legacy_ops = Prod(*factors).terms()
        assert qp.math.allclose(coeffs, legacy_coeffs)
        for actual, expected in zip(ops, legacy_ops, strict=True):
            assert np.allclose(
                qp.matrix(actual, wire_order=[0, 1]), qp.matrix(expected, wire_order=[0, 1])
            )


class TestProdTermsIdentityCancellation:
    """Tests for ``Prod.terms()`` and ``Prod2.terms()`` when factors cancel to identity (#10802)."""

    @pytest.mark.parametrize(
        "op, expected_coeffs, expected_ops",
        [
            (
                qp.prod(qp.Identity(), qp.pow(qp.Hadamard(0), 0)),
                [1.0],
                [qp.Identity(0)],
            ),
            (
                Prod(qp.Identity(), qp.pow(qp.Hadamard(0), 0)),
                [1.0],
                [qp.Identity(0)],
            ),
            (
                qp.prod(qp.Identity(), qp.Identity()),
                [1.0],
                [qp.Identity()],
            ),
            (
                qp.prod(qp.s_prod(2.0, qp.Identity()), qp.s_prod(-3.0, qp.Identity())),
                [-6.0],
                [qp.Identity()],
            ),
            (
                qp.prod(qp.Hadamard(0), qp.Hadamard(0)),
                [1.0],
                [qp.Identity(0)],
            ),
            (
                qp.prod(qp.s_prod(1j, qp.Hadamard(0)), qp.s_prod(-2.5, qp.Hadamard(0))),
                [-2.5j],
                [qp.Identity(0)],
            ),
            (
                qp.prod(qp.RX(0.5, 0), qp.RX(-0.5, 0), qp.RY(0.3, 1), qp.RY(-0.3, 1)),
                [1.0],
                [qp.Identity([0, 1])],
            ),
            (
                qp.prod(qp.s_prod(-0.5, qp.Identity()), qp.pow(qp.Hadamard(0), 0)),
                [-0.5],
                [qp.Identity(0)],
            ),
            (
                qp.prod(qp.RX(0.5, 0), qp.s_prod(-0.5, qp.Identity()), qp.RX(-0.5, 0)),
                [-0.5],
                [qp.Identity(0)],
            ),
            (
                qp.prod(qp.X(0), qp.X(0)),
                [1.0],
                [qp.Identity()],
            ),
        ],
    )
    def test_terms_all_factors_cancel_to_identity(self, op, expected_coeffs, expected_ops):
        """Test that ``terms()`` returns Identity when all factors cancel."""
        coeffs, ops = op.terms()
        assert coeffs == expected_coeffs
        assert len(ops) == len(expected_ops)
        for actual_op, expected_op in zip(ops, expected_ops, strict=True):
            qp.assert_equal(actual_op, expected_op)

        if op.wires:
            reconstructed = sum(
                c * qp.matrix(o, wire_order=op.wires) for c, o in zip(coeffs, ops, strict=True)
            )
            assert np.allclose(reconstructed, qp.matrix(op, wire_order=op.wires))

    def test_terms_partial_cancellation_with_sum(self):
        """Test ``Prod(op, Sum(...))`` where one distributed term cancels to identity."""
        op = qp.prod(qp.RX(0.5, 0), qp.sum(qp.RX(-0.5, 0), qp.RY(0.3, 1)))
        coeffs, ops = op.terms()

        assert len(coeffs) == len(ops) == 2
        assert any(isinstance(o, qp.Identity) for o in ops)

        reconstructed = sum(
            c * qp.matrix(o, wire_order=op.wires) for c, o in zip(coeffs, ops, strict=True)
        )
        assert np.allclose(reconstructed, qp.matrix(op, wire_order=op.wires))

    def test_terms_all_sum_terms_cancel_to_identity(self):
        """Test ``Prod(op, Sum(...))`` where all distributed terms cancel to identity."""
        op = qp.prod(
            qp.Hadamard(0),
            qp.sum(qp.s_prod(2.0, qp.Hadamard(0)), qp.s_prod(3.0, qp.Hadamard(0))),
        )
        coeffs, ops = op.terms()
        reconstructed = sum(
            c * qp.matrix(o, wire_order=op.wires) for c, o in zip(coeffs, ops, strict=True)
        )
        assert np.allclose(reconstructed, 5.0 * np.eye(2))
        assert np.allclose(reconstructed, qp.matrix(op, wire_order=op.wires))

    @pytest.mark.parametrize(
        "op",
        [
            qp.prod(qp.s_prod(0.0, qp.Hadamard(0)), qp.Hadamard(0)),
            qp.prod(qp.s_prod(0.0, qp.Identity()), qp.pow(qp.Hadamard(0), 0)),
        ],
    )
    def test_terms_zero_scalar_identity_cancellation(self, op):
        """Test that a zero-scaled product canceling to identity returns a zero-weighted term."""
        coeffs, ops = op.terms()
        reconstructed = sum(
            c * qp.matrix(o, wire_order=op.wires) for c, o in zip(coeffs, ops, strict=True)
        )
        assert np.allclose(reconstructed, np.zeros((2, 2)))

    def test_simplify_pow_of_prod_with_scaled_identity(self):
        """Regression test for ``qp.simplify(qp.pow(qp.prod(H(0), -0.5 * I()), 3))``."""
        op = qp.pow(qp.prod(qp.Hadamard(0), qp.s_prod(-0.5, qp.Identity())), 3)
        simplified = qp.simplify(op)
        qp.assert_equal(simplified, qp.s_prod(-0.125, qp.Hadamard(0)))
        assert np.allclose(
            qp.matrix(simplified, wire_order=[0]),
            qp.matrix(op, wire_order=[0]),
        )

    def test_simplify_scaled_identity_preserves_rotation_cancellation(self):
        """Test that a scaled identity does not prevent canceling adjacent rotations."""
        op = qp.prod(qp.RX(0.5, 0), qp.s_prod(-0.5, qp.Identity(0)), qp.RX(-0.5, 0))
        simplified = qp.simplify(op)
        qp.assert_equal(simplified, qp.s_prod(-0.5, qp.Identity(0)))

    @pytest.mark.parametrize(
        "op",
        [
            qp.prod(qp.Identity(), qp.pow(qp.Hadamard(0), 0)),
            Prod(qp.Identity(), qp.pow(qp.Hadamard(0), 0)),
        ],
    )
    def test_terms_identity_cancellation_does_not_queue(self, op):
        """Test that constructing the fallback Identity in ``terms()`` does not pollute queues."""
        with qp.queuing.AnnotatedQueue() as q:
            coeffs, ops = op.terms()
        assert q.queue == []
        assert coeffs == [1.0]
        qp.assert_equal(ops[0], qp.Identity(0))

    def test_qnode_measurement_and_splitting_with_identity_canceling_prod(self):
        """End-to-end test measuring an identity-canceling Prod alongside other observables."""
        dev = qp.device("default.qubit", wires=1)
        obs = qp.prod(qp.s_prod(2.5, qp.Identity()), qp.pow(qp.Hadamard(0), 0))

        @qp.qnode(dev)
        def circuit():
            qp.RX(0.7, wires=0)
            return qp.expval(obs), qp.expval(qp.Z(0))

        res_obs, res_z = circuit()
        assert np.allclose(res_obs, 2.5)
        assert np.allclose(res_z, np.cos(0.7))

        tape = qp.tape.QuantumScript(
            [qp.RX(0.7, 0)], [qp.expval(obs), qp.expval(qp.Z(0)), qp.expval(qp.X(0))]
        )
        tapes, fn = qp.transforms.split_non_commuting(tape)
        split_obs, split_z, split_x = fn(qp.execute(tapes, dev))
        assert np.allclose(split_obs, 2.5)
        assert np.allclose(split_z, np.cos(0.7))
        assert np.allclose(split_x, 0.0)

    @pytest.mark.jax
    def test_terms_identity_cancellation_jax_coeff(self):
        """Test that JAX scalar coefficients are preserved when factors cancel to identity."""
        import jax.numpy as jnp

        op = qp.prod(qp.s_prod(jnp.array(2.0), qp.Hadamard(0)), qp.Hadamard(0))
        coeffs, ops = op.terms()
        assert len(coeffs) == len(ops) == 1
        assert np.allclose(coeffs[0], 2.0)
        qp.assert_equal(ops[0], qp.Identity(0))


class TestSimplify:
    """Tests for ``Prod2.simplify`` when the Pauli representation cannot be used."""

    def test_simplify_scalar_factor(self):
        """Test that the scalar of an ``SProd`` factor is pulled out as a global phase."""
        op = Prod2([qp.s_prod(2.0, qp.RX(0.5, 0)), qp.RY(0.3, 1)])
        assert op.pauli_rep is None

        simplified = op.simplify()

        qp.assert_equal(simplified, qp.s_prod(2.0, Prod2([qp.RX(0.5, 0), qp.RY(0.3, 1)])))

    def test_simplify_distributes_over_sum(self):
        """Test that a product containing a ``Sum`` factor simplifies into a ``Sum``."""
        factors = [qp.s_prod(2.0, qp.RX(0.5, 0)), qp.Hadamard(1) + qp.RY(0.3, 1)]
        op = Prod2(factors)
        assert op.pauli_rep is None

        simplified = op.simplify()

        assert isinstance(simplified, qp.ops.Sum)
        # the legacy ``Prod`` is the reference implementation
        legacy = Prod(*factors).simplify()
        assert np.allclose(
            qp.matrix(simplified, wire_order=[0, 1]), qp.matrix(legacy, wire_order=[0, 1])
        )

    def test_simplify_cancels_powers(self):
        """Test that ``Pow`` factors with opposite exponents cancel out."""
        rot = qp.Rot(0.1, 0.2, 0.3, 0)
        op = Prod2([qp.ops.Pow(rot, 2), qp.ops.Pow(rot, -2), qp.RY(0.3, 1)])
        assert op.pauli_rep is None

        simplified = op.simplify()

        qp.assert_equal(simplified, qp.RY(0.3, 1))

    @pytest.mark.parametrize(
        "angles",
        [(0.4, -0.4, -0.4), (np.pi,) * 5],
        ids=["cancelling_pair_then_repeat", "five_pi_rotations"],
    )
    def test_simplify_rotations_summing_to_identity_then_repeat(self, angles):
        """Test that a rotation following a run of same-axis rotations that merged into the
        identity is not absorbed into that identity (#10775)."""
        op = Prod2([qp.RZ(angle, 0) for angle in angles])

        simplified = op.simplify()

        assert qp.math.allclose(
            qp.matrix(simplified, wire_order=[0]), qp.matrix(op, wire_order=[0])
        )


class TestValidity:
    """Standard validity checks."""

    @pytest.mark.usefixtures("enable_and_disable_capture")
    def test_assert_valid(self):
        """Test that ``Prod2`` is defined correctly."""
        # TODO: [sc-129513] Update bind_new_parameters to work with CompositeOp2 so that
        # we no longer need to skip differentiation-related validation
        qp.testing.assert_valid(Prod2([qp.RX(0.5, 0), qp.Z(1)]), skip_differentiation=True)
        # Also assert validity with overlapping wires
        qp.testing.assert_valid(Prod2([qp.RX(0.5, 0), qp.Z(0)]), skip_differentiation=True)

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("control_values", [[1, 1, 1], [0, 1, 0], [1, 0, 1], [0, 0, 0]])
    @pytest.mark.parametrize("work_wires", [[7, 8, 9], [7]])
    def test_controlled_prod_decomposition_new(self, control_values, work_wires):
        """The registered ``C(Prod)`` rule decomposes controlled products.

        Covers both rules (many work wires and single work wire) as well as the
        ``flip_zero_control`` wrapper for arbitrary ``control_values``. Both rules require
        zeroed work wires, so ``work_wire_type="borrowed"`` only checks that they are skipped.
        """

        op = qp.ctrl(
            qp.prod(qp.X(0), qp.X(1), qp.X(2)),
            control=[4, 5, 6],
            control_values=control_values,
            work_wires=work_wires,
            work_wire_type="zeroed",
        )
        assert_decomposable(op)


class TestAbstractOperands:
    """Tests for ``Prod2`` with abstract operators."""

    @pytest.mark.parametrize("_init_pauli_rep", [None, qp.X(0).pauli_rep @ qp.Z(1).pauli_rep])
    def test_abstract_wires_pauli_rep(self, _init_pauli_rep):
        """Test that a product of operators with abstract wires does not have a Pauli rep."""
        op = Prod2([qp.X(Wire[1]), qp.Z(Wire[1])], _init_pauli_rep=_init_pauli_rep)
        assert op.pauli_rep is None

    @pytest.mark.parametrize(
        "_init_pauli_rep",
        [
            qp.X(0).pauli_rep @ qp.Z(1).pauli_rep,
            # The Pauli rep need not be consistent with the operands; with concrete wires
            # Prod2 stores and returns whatever ``_init_pauli_rep`` is passed.
            qp.Y(0).pauli_rep,
        ],
    )
    def test_abstract_data_concrete_wires_pauli_rep(self, _init_pauli_rep):
        """Test that a product of operators with abstract data can have a valid Pauli rep if
        the wires are not abstract."""
        op = Prod2([qp.RX(Float, 0), qp.RZ(Float, 1)], _init_pauli_rep=_init_pauli_rep)
        assert op.pauli_rep == _init_pauli_rep

    @pytest.mark.parametrize(
        "_init_pauli_rep",
        [
            None,
            qp.X(0).pauli_rep @ qp.Z(1).pauli_rep,
        ],
    )
    def test_abstractify_operands(self, _init_pauli_rep):
        """Test that abstractifying a product yields an abstract product of abstract operands."""
        op = Prod2([qp.RX(0.5, 0), qp.RZ(0.3, 1)], _init_pauli_rep=_init_pauli_rep)
        abstract = qp.core.abstractify(op)

        assert isinstance(abstract, Prod2)
        assert abstract.is_fully_abstract
        assert len(abstract.operands) == 2
        assert all(operand.is_fully_abstract for operand in abstract.operands)
        # Abstractification makes the wires abstract, so the Pauli rep is dropped even when the
        # concrete product had one.
        assert abstract.pauli_rep is None


@pytest.mark.capture
class TestCapture:
    """Test that Prod2 integrates with program capture."""

    def test_capture(self):
        """Test that a ValidOp can be captured into and reconstructed from jaxpr."""
        import jax

        from pennylane2.testing import assert_eqn_matches_op

        def qfunc():
            return Prod2((qp.RX(1.2, wires=0), qp.PauliZ(0)))

        jaxpr = jax.make_jaxpr(qfunc)()

        assert len(jaxpr.eqns) == 1
        eqn = jaxpr.eqns[0]
        assert_eqn_matches_op(eqn, Prod2)

    def test_decomposition_does_not_leak_tracers(self):
        """Regression test for tracer leak in #10086"""

        import jax

        op1, op2 = qp.RX(0.3, 1), qp.RZ(0.6, 1)
        custom_prod = Prod2([op1, op2])

        jaxpr = jax.make_jaxpr(custom_prod.decomposition)()

        assert len(jaxpr.eqns) == 2
        assert op1.tracer is None
        assert op2.tracer is None
