# Copyright 2018-2024 Xanadu Quantum Technologies Inc.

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
Tests for the Adder template.
"""

from functools import partial

import pytest

import pennylane2 as qp
from pennylane2 import numpy as np
from pennylane2.core.operator import Operator2, abstractify
from pennylane2.decomposition_rules.templates.subroutines.arithmetic.adder import adder_arithmetic
from pennylane2.testing import assert_decomposable, assert_valid_decomp_rule
from pennylane2.typing import Int, Wire


@pytest.mark.usefixtures("enable_and_disable_capture")
@pytest.mark.parametrize("mod, work_wires", [(11, [4, 5]), (16, [])])
def test_standard_validity_Adder(mod, work_wires):
    """Check the operation using the assert_valid function."""
    k = qp.math.asarray(6, like="jax") if qp.capture.enabled() else 6
    x_wires = [0, 1, 2, 3]
    op = qp.Adder(k, x_wires=x_wires, mod=mod, work_wires=work_wires)
    qp.testing.assert_valid(op)


class TestAdder:
    """Test the qp.Adder template."""

    @pytest.mark.parametrize(
        ("k", "x_wires", "mod", "work_wires", "x"),
        [
            (6, [0, 1, 2], 8, [4, 5], 1),
            (
                6,
                [13, 14, 15],
                8,
                [17, 18],
                2,
            ),
            (
                1,
                [0, 1, 2, 3],
                9,
                [4, 5],
                3,
            ),
            (
                2,
                [0, 1, 4],
                4,
                [3, 2],
                2,
            ),
            (
                0,
                [0, 1, 4],
                4,
                [3, 2],
                2,
            ),
            (
                1,
                [0, 1, 4],
                4,
                [3, 2],
                0,
            ),
            (
                -3,
                [0, 1, 4],
                4,
                [3, 2],
                1,
            ),
            (
                10,
                [0, 1, 2, 5],
                9,
                [3, 4],
                2,
            ),
            (
                1,
                [0, 1, 2],
                7,
                [3, 4],
                3,
            ),
            (
                1,
                [0, 1, 2],
                7,
                [3, 4, 5],
                3,
            ),
            (
                6,
                [0, 1, 2, 3],
                None,
                [4, 5],
                3,
            ),
        ],
    )
    def test_operation_result(self, k, x_wires, mod, work_wires, x):
        """Test the correctness of the PhaseAdder template output."""
        dev = qp.device("default.qubit")

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit(x):
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            qp.BasisEmbedding(x_bin, wires=x_wires)
            qp.Adder(k, x_wires, mod, work_wires)
            return qp.sample(wires=x_wires)

        if mod is None:
            mod = 2 ** len(x_wires)

        out = list(circuit(x)[0, :])
        result = sum(bit * (2**i) for i, bit in enumerate(reversed(out)))
        assert np.allclose(result, (x + k) % mod)

    @pytest.mark.parametrize(
        ("k", "x_wires", "mod", "work_wires", "msg_match"),
        [
            (
                1,
                [0, 1, 2],
                9,
                [3, 4],
                ("Adder must have enough x_wires to represent mod."),
            ),
            (
                3,
                [0, 1, 2, 3, 4],
                12,
                [4, 5],
                "x_wires and work_wires must not overlap",
            ),
        ],
    )
    def test_operation_and_test_wires_error(self, k, x_wires, mod, work_wires, msg_match):
        """Test that proper errors are raised"""

        with pytest.raises(ValueError, match=msg_match):
            qp.Adder(k, x_wires, mod, work_wires)

    @pytest.mark.parametrize("work_wires", [None, [], [3]])
    def test_validation_of_num_work_wires(self, work_wires):
        """Test that when mod is not 2**len(x_wires), validation confirms two
        work wires are present, while any work wires are accepted for mod=2**len(x_wires)"""

        # if mod=2**len(x_wires), anything goes
        qp.Adder(1, [0, 1, 2], mod=8, work_wires=work_wires)

        with pytest.raises(ValueError, match="two work wires should be provided"):
            qp.Adder(1, [0, 1, 2], mod=9, work_wires=work_wires)

    @pytest.mark.parametrize(
        ("k", "x_wires", "mod", "work_wires", "msg_match"),
        [
            (
                2.3,
                [0, 1, 2],
                7,
                [3, 4],
                ("expected 'arg_specs' dtype"),
            ),
            (
                2,
                [0, 1, 2],
                3.2,
                [3, 4],
                ("Both k and mod must be integers"),
            ),
        ],
    )
    def test_types_error(self, k, x_wires, mod, work_wires, msg_match):
        """Test errors are raised"""
        with pytest.raises(ValueError, match=msg_match):
            qp.Adder(k, x_wires, mod, work_wires)

    def test_decomposition(self):
        """Test that decomposition works as expected."""

        k = 2
        mod = 7
        x_wires = [0, 1, 2]
        work_wires = [3, 4]
        adder_decomposition = (
            qp.Adder(k, x_wires, mod, work_wires).decomposition()[0].decomposition()
        )

        op_list = []
        op_list.append(qp.QFT(work_wires[:1] + x_wires))
        op_list.append(qp.PhaseAdder(k, work_wires[:1] + x_wires, mod, work_wires[1:]))
        op_list.append(qp.adjoint(qp.QFT)(work_wires[:1] + x_wires))

        for op1, op2 in zip(adder_decomposition, op_list):
            qp.assert_equal(op1, op2)

    @pytest.mark.parametrize("mod", [2, 4])
    def test_controlled_decomposition(self, mod):
        """Tests the decomposition works for the controlled adder."""

        k = 4
        x_wires = [2, 3]
        control_wires = [1]
        work_wires = [4, 5]
        wire_order = control_wires + x_wires + work_wires

        ctrl_op1 = qp.ops.Controlled(
            qp.change_op_basis(
                qp.QFT(work_wires[:1] + x_wires),
                qp.PhaseAdder(k, work_wires[:1] + x_wires, mod, work_wires[1:]),
            ),
            control_wires,
            [1],
        )

        ctrl_op2 = qp.prod(
            qp.adjoint(qp.QFT(work_wires[:1] + x_wires)),
            qp.ctrl(
                qp.PhaseAdder(k, work_wires[:1] + x_wires, mod, work_wires[1:]),
                control=control_wires,
            ),
            qp.QFT(work_wires[:1] + x_wires),
        )

        mat1, mat2 = qp.matrix(ctrl_op1, wire_order), qp.matrix(ctrl_op2, wire_order)
        assert qp.math.allclose(mat1, mat2)

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("rule", qp.list_decomps(qp.Adder), ids=lambda rule: rule.name)
    @pytest.mark.parametrize("mod", [7, 8])
    @pytest.mark.parametrize("k", [4, -3])
    def test_decomposition_new(self, rule, mod, k):
        """Tests the decomposition rules implemented with the new system."""

        x_wires = [2, 3, 4]
        work_wires = [0, 1]
        op = qp.Adder(k, x_wires, mod, work_wires)
        assert_valid_decomp_rule(op, rule)

    @pytest.mark.parametrize("mod, num_work_wires", [(8, 0), (7, 2)])
    def test_abstract_inputs(self, mod, num_work_wires):
        """Abstract inputs retain the register sizes needed by decomposition resources."""
        op = qp.Adder(Int, Wire[3], mod, Wire[num_work_wires])
        assert isinstance(op, Operator2)
        assert op.is_fully_abstract
        assert len(op.x_wires) == 3
        assert len(op.work_wires) == num_work_wires
        concrete = qp.Adder(4, [0, 1, 2], mod, [3, 4][:num_work_wires])
        qp.assert_equal(abstractify(concrete), op)
        assert_decomposable(concrete)

    @pytest.mark.capture
    @pytest.mark.parametrize("rule", qp.list_decomps(qp.Adder), ids=lambda rule: rule.name)
    @pytest.mark.parametrize("mod, work_wires", [(7, [3, 4]), (8, [])])
    def test_runtime_k(self, rule, mod, work_wires):
        """Test that a decomposition rule captured once adds new values of k on each evaluation."""

        import jax.numpy as jnp

        x_wires = [0, 1, 2]
        num_work_wires = len(work_wires)
        decomp = partial(rule, x_wires=x_wires, mod=mod, work_wires=work_wires)
        program = qp.capture.make_plxpr(decomp)(jnp.array(0))

        for k in [-3, 0, 1, 6]:
            tape = qp.testing.plxpr_to_tape(program.jaxpr, program.consts, k)
            with qp.capture.pause():
                mat = qp.matrix(tape, wire_order=x_wires + work_wires)
            for x in range(mod):
                out = ((x + k) % mod) << num_work_wires
                assert qp.math.isclose(abs(mat[out, x << num_work_wires]), 1.0)

    @pytest.mark.parametrize(
        ("k", "x_wires", "mod", "work_wires"),
        [
            (4, [2, 3, 4], 8, []),
            (4, [2, 3, 4], 7, [0, 1]),
            (6, [0, 1, 2, 3], 11, [4, 5]),
            (-3, [0, 1, 2], 5, [3, 4]),
        ],
    )
    def test_arithmetic_matches_qft(self, k, x_wires, mod, work_wires):
        """The arithmetic decomposition rule produces the same unitary as the QFT-based rule."""
        op = qp.Adder(k, x_wires, mod, work_wires)
        all_wires = x_wires + work_wires
        mat_op = qp.matrix(op, wire_order=all_wires)

        mat_arith = qp.matrix(adder_arithmetic, wire_order=all_wires)(**op.arguments)

        assert qp.math.allclose(mat_op, mat_arith)

    def test_work_wires_added_correctly(self):
        """Test that no work wires are added if work_wire = None"""
        wires = qp.Adder(1, x_wires=[1, 2]).wires
        assert wires == qp.wires.Wires([1, 2])

    @pytest.mark.jax
    def test_jit_compatible(self):
        """Test that the template is compatible with the JIT compiler."""

        import jax

        jax.config.update("jax_enable_x64", True)
        x = 2
        k = 6
        mod = 7
        x_wires = [0, 1, 2]
        work_wires = [3, 4]
        dev = qp.device("default.qubit")

        @jax.jit
        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            qp.BasisEmbedding(x_bin, wires=x_wires)
            qp.Adder(k, x_wires, mod, work_wires)
            return qp.sample(wires=x_wires)

        result = sum(bit * (2**i) for i, bit in enumerate(reversed(circuit()[0, :])))
        assert jax.numpy.allclose(result, (x + k) % mod)
