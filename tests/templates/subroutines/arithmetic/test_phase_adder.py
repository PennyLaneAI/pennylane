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
Tests for the PhaseAdder template.
"""

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.core.operator import Operator2, abstractify
from pennylane2.decomposition_rules.templates.subroutines.arithmetic.phase_adder import (
    _add_k_fourier,
)
from pennylane2.testing import assert_decomposable
from pennylane2.typing import Int, Wire


@pytest.mark.usefixtures("enable_and_disable_capture")
def test_standard_validity_Phase_Adder():
    """Check the operation using the assert_valid function."""
    k = qp.math.asarray(6, like="jax") if qp.capture.enabled() else 6
    mod = 11
    x_wires = [0, 1, 2, 3]
    work_wire = [4]
    op = qp.PhaseAdder(k, x_wires=x_wires, mod=mod, work_wire=work_wire)
    qp.testing.assert_valid(op)


@pytest.mark.jax
@pytest.mark.usefixtures("enable_and_disable_capture")
@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_modular_resources_match_integer_dtype(dtype):
    """Test that basis subcircuits retain the parent operator's canonical integer signature."""
    op = qp.PhaseAdder(
        qp.math.asarray(1, like="jax", dtype=dtype),
        x_wires=[0, 1, 2],
        mod=7,
        work_wire=[3],
    )
    assert_decomposable(op)


@pytest.mark.usefixtures("enable_and_disable_capture")
def test_falsy_zero_as_work_wire():
    """Test that work wire is not treated as a falsy zero."""
    k = qp.math.asarray(6, like="jax") if qp.capture.enabled() else 6
    mod = 11
    x_wires = [1, 2, 3, 4]
    work_wire = 0
    op = qp.PhaseAdder(k, x_wires=x_wires, mod=mod, work_wire=work_wire)
    qp.testing.assert_valid(op)


def test_add_k_fourier():
    """Test the private _add_k_fourier function."""

    ops = _add_k_fourier(2, wires=range(2))
    assert len(ops) == 2
    assert ops[0].name == "PhaseShift"
    assert ops[1].name == "PhaseShift"
    assert np.isclose(ops[0].parameters[0], 2 * np.pi)
    assert np.isclose(ops[1].parameters[0], np.pi)


class TestPhaseAdder:
    """Test the PhaseAdder template."""

    @pytest.mark.parametrize(
        ("k", "x_wires", "mod", "work_wire", "x"),
        [
            (
                6,
                [0, 1, 2],
                7,
                [4],
                2,
            ),
            (
                6,
                [13, 14, 15],
                7,
                [16],
                3,
            ),
            (
                0,
                [0, 1, 2, 3, 5],
                9,
                [4],
                2,
            ),
            (
                2,
                [0, 1, 4],
                4,
                [3],
                1,
            ),
            (
                0,
                [0, 1, 4],
                4,
                [3],
                0,
            ),
            (
                -2,
                [0, 1, 4],
                4,
                [3],
                0,
            ),
            (
                10,
                [0, 1, 2, 5],
                9,
                [3],
                3,
            ),
            (
                1,
                [0, 1, 2, 4],
                7,
                [3],
                3,
            ),
            (
                6,
                [0, 1, 2, 3],
                None,
                [4],
                2,
            ),
        ],
    )
    def test_operation_result(self, k, x_wires, mod, work_wire, x):
        """Test the correctness of the PhaseAdder template output."""
        dev = qp.device("default.qubit")

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit(x):
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            qp.BasisEmbedding(x_bin, wires=x_wires)
            qp.QFT(wires=x_wires)
            qp.PhaseAdder(k, x_wires, mod, work_wire)
            qp.adjoint(qp.QFT)(wires=x_wires)
            return qp.sample(wires=x_wires)

        if mod is None:
            mod = 2 ** len(x_wires)

        assert np.allclose(
            sum(bit * (2**i) for i, bit in enumerate(reversed(circuit(x)[0, :]))), (x + k) % mod
        )

    @pytest.mark.parametrize(
        ("k", "x_wires", "mod", "work_wire", "msg_match"),
        [
            (
                1,
                [0, 1, 2],
                9,
                [3],
                ("PhaseAdder must have enough x_wires to represent mod."),
            ),
            (
                1,
                [0, 1, 2],
                9,
                None,
                (r"If mod is not"),
            ),
            (
                3,
                [0, 1, 2, 3, 4],
                12,
                [4],
                "x_wires and work_wire must not overlap",
            ),
        ],
    )
    def test_operation_and_wires_error(self, k, x_wires, mod, work_wire, msg_match):
        """Test errors are raised"""
        with pytest.raises(ValueError, match=msg_match):
            qp.PhaseAdder(k, x_wires, mod, work_wire)

    @pytest.mark.parametrize("work_wire", [None, [], [3, 4]])
    def test_validation_of_num_work_wires(self, work_wire):
        """Test that when mod is not 2**len(x_wires), validation confirms two
        work wires are present, while any work wires are accepted for mod=2**len(x_wires)"""

        # if mod=2**len(x_wires), anything goes
        qp.PhaseAdder(3, [0, 1, 2], mod=8, work_wire=work_wire)

        with pytest.raises(ValueError, match="one work wire should be provided"):
            qp.PhaseAdder(3, [0, 1, 2], mod=7, work_wire=work_wire)

    def test_valid_inputs_for_work_wires(self):
        """Test that both an integer and a list with a length of 1 are valid
        inputs for work_wires, and have the same result"""

        op1 = qp.PhaseAdder(3, [0, 1, 2], mod=8, work_wire=[3])
        op2 = qp.PhaseAdder(3, [0, 1, 2], mod=8, work_wire=3)

        assert op1.work_wire == op2.work_wire

    @pytest.mark.parametrize(
        ("k", "x_wires", "mod", "work_wire", "msg_match"),
        [
            (
                2.3,
                [0, 1, 2],
                7,
                [3],
                ("expected 'arg_specs' dtype"),
            ),
            (
                2,
                [0, 1, 2],
                3.2,
                [3],
                ("Both k and mod must be integers"),
            ),
        ],
    )
    def test_types_error(self, k, x_wires, mod, work_wire, msg_match):
        """Test errors are raised"""
        with pytest.raises(ValueError, match=msg_match):
            qp.PhaseAdder(k, x_wires, mod, work_wire)

    def test_decomposition(self):
        """Modular addition must preserve relative phases and return the work wire to zero."""
        k, mod = 4, 7
        x_wires = [1, 2, 3, 4]
        work_wire = [0]
        op = qp.PhaseAdder(k, x_wires, mod, work_wire)
        rules = qp.list_decomps(op).applicable_to(op)
        assert rules
        # With the work wire last, the even indices have a clean work qubit.
        inputs = np.arange(mod)
        order = x_wires + work_wire
        expected = np.eye(2 ** len(order))[:, 2 * ((inputs + k) % mod)]
        for rule in rules:
            tape = qp.testing.decomp_rule_to_tape(op, rule)
            gates = [qp.QFT(x_wires), *tape.operations, qp.adjoint(qp.QFT(x_wires))]
            matrix = qp.matrix(gates, wire_order=order)
            np.testing.assert_allclose(matrix[:, 2 * inputs], expected, atol=1e-8)

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("mod", [7, 8])
    def test_decomposition_new(self, mod):
        """Tests the decomposition rule implemented with the new system."""

        k = 4
        x_wires = [1, 2, 3]
        work_wire = [0]
        op = qp.PhaseAdder(k, x_wires, mod, work_wire)
        assert_decomposable(op)

    def test_work_wires_added_correctly(self):
        """Test that no work wires are added if work_wire = None"""
        wires = qp.PhaseAdder(1, x_wires=[1, 2]).wires
        assert wires == qp.wires.Wires([1, 2])

    @pytest.mark.parametrize("mod, num_work_wires", [(8, 0), (7, 1)])
    def test_abstract_inputs(self, mod, num_work_wires):
        """Abstract inputs retain the register sizes needed by decomposition resources."""
        op = qp.PhaseAdder(Int, Wire[3], mod, Wire[num_work_wires])
        assert isinstance(op, Operator2)
        assert op.is_fully_abstract
        assert len(op.x_wires) == 3
        assert len(op.work_wire) == num_work_wires
        concrete = qp.PhaseAdder(4, [0, 1, 2], mod, [3][:num_work_wires])
        qp.assert_equal(abstractify(concrete), op)
        assert_decomposable(concrete)

    @pytest.mark.jax
    def test_jit_compatible(self):
        """Test that the template is compatible with the JIT compiler."""

        import jax

        jax.config.update("jax_enable_x64", True)
        x = 2
        k = 6
        mod = 7
        x_wires = [0, 1, 2]
        work_wire = [4]
        dev = qp.device("default.qubit")

        @jax.jit
        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            qp.BasisEmbedding(x_bin, wires=x_wires)
            qp.QFT(wires=x_wires)
            qp.PhaseAdder(k, x_wires, mod, work_wire)
            qp.adjoint(qp.QFT)(wires=x_wires)
            return qp.sample(wires=x_wires)

        assert jax.numpy.allclose(
            sum(bit * (2**i) for i, bit in enumerate(reversed(circuit()[0, :]))), (x + k) % mod
        )
