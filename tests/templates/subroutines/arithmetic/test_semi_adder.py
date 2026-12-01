# Copyright 2025 Xanadu Quantum Technologies Inc.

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
Tests for the SemiAdder template.
"""

from collections import Counter
from functools import partial

import pytest

import pennylane as qp
from pennylane import numpy as np
from pennylane.core.operator import abstractify
from pennylane.ops import CNOT, adjoint
from pennylane.templates.subroutines.arithmetic.semi_adder import (
    _adjoint_semi_adder_bit_flips,
    _controlled_semi_adder_ppm,
    _controlled_semi_adder_ppm_condition,
    _controlled_semi_adder_ppm_work_wires,
    _controlled_semi_adder_standard,
    _effective_skip_input_pos,
    _semi_adder_ppm,
    _semi_adder_ppm_work_wires,
    _semi_adder_standard,
    _semi_adder_standard_resources,
)
from pennylane.templates.subroutines.arithmetic.temporary_and import TemporaryAND
from pennylane.testing import assert_decomposable, assert_valid_decomp_rule
from pennylane.typing import Wire
from pennylane.wires import Wires


@pytest.mark.usefixtures("enable_and_disable_capture")
@pytest.mark.parametrize("work_wires", [[6, 7], [6, 7, 8]])
def test_standard_validity_SemiAdder(work_wires):
    """Check the operation using the assert_valid function."""
    x_wires = [0, 1, 2]
    y_wires = [3, 4, 5]
    op = qp.SemiAdder(x_wires, y_wires, work_wires)
    # Nested measurement branches are covered by the dedicated capture and Catalyst tests.
    qp.testing.assert_valid(op, skip_new_decomp=qp.capture.enabled())


class TestSemiAdder:
    """Test the qp.SemiAdder template."""

    def test_wire_order_and_mapping(self):
        """Registers retain their order when nonconsecutive integer wires are mapped."""
        op = qp.SemiAdder([7, 6], [5, 2], [8])
        assert op.wires == Wires([7, 6, 5, 2, 8])

        mapped = op.map_wires({7: 3, 6: 0, 5: 10, 2: 9, 8: 4})
        qp.assert_equal(mapped, qp.SemiAdder([3, 0], [10, 9], [4]))
        assert mapped.wires == Wires([3, 0, 10, 9, 4])

    @pytest.mark.parametrize(
        "case",
        [
            ([0], [1], None, 1, 0),
            ([0], [1], None, 1, 1),
            ([0, 1], [2], None, 0, 1),
            ([0, 1], [2], None, 1, 1),
            ([0, 1], [2], None, 1, 0),
            ([0, 1], [2, 3], [4], 2, 0),
            ([0, 1], [2, 3], [4], 1, 2),
            ([0, 1, 2], [3, 4, 5], [6, 7], 1, 2),
            ([0, 1, 2], [3, 4, 5], [6, 7], 5, 6),
            ([0, 1], [2, 3, 4], [5, 6], 3, 2),
            ([0, 1], [2, 3, 4, 5], [6, 7, 8], 3, 10),
            ([0, 1, 2], [3, 4, 5], [6, 7], 7, 7),
            ([0, 1, 2], [3, 4, 5, 6], [7, 8, 9], 6, 5),
            ([0], [3, 4, 5, 6], [7, 8, 9], 1, 5),
            ([0, 1, 2, 3, 4], [5, 6], [7], 11, 2),
            # work_wires are optional: the missing ones are allocated dynamically
            ([0, 1], [2, 3, 4], [5], 3, 2),
            ([0, 1, 2], [3, 4, 5], [6], 5, 6),
            ([0, 1], [2, 3], None, 2, 0),
            ([0, 1], [2, 3, 4], None, 3, 2),
            ([0, 1, 2], [3, 4, 5], None, 5, 6),
            ([0, 1, 2, 3, 4], [5, 6], None, 11, 2),
            ([14, 15, 16], [17, 19, 20], None, 4, 2),
            ([14, 15, 16], [17, 19, 20], [18, 25], 4, 2),
            ([14, 15, 16], [17, 19, 20], [18, 25, 23, 22], 4, 2),
            ([14, 15, 16], [17, 19, 20], [18, 25, 23, 22, 24], 4, 2),
        ],
    )
    def test_operation_result(self, case):
        """Test the correctness of the SemiAdder template output."""
        x_wires, y_wires, work_wires, x, y = case
        dev = qp.device("default.qubit")

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit(x, y):
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            y_bin = qp.math.int_to_binary(y, len(y_wires))
            qp.BasisEmbedding(x_bin, wires=x_wires)
            qp.BasisEmbedding(y_bin, wires=y_wires)
            qp.SemiAdder(x_wires, y_wires, work_wires)
            return qp.sample(wires=y_wires), qp.probs(wires=work_wires)

        output = circuit(x, y)

        sample = output[0]

        #  check that the output sample is the binary representation of x + y mod 2^len(y_wires)
        assert np.allclose(
            sum(bit * (2**i) for i, bit in enumerate(reversed(sample[0, :]))),
            (x + y) % 2 ** len(y_wires),
        )

        if work_wires:
            # check work_wires are in state |0>
            assert np.isclose(output[1][0], 1.0)

    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "work_wires", "msg_match"),
        [
            (
                [0, 1, 2],
                [3, 4, 5],
                [1, 6],
                "x_wires and work_wires must not overlap",
            ),
            (
                [0, 1, 2],
                [3, 4, 5],
                [3, 6],
                "y_wires and work_wires must not overlap",
            ),
            (
                [1],
                [0],
                [0],
                "y_wires and work_wires must not overlap",
            ),
            (
                [0, 1, 2],
                [2, 3, 4, 5],
                [6, 7, 8],
                "x_wires and y_wires must not overlap",
            ),
        ],
    )
    def test_wires_error(self, x_wires, y_wires, work_wires, msg_match):
        """Test an error is raised when some work_wires don't meet the requirements"""
        with pytest.raises(ValueError, match=msg_match):
            qp.SemiAdder(x_wires, y_wires, work_wires)

    def test_decomposition(self):
        """Test that compute_decomposition and decomposition work as expected."""
        x_wires, y_wires, work_wires = (
            [0, 1, 2, 3, 4],
            [5, 6, 7, 8, 9],
            [10, 11, 12, 13],
        )

        adder_decomposition = qp.SemiAdder(x_wires, y_wires, work_wires).compute_decomposition(
            x_wires, y_wires, work_wires
        )

        names = [op.name for op in adder_decomposition]

        # Example in Fig 1.  https://arxiv.org/pdf/1709.06648
        assert names.count("TemporaryAND") == 4
        assert names.count("Adjoint(TemporaryAND)") == 4
        assert names.count("CNOT") == 21

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("work_wires", [[9, 10, 11], None])
    @pytest.mark.parametrize(("x_wires"), [[0, 1, 2], [0, 1], [0, 1, 2, 3]])
    def test_decomposition_rule(self, x_wires, work_wires):
        """Tests that SemiAdder is decomposed properly."""

        # The generic tape validator does not flatten nested measurement branches.
        with qp.exclude_decomps(qp.SemiAdder, "semi_adder_ppm"):
            assert_decomposable(qp.SemiAdder(x_wires, [5, 6, 7, 8], work_wires))

    @pytest.mark.parametrize(
        "case",
        [
            ([0], [1], None, 1, 0),
            ([0], [1], None, 1, 1),
            ([0, 1], [2, 3], [4], 2, 0),
            ([0, 1], [2, 3], [4], 1, 2),
            ([0, 1, 2], [3, 4, 5], [6, 7], 1, 2),
            ([0, 1, 2], [3, 4, 5], [6, 7], 5, 6),
            ([0, 1], [2, 3, 4], [5, 6], 3, 2),
            ([0, 1, 2], [3, 4, 5, 6], [7, 8, 9], 6, 5),
            ([0, 1, 2], [3, 4, 5], None, 5, 6),
        ],
    )
    def test_adjoint_decomposition_correct(self, case):
        """Validates that the ``Adjoint(SemiAdder)`` bit-flip rule subtracts ``x`` from ``y``."""
        x_wires, y_wires, work_wires, x, y = case
        base = qp.SemiAdder(x_wires, y_wires, work_wires)
        expected = (y - x) % (2 ** len(y_wires))
        dev = qp.device("default.qubit")

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            qp.BasisEmbedding(qp.math.int_to_binary(x, len(x_wires)), wires=x_wires)
            qp.BasisEmbedding(qp.math.int_to_binary(y, len(y_wires)), wires=y_wires)
            _adjoint_semi_adder_bit_flips(base)
            if work_wires:
                return qp.sample(wires=y_wires), qp.probs(wires=work_wires)
            return qp.sample(wires=y_wires)

        output = circuit()
        sample = output[0] if work_wires else output
        int_sample = 2 ** np.arange(len(sample[0, :])) @ sample[0, ::-1]
        assert np.allclose(int_sample, expected)
        if work_wires:
            assert np.isclose(output[1][0], 1.0)

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("work_wires", [[6, 7], None])
    def test_adjoint_decomposition_rule(self, work_wires):
        """Tests that ``Adjoint(SemiAdder)`` is decomposed by the bit-flip rule."""
        op = qp.adjoint(qp.SemiAdder([0, 1, 2], [3, 4, 5], work_wires))
        with qp.exclude_decomps(qp.SemiAdder, "semi_adder_ppm"):
            assert_decomposable(op)
        assert_valid_decomp_rule(op, _adjoint_semi_adder_bit_flips)
        assert "adjoint_semi_adder_bit_flips" in [
            rule.name for rule in qp.list_decomps("Adjoint(SemiAdder)")
        ]

    @pytest.mark.capture
    @pytest.mark.parametrize(
        "wire_lens",
        [
            {"x_wires": 3, "y_wires": 3, "work_wires": 2},  # all work wires provided
            {"x_wires": 3, "y_wires": 4, "work_wires": 1},  # some work wires allocated
            {"x_wires": 3, "y_wires": 3, "work_wires": 0},  # all work wires allocated
            {"x_wires": 2, "y_wires": 1, "work_wires": 0},  # single y wire
        ],
    )
    def test_decomposition_rule_capture_dynamic_wires(self, wire_lens):
        """Test that the decomposition rules of SemiAdder can be captured with dynamic wires."""
        import jax

        registers = qp.registers(wire_lens)
        kwargs = {name: qp.math.array(wires, like="jax") for name, wires in registers.items()}
        for rule in qp.list_decomps(qp.SemiAdder):
            if not rule.is_applicable(**kwargs):
                continue
            # pylint: disable-next=protected-access
            jax.make_jaxpr(qp.capture.subroutine(rule._impl))(**kwargs)

        base = qp.SemiAdder(**kwargs)
        # pylint: disable-next=protected-access
        jax.make_jaxpr(qp.capture.subroutine(_adjoint_semi_adder_bit_flips._impl))(base)

    @pytest.mark.jax
    def test_jit_compatible(self):
        """Test that the template is compatible with the JIT compiler."""

        import jax

        jax.config.update("jax_enable_x64", True)

        x, y = 2, 3

        x_wires = [0, 1, 4]
        y_wires = [2, 3, 5]
        work_wires = [7, 8]
        dev = qp.device("default.qubit")

        @jax.jit
        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            y_bin = qp.math.int_to_binary(y, len(y_wires))
            qp.BasisEmbedding(x_bin, wires=x_wires)
            qp.BasisEmbedding(y_bin, wires=y_wires)
            qp.SemiAdder(x_wires, y_wires, work_wires)
            return qp.sample(wires=y_wires)

        assert jax.numpy.allclose(
            sum(bit * (2**i) for i, bit in enumerate(reversed(circuit()[0, :]))),
            (x + y) % 2 ** len(y_wires),
        )

    @pytest.mark.parametrize(
        (
            "x_wires",
            "y_wires",
            "work_wires",
            "control_wires",
            "x_value",
            "y_value",
            "control_values",
        ),
        [
            ([1, 2], [3, 4], [5, 6, 7], [0], 3, 0, [0]),
            ([3], [0, 1, 2], [6, 7], [8], 1, 0, [1]),
            ([3], [0, 1, 2], [6, 7, 9], [8], 1, 0, [1]),
            ([0, 1, 2], [3], [6], [8], 1, 0, [0]),
            ([0, 1, 2], [3], [6], [8], 4, 1, [1]),
            ([0, 1, 2], [3, 4], [6], [8], 1, 1, [1]),
            ([0, 1, 2], [3, 4, 5], [6, 7], [8], 2, 2, [1]),
            ([0, 1, 2], [3, 4, 5], [6, 7], [8], 3, 7, [1]),
            ([0, 1, 2, 3], [4, 5, 6], [7, 8], [10], 2, 2, [1]),
            ([0, 1, 2, 3], [4, 5, 6], [7, 8], [10], 2, 2, [0]),
            ([0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10], [11], 3, 4, [1]),
            ([0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10], [11], 3, 4, [0]),
            ([0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 12, 13], [11], 3, 4, [0]),
            ([0], [1], None, [2], 1, 1, [1]),
            ([0], [1], None, [2], 1, 1, [0]),
            # work_wires are optional: when not provided, they are allocated dynamically
            ([0, 1], [2, 3], None, [4], 3, 1, [1]),
            ([0, 1], [2, 3], None, [4], 3, 1, [0]),
            ([0, 1, 2], [3, 4, 5], None, [6], 5, 6, [1]),
            ([0, 1, 2], [3, 4, 5], None, [6, 7], 5, 6, [1, 0]),
            ([1, 2], [3, 4], [5, 6, 7], [0, 8], 3, 0, [0, 1]),
            ([3], [0, 1, 2], [6, 7], [8, 4], 1, 0, [1, 1]),
            ([3], [0, 1, 2], [6, 7, 9, 10], [8, 4, 5], 1, 0, [1, 0, 1]),
            ([0, 1, 2], [3], [6, 9, 10], [8, 4, 5], 1, 0, [0, 0, 0]),
            ([0, 1, 2], [3], [6], [8, 9], 1, 1, [1, 1]),
            ([0, 1, 2], [3, 4], [6], [8, 9], 7, 1, [1, 0]),
            ([0, 1, 2], [3, 4, 5], [6, 7], [8, 9], 2, 2, [1, 0]),
            ([0, 1, 2], [3, 4, 5], [6, 7], [8, 9], 3, 7, [1, 1]),
            ([0], [1], None, [2, 3], 1, 1, [1, 0]),
            ([0], [1], None, [2, 3], 1, 1, [0, 1]),
        ],
    )
    @pytest.mark.parametrize("split_work_wires", [True, False])
    def test_controlled_decomposition(  # pylint: disable=too-many-arguments
        self,
        x_wires,
        y_wires,
        work_wires,
        control_wires,
        x_value,
        y_value,
        control_values,
        split_work_wires,
    ):
        """Test correctness of C(SemiAdder) decomposition"""

        dev = qp.device("default.qubit")
        m = len(y_wires)
        k = len(control_wires)

        if split_work_wires and work_wires is not None:
            work_wires_adder = work_wires[: m - 1]
            work_wires_ctrl = work_wires[m - 1 :]
        else:
            work_wires_adder = work_wires
            work_wires_ctrl = None

        op = qp.SemiAdder(x_wires, y_wires, work_wires_adder)

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit(c_value):
            x_value_bin = qp.math.int_to_binary(x_value, len(x_wires))
            y_value_bin = qp.math.int_to_binary(y_value, len(y_wires))
            c_value_bin = qp.math.int_to_binary(c_value, len(control_wires))
            qp.BasisState(x_value_bin, x_wires)
            qp.BasisState(y_value_bin, y_wires)
            qp.BasisState(c_value_bin, control_wires)
            _controlled_semi_adder_standard(
                op, control_wires, control_values, work_wires_ctrl, work_wire_type="zeroed"
            )
            return (
                qp.counts(wires=x_wires),
                qp.counts(wires=y_wires),
                qp.counts(wires=control_wires),
                qp.counts(wires=work_wires),
            )

        activating_c_value = 2 ** np.arange(k - 1, -1, -1) @ control_values
        for c_value in range(2**k):
            output = circuit(c_value)
            output = tuple(int(list(out.keys())[0], 2) for out in output)
            expected_y_out = (
                (x_value + y_value) % 2 ** len(y_wires)
                if c_value == activating_c_value
                else y_value
            )
            expected_output = (x_value, expected_y_out, c_value, 0)
            # If work_wires=None, counts(work_wires) is not what we want it to be
            if work_wires is None:
                assert output[:-1] == expected_output[:-1]
            else:
                assert output == expected_output

    @pytest.mark.parametrize("y_wires", [[3], [3, 4, 5]])
    def test_controlled_decomposition_surplus_base_work_wires_are_zeroed(self, y_wires):
        """Test that the surplus work wires of the base ``SemiAdder`` are passed on as zeroed
        work wires to the controlled CNOTs, even if the work wire type of the control is borrowed.
        """
        base = qp.SemiAdder([0, 1, 2], y_wires, [6, 7, 8, 9])

        with qp.queuing.AnnotatedQueue() as q:
            _controlled_semi_adder_standard(base, [10], [1], work_wire_type="borrowed")

        ops = qp.tape.QuantumScript.from_queue(q).operations
        ctrl_ops = [o for o in ops if isinstance(o, qp.ops.ControlledOp2)]
        assert ctrl_ops
        assert all(o.work_wire_type == "zeroed" for o in ctrl_ops)

    @pytest.mark.parametrize(
        ("x_wires", "y_wires"),
        [([0, 1], [3, 4, 5]), ([0, 1, 2], [3, 4, 5]), ([0, 1, 2, 9], [3, 4, 5]), ([0, 1], [3])],
    )
    def test_controlled_decomposition_resources(self, x_wires, y_wires):
        """Test that the resources of the controlled carry ladder match its decomposition exactly.
        The registered rule wraps it in ``flip_zero_control``, whose resources are only a bound."""
        op = qp.ctrl(qp.SemiAdder(x_wires, y_wires, [6, 7]), control=[8])
        assert_valid_decomp_rule(op, _controlled_semi_adder_standard)

    @pytest.mark.capture
    @pytest.mark.parametrize(
        "wire_lens",
        [
            {"control": 1, "x_wires": 3, "y_wires": 3, "work_wires": 2},  # all work wires provided
            {
                "control": 2,
                "x_wires": 3,
                "y_wires": 4,
                "work_wires": 1,
            },  # some work wires allocated
            {"control": 3, "x_wires": 3, "y_wires": 3, "work_wires": 0},  # all work wires allocated
            {"control": 2, "x_wires": 2, "y_wires": 1, "work_wires": 0},  # single y wire
        ],
    )
    def test_ctrl_decomposition_rule_capture_dynamic_wires(self, wire_lens):
        """Test that the decomposition rules of C(SemiAdder) can be captured with dynamic wires."""
        import jax
        from jax import numpy as jnp

        registers = qp.registers(wire_lens)
        control_wires = qp.math.array(registers.pop("control"), like="jax")
        base = qp.SemiAdder(**registers)
        decomp_args = {
            "base": base,
            "control_wires": control_wires,
            "control_values": jnp.zeros(len(control_wires)),
            "work_wires": jnp.array([]),
        }
        for rule in qp.list_decomps("C(SemiAdder)"):
            if not rule.is_applicable(**decomp_args, work_wire_type="borrowed"):
                continue
            # pylint: disable-next=protected-access
            subroutine = qp.capture.subroutine(partial(rule._impl, work_wire_type="borrowed"))
            jax.make_jaxpr(subroutine)(**decomp_args)


class TestSemiAdderSkipInputPos:
    """Independent tests for the ``skip_input_pos`` feature of ``_semi_adder_standard``."""

    @staticmethod
    def _sparse_addend(x, num_x_wires, num_y_wires, skip_input_pos):
        """Integer added to ``y`` when ``skip_input_pos`` zeros some input bit slots."""
        skip = _effective_skip_input_pos(num_x_wires, num_y_wires, skip_input_pos)
        used_x = 0
        addend = 0
        for i in range(num_y_wires):
            if i in skip:
                continue
            addend |= ((x >> used_x) & 1) << i
            used_x += 1
        return addend

    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "work_wires", "x", "y", "skip_input_pos"),
        [
            ([0, 1, 2], [3, 4, 5, 6], [7, 8, 9], 5, 3, [1]),
            ([0, 1, 2], [3, 4, 5], [6, 7], 7, 1, [1]),
            ([0, 1], [2, 3, 4, 5], [6, 7, 8], 3, 2, [1, 2]),
            ([0, 1], [2, 3, 4], [5, 6], 3, 4, [2]),
            ([0, 1], [2, 3, 4, 5], [6, 7, 8], 3, 5, [1, 3]),
        ],
    )
    # pylint: disable-next=too-many-arguments
    def test_operation_result(self, x_wires, y_wires, work_wires, x, y, skip_input_pos):
        """Test that skipped input positions inject classical zeros into the addend."""
        n = len(x_wires)
        m = len(y_wires)
        expected = (y + self._sparse_addend(x, n, m, skip_input_pos)) % (2**m)
        dev = qp.device("default.qubit")

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            qp.BasisEmbedding(qp.math.int_to_binary(x, n), wires=x_wires)
            qp.BasisEmbedding(qp.math.int_to_binary(y, m), wires=y_wires)
            _semi_adder_standard(x_wires, y_wires, work_wires, skip_input_pos=skip_input_pos)
            return qp.sample(wires=y_wires), qp.probs(wires=work_wires)

        sample, work_probs = circuit()
        int_sample = 2 ** np.arange(len(sample[0, :])) @ sample[0, ::-1]
        assert np.allclose(int_sample, expected)
        assert np.isclose(work_probs[0], 1.0)

    def test_resources_match_decomposition(self):
        """Test that ``_semi_adder_standard_resources`` matches the queued ``skip_input_pos``
        decomposition."""
        x_wires, y_wires, work_wires = [0, 1, 2], [3, 4, 5, 6], [7, 8, 9]
        skip_input_pos = [1, 2]

        with qp.queuing.AnnotatedQueue() as q:
            _semi_adder_standard(x_wires, y_wires, work_wires, skip_input_pos=skip_input_pos)

        names = [op.name for op in qp.tape.QuantumScript.from_queue(q).operations]
        resources = _semi_adder_standard_resources(
            x_wires, y_wires, work_wires, skip_input_pos=skip_input_pos
        )

        assert names.count("TemporaryAND") == resources[TemporaryAND]
        assert names.count("Adjoint(TemporaryAND)") == resources[adjoint(TemporaryAND(Wire[3]))]
        assert names.count("CNOT") == resources[CNOT]


class TestControlledSemiAdderPPM:
    """Test the Pauli-product decomposition of a coherently controlled SemiAdder."""

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("compiler_active", [False, True])
    @pytest.mark.parametrize("num_controls", [0, 1])
    def test_condition(self, compiler_active, num_controls, mocker):
        """The specialized PPM rule needs a compiler and at least one control."""
        mocker.patch(
            "pennylane.templates.subroutines.arithmetic.semi_adder.compiler.active",
            return_value=compiler_active,
        )
        base = qp.SemiAdder(Wire[2], Wire[3], Wire[5])
        assert _controlled_semi_adder_ppm_condition(base, Wire[num_controls]) is (
            (compiler_active or qp.capture.enabled()) and num_controls >= 1
        )

    @pytest.mark.parametrize(
        ("num_controls", "num_y", "expected"),
        [(1, 1, 3), (1, 3, 5), (2, 1, 4)],
    )
    def test_work_wire_requirement(self, num_controls, num_y, expected):
        """Without provided work wires, the rule needs num_y + num_controls + 1 clean wires."""
        base = qp.SemiAdder(Wire[2], Wire[num_y])
        spec = _controlled_semi_adder_ppm_work_wires(base, Wire[num_controls])
        assert spec == {"zeroed": expected}

    @pytest.mark.parametrize(
        ("num_controls", "num_base", "num_extra", "work_wire_type", "expected"),
        [
            pytest.param(1, 2, 1, "zeroed", 2, id="partial-clean"),
            pytest.param(1, 2, 3, "zeroed", 0, id="enough-clean"),
            pytest.param(1, 2, 3, "borrowed", 3, id="borrowed-excluded"),
            pytest.param(1, 7, 3, "borrowed", 0, id="surplus-base"),
            pytest.param(2, 2, 3, "zeroed", 1, id="two-controls-clean"),
            pytest.param(2, 2, 3, "borrowed", 4, id="two-controls-borrowed"),
            pytest.param(3, 2, 5, "zeroed", 0, id="three-controls-clean"),
            pytest.param(3, 7, 3, "borrowed", 0, id="three-controls-surplus-base"),
        ],
    )
    def test_work_wires(self, num_controls, num_base, num_extra, work_wire_type, expected):
        """Borrowed control work wires cannot replace the clean PPM work wires."""
        base = qp.SemiAdder(Wire[2], Wire[3], Wire[num_base])
        spec = _controlled_semi_adder_ppm_work_wires(
            base=base,
            control_wires=Wire[num_controls],
            work_wires=Wire[num_extra],
            work_wire_type=work_wire_type,
        )
        assert spec == {"zeroed": expected}

    @pytest.mark.parametrize("num_controls", [0, 1, 2, 3])
    @pytest.mark.parametrize("num_y", [1, 2, 4])
    def test_resources_bound_all_corrections(self, num_controls, num_y, mocker):
        """The resource bound includes every correction, including nested branches."""

        def record_measurement(pauli_word, wires):
            qp.ops.PauliMeasure(pauli_word, wires)
            return 1

        module = "pennylane.templates.subroutines.arithmetic.semi_adder"
        mocker.patch(f"{module}.pauli_measure", side_effect=record_measurement)
        # Exercise every correction independently to check the declared upper bound.
        mocker.patch(f"{module}.cond", side_effect=lambda _, correction, *args: correction)
        wires = qp.registers(
            {
                "control": num_controls,
                "x": num_y,
                "y": num_y,
                "work": num_y + num_controls + 1,
            }
        )
        if num_controls:
            rule = _controlled_semi_adder_ppm
            arguments = (
                qp.SemiAdder(wires["x"], wires["y"], wires["work"]),
                wires["control"],
            )
            resources = rule.compute_resources(*arguments)
        else:
            rule = _semi_adder_ppm
            arguments = (wires["x"], wires["y"], wires["work"])
            resources = rule.compute_resources(y_wires=wires["y"])

        with qp.queuing.AnnotatedQueue() as queue:
            rule(*arguments)

        counts = Counter(abstractify(op) for op in queue.queue)
        assert rule.exact_resources is False
        assert counts == resources.gate_counts

    @pytest.mark.capture
    @pytest.mark.parametrize(
        ("num_controls", "num_base", "num_extra", "work_wire_type", "expected"),
        [
            pytest.param(1, 0, 0, "borrowed", 4, id="allocate-all"),
            pytest.param(1, 1, 2, "zeroed", 1, id="combine-clean"),
            pytest.param(1, 1, 2, "borrowed", 3, id="ignore-borrowed"),
            pytest.param(1, 4, 0, "zeroed", 0, id="all-provided"),
            pytest.param(2, 0, 0, "zeroed", 5, id="two-controls-allocate-all"),
            pytest.param(2, 1, 2, "borrowed", 4, id="two-controls-ignore-borrowed"),
            pytest.param(3, 1, 2, "zeroed", 3, id="three-controls-combine-clean"),
            pytest.param(3, 6, 0, "zeroed", 0, id="three-controls-all-provided"),
        ],
    )
    def test_allocation(self, num_controls, num_base, num_extra, work_wire_type, expected):
        """Capture allocates only the missing clean wires and marks them restored."""
        import jax

        wires = qp.registers(
            {
                "control": num_controls,
                "x": 2,
                "y": 2,
                "base_work": num_base,
                "extra_work": num_extra,
            }
        )
        base = qp.SemiAdder(wires["x"], wires["y"], wires["base_work"])
        rule = partial(_controlled_semi_adder_ppm, work_wire_type=work_wire_type)
        jaxpr = jax.make_jaxpr(qp.capture.subroutine(rule))(
            base=base, control_wires=wires["control"], work_wires=wires["extra_work"]
        )
        eqns = jaxpr.eqns[0].params["jaxpr"].eqns
        allocations = [eqn for eqn in eqns if eqn.primitive.name == "allocate"]
        deallocations = [eqn for eqn in eqns if eqn.primitive.name == "deallocate"]
        if expected:
            assert len(allocations) == len(deallocations) == 1
            assert allocations[0].params["num_wires"] == expected
            assert allocations[0].params["restored"] is True
        else:
            assert not allocations
            assert not deallocations

    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        ("num_x", "num_y", "control_values"),
        [
            (1, 1, [True]),
            (1, 3, [False]),
            (3, 2, [True]),
            (2, 3, [True]),
            (3, 3, [False]),
            (2, 2, [False]),
            (1, 1, [True, True]),
            (2, 2, [True, False]),
            (2, 3, [False, False]),
            (2, 2, [False, True, False]),
            (2, 1, [True, True, True]),
        ],
    )
    def test_coherent_control(self, num_x, num_y, control_values):
        """Preserve all relative phases and restore all ancillas on entangled inputs."""
        wires = qp.registers(
            {
                "control": len(control_values),
                "x": num_x,
                "y": num_y,
                "work": num_y + len(control_values) + 1,
            }
        )
        data_wires = wires["control"] + wires["x"] + wires["y"]
        num_wires = len(data_wires) + len(wires["work"])

        def prepare():
            for index, wire in enumerate(data_wires):
                qp.RY(0.31 + 0.17 * index, wires=wire)
                qp.RZ(0.23 + 0.19 * index, wires=wire)
            for control, target in zip(data_wires, data_wires[1:]):
                qp.CNOT([control, target])

        @qp.qnode(qp.device("default.qubit", wires=num_wires))
        def reference():
            prepare()
            qp.ctrl(
                _semi_adder_standard,
                control=wires["control"],
                control_values=control_values,
            )(wires["x"], wires["y"], wires["work"][: num_y - 1])
            return qp.state()

        rule = qp.list_decomps("C(SemiAdder)")["flip_zero_ctrl_values(controlled_semi_adder_ppm)"]
        base = qp.SemiAdder(wires["x"], wires["y"], wires["work"])

        @qp.qjit(capture=True)
        @qp.transforms.to_ppr
        @qp.decompose(
            gate_set={
                "PPR_8",
                "PauliMeasure",
                "PauliX",
                "PauliZ",
                "GlobalPhase",
                "RY",
                "RZ",
                "CNOT",
            }
        )
        @qp.qnode(qp.device("lightning.qubit", wires=num_wires))
        def circuit():
            prepare()
            rule(
                base,
                control_wires=wires["control"],
                control_values=control_values,
                work_wires=[],
                work_wire_type="zeroed",
            )
            return qp.state()

        expected = reference()
        for _ in range(3):
            assert qp.math.allclose(circuit(), expected)

    @pytest.mark.catalyst
    @pytest.mark.parametrize("num_base_work", [0, 1])
    def test_zeroed_control_work_wires(self, num_base_work):
        """Clean control work wires supplement those supplied to the base operator."""
        work_wires = list(range(6, 11))
        base = qp.SemiAdder([2, 3], [4, 5], work_wires[:num_base_work])

        @qp.qjit(capture=True)
        @qp.transforms.to_ppr
        @qp.decompose(gate_set={"PPR_8", "PauliMeasure", "PauliX", "PauliZ", "GlobalPhase"})
        @qp.qnode(qp.device("lightning.qubit", wires=11))
        def circuit():
            # Both controls are on, x = 3, and y = 2.
            for wire in [0, 1, 2, 3, 4]:
                qp.X(wire)
            _controlled_semi_adder_ppm(
                base,
                control_wires=Wires([0, 1]),
                work_wires=work_wires[num_base_work:],
                work_wire_type="zeroed",
            )
            return qp.probs(wires=range(11))

        # |11> |11> |01> |00000>: overflow is discarded and every work wire is reset.
        expected_bits = "11" + "11" + "01" + "00000"
        assert qp.math.isclose(circuit()[int(expected_bits, 2)], 1.0, rtol=0)

    @pytest.mark.catalyst
    def test_borrowed_control_work_wire(self):
        """Allocate a missing clean wire without using an entangled borrowed wire."""
        base = qp.SemiAdder([2, 3], [4, 5], [6, 7, 8, 9])

        def prepare():
            # Entangle the borrowed wire with the first control; set control 1 and x = y = 1.
            qp.H(0)
            qp.CNOT([0, 10])
            qp.X(1)
            qp.X(3)
            qp.X(5)

        @qp.qnode(qp.device("default.qubit", wires=11))
        def reference():
            prepare()
            qp.ctrl(_semi_adder_standard, control=[0, 1])([2, 3], [4, 5], [6])
            return qp.state()

        @qp.qjit(capture=True)
        @qp.transforms.to_ppr
        @qp.decompose(
            gate_set={
                "PPR_8",
                "PauliMeasure",
                "PauliX",
                "PauliZ",
                "GlobalPhase",
                "CNOT",
                "Hadamard",
            }
        )
        @qp.qnode(qp.device("lightning.qubit", wires=11))
        def circuit():
            prepare()
            _controlled_semi_adder_ppm(
                base,
                control_wires=Wires([0, 1]),
                work_wires=[10],
                work_wire_type="borrowed",
            )
            return qp.state()

        expected = reference()
        for _ in range(3):
            assert qp.math.allclose(circuit(), expected)

    @pytest.mark.catalyst
    @pytest.mark.parametrize(("num_provided", "num_controls"), [(0, 1), (2, 2), (6, 3)])
    def test_direct_rule_compiled_allocation(self, num_provided, num_controls):
        """Direct rule calls compile with provided, allocated or mixed work registers."""
        wires = qp.registers({"control": num_controls, "x": 1, "y": 2, "work": num_provided})
        num_wires = len(wires["control"] + wires["x"] + wires["y"] + wires["work"])
        base = qp.SemiAdder(wires["x"], wires["y"], wires["work"])

        @qp.qjit(capture=True)
        @qp.transforms.to_ppr
        @qp.decompose(gate_set={"PPR_8", "PauliMeasure", "PauliX", "PauliZ", "GlobalPhase"})
        @qp.qnode(qp.device("null.qubit", wires=num_wires))
        def circuit():
            # Invoke the rule directly; native graph decomposition cannot allocate these wires.
            _controlled_semi_adder_ppm(base, wires["control"])
            return qp.expval(qp.Z(wires["y"][0]))

        _, specs = qp.track(circuit)()
        assert specs.resources.num_wires == num_controls + 3 + max(num_provided, num_controls + 3)
        assert any(name.startswith("PauliMeasure") for name in specs.resources.quantum_operations)

    @pytest.mark.catalyst
    def test_fully_allocated_control_ladder(self):
        """Execute a three-control ladder with every work wire allocated dynamically."""
        wires = qp.registers({"control": 3, "x": 1, "y": 2})
        base = qp.SemiAdder(wires["x"], wires["y"])

        @qp.qjit(capture=True)
        @qp.transforms.to_ppr
        @qp.decompose(gate_set={"PPR_8", "PauliMeasure", "PauliX", "PauliZ", "GlobalPhase"})
        @qp.qnode(qp.device("lightning.qubit", wires=6))
        def circuit():
            # All controls are on and x = y = 1.
            for wire in wires["control"] + wires["x"] + wires["y"][-1:]:
                qp.X(wire)
            _controlled_semi_adder_ppm(base, wires["control"])
            return qp.probs(wires=range(6))

        # All controls |111>, unchanged addend |1> and sum |10>.
        assert qp.math.isclose(circuit()[0b111110], 1.0, rtol=0)

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("control_values", [[True], [True, True], [False, True, False]])
    def test_graph_selects_ppm_rule(self, control_values):
        """Select the PPM rule during capture and the unitary rule outside capture."""
        num_controls = len(control_values)
        op = qp.ctrl(
            qp.SemiAdder(
                range(num_controls, num_controls + 2),
                range(num_controls + 2, num_controls + 4),
                range(num_controls + 4, 2 * num_controls + 7),
            ),
            control=range(num_controls),
            control_values=control_values,
        )
        assert op.base.wires == Wires(range(num_controls, 2 * num_controls + 7))
        graph = qp.decomposition.DecompositionGraph(
            [op],
            gate_set={
                "PPR_8": 2,
                "PPR_4": 1,
                "PauliMeasure": 1,
                "PauliX": 0,
                "PauliZ": 0,
                "GlobalPhase": 0,
            },
        )
        solution = graph.solve()
        expected_rule = (
            "flip_zero_ctrl_values(controlled_semi_adder_ppm)"
            if qp.capture.enabled()
            else "controlled_carry_ladder"
        )
        assert solution.decomposition(op).name == expected_rule

    @pytest.mark.catalyst
    @pytest.mark.parametrize("control_values", [[False], [True, False], [False, True, False]])
    def test_compiled_graph_decomposition(self, control_values):
        """Compile each control configuration once and test its active and inactive states."""
        wires = qp.registers(
            {"control": len(control_values), "x": 2, "y": 2, "work": len(control_values) + 3}
        )
        num_wires = len(wires["control"] + wires["x"] + wires["y"] + wires["work"])
        gate_set = {
            "PPR_8": 2,
            "PauliMeasure": 1,
            "PauliX": 0,
            "PauliZ": 0,
            "GlobalPhase": 0,
        }

        @qp.qjit(capture=True)
        @qp.transforms.to_ppr
        @qp.decompose(gate_set=gate_set)
        @qp.qnode(qp.device("lightning.qubit", wires=num_wires))
        def circuit(initial_controls):
            for wire, value in zip(wires["control"], initial_controls):
                qp.cond(value == 1, qp.X)(wire)
            qp.X(wires["x"][-1])
            qp.ctrl(
                qp.SemiAdder(wires["x"], wires["y"], wires["work"]),
                control=wires["control"],
                control_values=control_values,
            )
            return qp.probs(wires=range(num_wires))

        active_controls = [int(value) for value in control_values]
        inactive_controls = active_controls.copy()
        inactive_controls[0] ^= 1
        for initial_controls, expected_sum in [(active_controls, 1), (inactive_controls, 0)]:
            # Include every control, the addend, the sum and all clean work wires.
            control_bits = "".join(str(bit) for bit in initial_controls)
            expected_bits = control_bits + "01" + f"0{expected_sum}" + "0" * len(wires["work"])
            assert qp.math.isclose(circuit(initial_controls)[int(expected_bits, 2)], 1.0, rtol=0)


class TestSemiAdderPPM:
    """Test the measurement-based (Pauli product) decomposition of qp.SemiAdder."""

    @pytest.mark.capture
    @pytest.mark.parametrize("num_controls", [0, 1, 2, 3])
    def test_graph_selects_ppm_with_spare_work_wire_budget(self, num_controls):
        """Graph planning selects PPM when the spare work-wire budget is sufficient."""
        base = qp.SemiAdder(
            range(num_controls, num_controls + 2),
            range(num_controls + 2, num_controls + 4),
            [num_controls + 4],
        )
        op = qp.ctrl(base, range(num_controls)) if num_controls else base
        graph = qp.decomposition.DecompositionGraph(
            [op],
            gate_set={
                "PPR_8": 2,
                "PauliMeasure": 1,
                "PauliX": 0,
                "PauliZ": 0,
                "GlobalPhase": 0,
            },
        )
        expected_rule = (
            "flip_zero_ctrl_values(controlled_semi_adder_ppm)" if num_controls else "semi_adder_ppm"
        )
        needed = num_controls + 2
        solution = graph.solve(num_work_wires=needed - 1)
        assert solution.decomposition(op, num_work_wires=needed - 1).name != expected_rule
        solution = graph.solve(num_work_wires=needed)
        assert solution.decomposition(op, num_work_wires=needed).name == expected_rule

    @pytest.mark.parametrize(
        ("num_y_wires", "num_provided", "expected"),
        [(4, 0, 5), (4, 3, 2), (4, 5, 0), (4, 7, 0), (1, 0, 2)],
    )
    def test_work_wires(self, num_y_wires, num_provided, expected):
        """The ladder needs the carries, the shared auxiliary qubit and one wire held at |0>."""
        spec = _semi_adder_ppm_work_wires(y_wires=Wire[num_y_wires], work_wires=Wire[num_provided])
        assert spec == {"zeroed": expected}

    @pytest.mark.capture
    @pytest.mark.parametrize("num_provided", [0, 2])
    def test_ppm_allocates_missing_work_wires(self, num_provided):
        """Test that the work wires that were not provided are allocated and given back."""
        import jax

        jaxpr = jax.make_jaxpr(qp.capture.subroutine(_semi_adder_ppm))(
            Wires([0, 1]), Wires([2, 3]), list(range(4, 4 + num_provided))
        )
        eqns = jaxpr.eqns[0].params["jaxpr"].eqns
        allocations = [eqn for eqn in eqns if str(eqn.primitive) == "allocate"]
        assert len(allocations) == 1
        # the ladder needs len(y_wires) + 1 = 3 work wires in total
        assert allocations[0].params["num_wires"] == 3 - num_provided
        assert allocations[0].params["restored"] is True
        assert len([eqn for eqn in eqns if str(eqn.primitive) == "deallocate"]) == 1

    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        ("num_x_wires", "num_y_wires"),
        [(1, 1), (1, 2), (2, 2), (3, 2), (2, 3), (3, 3), (2, 4), (4, 4)],
    )
    def test_ppm_correctness(self, num_x_wires, num_y_wires, seed):
        """Test that the PPM decomposition equals SemiAdder amplitude by amplitude, global phase included."""

        x_wires = list(range(num_x_wires))
        y_wires = list(range(num_x_wires, num_x_wires + num_y_wires))
        work_wires = list(range(num_x_wires + num_y_wires, num_x_wires + 2 * num_y_wires + 1))
        num_wires = num_x_wires + 2 * num_y_wires + 1

        def prepare():
            rng = np.random.default_rng(seed)
            for wire in x_wires + y_wires:
                qp.RY(float(rng.uniform(0.4, 2.4)), wires=wire)
                qp.RZ(float(rng.uniform(0.4, 2.4)), wires=wire)
            for control, target in zip(x_wires + y_wires, (x_wires + y_wires)[1:]):
                qp.CNOT(wires=[control, target])

        @qp.qnode(qp.device("lightning.qubit", wires=num_wires))
        def reference():
            prepare()
            _semi_adder_standard(x_wires, y_wires, work_wires[: num_y_wires - 1])
            return qp.state()

        @qp.qjit(capture=True)
        @qp.transforms.to_ppr
        @qp.qnode(qp.device("lightning.qubit", wires=num_wires))
        def ppm():
            prepare()
            _semi_adder_ppm(Wires(x_wires), Wires(y_wires), work_wires)
            return qp.state()

        expected = np.asarray(reference())
        for _ in range(2):
            assert qp.math.allclose(ppm(), expected)

    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        ("num_x_wires", "num_y_wires", "x", "y"),
        [
            (1, 1, 1, 1),
            (2, 2, 1, 0),
            (2, 2, 3, 3),
            (1, 3, 1, 6),
            (3, 2, 5, 2),
            (4, 4, 11, 9),
        ],
    )
    def test_ppm_arithmetic_and_clean_work_wires(self, num_x_wires, num_y_wires, x, y):
        """Test that the PPM decomposition adds correctly and returns every work wire to |0>."""
        x_wires = list(range(num_x_wires))
        y_wires = list(range(num_x_wires, num_x_wires + num_y_wires))
        work_wires = list(range(num_x_wires + num_y_wires, num_x_wires + 2 * num_y_wires + 1))
        num_wires = num_x_wires + 2 * num_y_wires + 1

        @qp.qjit(capture=True)
        @qp.transforms.to_ppr
        @qp.qnode(qp.device("lightning.qubit", wires=num_wires))
        def circuit():
            for i, wire in enumerate(reversed(x_wires)):
                if (x >> i) & 1:
                    qp.X(wire)
            for i, wire in enumerate(reversed(y_wires)):
                if (y >> i) & 1:
                    qp.X(wire)
            _semi_adder_ppm(Wires(x_wires), Wires(y_wires), work_wires)
            return qp.probs(wires=y_wires), qp.probs(wires=work_wires)

        y_probs, work_probs = circuit()
        # x is truncated to the size of y_wires, which does not change the sum modulo 2**len(y)
        assert np.isclose(y_probs[(x + y) % 2**num_y_wires], 1.0)
        assert np.isclose(work_probs[0], 1.0)
