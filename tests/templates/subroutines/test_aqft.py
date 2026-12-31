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
"""
Unit tests for the aqft template.
"""

from collections import Counter

import hint_helpers
import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.testing import assert_decomposable


@pytest.mark.usefixtures("enable_and_disable_capture")
@pytest.mark.parametrize("order, n_qubits", [(0, 3), (2, 3), (3, 9)])
def test_standard_validity(order, n_qubits):
    """Check the operation using the assert_valid function."""
    op = qp.AQFT(order=order, wires=list(range(n_qubits)))
    qp.testing.assert_valid(op)


class TestAQFT:
    """Tests for the aqft operations"""

    @pytest.mark.parametrize("order,n_qubits", [(o, w) for w in range(2, 7) for o in range(w)])
    def test_AQFT_adjoint_identity(self, order, n_qubits, tol):
        """Test if after using the qp.adjoint transform the resulting operation is
        the inverse of AQFT."""

        dev = qp.device("default.qubit", wires=n_qubits)

        @qp.qnode(dev)
        def circ(n_qubits, order):
            qp.adjoint(qp.AQFT)(order=order, wires=range(n_qubits))
            qp.AQFT(order=order, wires=range(n_qubits))
            return qp.state()

        state = circ(n_qubits, order)
        assert np.allclose(state, np.eye(1, 2**n_qubits), atol=tol)

    def test_empty_wires(self):
        """Test if ValueError is raised for empty wires."""
        with pytest.raises(ValueError, match="AQFT on empty wires is not supported."):
            qp.AQFT(order=1, wires=[])

    @pytest.mark.parametrize("order", [-1, -5.4])
    def test_negative_order(self, order):
        """Test if ValueError is raised for negative orders"""
        with pytest.raises(ValueError, match="Order can not be less than 0"):
            qp.AQFT(order=order, wires=range(5))

    @pytest.mark.parametrize("order", [1.2, np.int32(41)])
    def test_float_order(self, order):
        """Test that only Python integers are accepted as order."""
        with pytest.raises(ValueError, match="The order must be an integer"):
            qp.AQFT(order=order, wires=range(2))

    @pytest.mark.parametrize("order", [5, 6])
    def test_higher_order(self, order):
        """Test that higher order recommends using capped order"""
        with pytest.warns(UserWarning, match="Using order = 4 instead"):
            qp.AQFT(order=order, wires=range(5))

    @pytest.mark.parametrize("wires", [3, 4, 5, 6, 8, 9])
    def test_matrix_higher_order(self, wires):
        """Test that the matrix from AQFT and QFT are same for higher order"""
        order = 8
        if wires < order + 1:
            with pytest.warns(UserWarning, match="The order .* is larger than or equal to"):
                m1 = qp.matrix(qp.AQFT(order=order, wires=range(wires)))
        else:
            m1 = qp.matrix(qp.AQFT(order=order, wires=range(wires)))

        m2 = qp.matrix(qp.QFT(wires=range(wires)))
        assert np.allclose(m1, m2)

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("order,wires", [(o, w) for w in range(2, 10) for o in range(w)])
    def test_decomposition_new(self, order, wires):
        """Tests the decomposition rule implemented with the new system."""
        op = qp.AQFT(order=order, wires=range(wires))

        assert_decomposable(op)

    @pytest.mark.capture
    @pytest.mark.parametrize("order,n_wires", [(0, 4), (1, 4), (2, 5), (3, 6), (5, 6)])
    def test_num_iters_hint(self, order, n_wires):
        """Test that the loop over the controlled phase shifts on the last wires carries a
        ``num-iters`` hint that reproduces the number of ``ControlledPhaseShift`` gates."""
        import jax

        rule = qp.list_decomps(qp.AQFT)[0]
        plxpr = jax.make_jaxpr(lambda: rule(wires=list(range(n_wires)), order=order))()
        ops = qp.testing.plxpr_to_tape(plxpr.jaxpr, plxpr.consts).operations
        num_cps = sum(isinstance(op, qp.ControlledPhaseShift) for op in ops)
        expected_hint = num_cps / n_wires
        assert hint_helpers.loop_hints(plxpr.jaxpr, skip_none=True) == [expected_hint]

    @pytest.mark.parametrize("order,wires", [(o, w) for w in range(2, 10) for o in range(w)])
    @pytest.mark.parametrize("rule", qp.list_decomps(qp.AQFT), ids=lambda rule: rule.name)
    def test_gates(self, order, wires, rule):
        """Each retained interaction distance d contributes wires - d phase shifts."""
        op = qp.AQFT(order=order, wires=range(wires))
        gates = qp.testing.decomp_rule_to_tape(op, rule).operations
        assert Counter(type(gate) for gate in gates) == Counter(
            {
                qp.Hadamard: wires,
                qp.ControlledPhaseShift: sum(wires - d for d in range(1, order + 1)),
                qp.SWAP: wires // 2,
            }
        )

    @pytest.mark.jax
    def test_jax_jit(self):
        import jax

        wires = 3
        dev = qp.device("default.qubit", wires=wires)

        @qp.qnode(dev)
        def circuit():
            qp.X(0)
            qp.Hadamard(1)
            qp.AQFT(order=1, wires=range(wires))
            return qp.state()

        jit_circuit = jax.jit(circuit)

        res = circuit()
        res2 = jit_circuit()
        assert qp.math.allclose(res, res2)
