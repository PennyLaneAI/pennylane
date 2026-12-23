# Copyright 2018-2021 Xanadu Quantum Technologies Inc.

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
Unit tests for the qp.simplify function
"""

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.core.qscript import QuantumScript


def build_op():
    """Return function to build nested operator."""

    return qp.adjoint(
        qp.prod(
            qp.RX(1, 0) ** 1,
            qp.RY(1, 0),
            qp.prod(qp.adjoint(qp.PauliX(0)), qp.RZ(1, 0)),
            qp.RX(1, 0),
        )
    )


simplified_op = qp.prod(
    qp.RX(4 * np.pi - 1, 0),
    qp.RZ(4 * np.pi - 1, 0),
    qp.PauliX(0),
    qp.RY(4 * np.pi - 1, 0),
    qp.RX(4 * np.pi - 1, 0),
)


class TestSimplifyOperators:
    """Tests for the qp.simplify method used with operators."""

    def test_simplify_method_with_default_depth(self):
        """Test simplify method with default depth."""
        op = build_op()

        s_op = qp.simplify(op)
        assert isinstance(s_op, qp.ops.Prod)
        assert s_op.data == simplified_op.data
        assert s_op.wires == simplified_op.wires
        assert s_op.arithmetic_depth == simplified_op.arithmetic_depth

    def test_simplify_method_with_queuing(self):
        """Test the simplify method while queuing."""
        with qp.queuing.AnnotatedQueue() as q:
            op = build_op()
            s_op = qp.simplify(op)

        assert len(q) == 1
        assert q.queue[0] is s_op

    def test_simplify_unsupported_object_raises_error(self):
        """Test that an error is raised when trying to simplify an unsupported object."""
        with pytest.raises(ValueError, match="Cannot simplify the object"):
            qp.simplify("unsupported type")

    @pytest.mark.jax
    @pytest.mark.pl2do(reason="this does not work now that wires are traced pytree leaves")
    def test_jit_simplification(self):
        """Test that simplification can be jitted."""

        import jax

        sum_op = qp.sum(qp.PauliX(0), qp.PauliX(0))
        simp_op = jax.jit(qp.simplify)(sum_op)

        qp.assert_equal(
            simp_op, qp.s_prod(2.0, qp.PauliX(0)), check_interface=False, check_trainability=False
        )


class TestSimplifyTapes:
    """Tests for the qp.simplify method used with tapes."""

    @pytest.mark.parametrize("shots", [None, 100])
    def test_simplify_tape(self, shots):
        """Test the simplify method with a tape."""
        with qp.queuing.AnnotatedQueue() as q_tape:
            build_op()

        tape = QuantumScript.from_queue(q_tape, shots=shots)
        [s_tape], _ = qp.simplify(tape)
        assert len(s_tape) == 1
        s_op = s_tape[0]
        assert isinstance(s_op, qp.ops.Prod)
        assert s_op.data == simplified_op.data
        assert s_op.wires == simplified_op.wires
        assert s_op.arithmetic_depth == simplified_op.arithmetic_depth
        assert tape.shots == s_tape.shots

    def test_execute_simplified_tape(self):
        """Test the execution of a simplified tape."""
        dev = qp.device("default.qubit", wires=2)
        with qp.queuing.AnnotatedQueue() as q_tape:
            qp.prod(qp.prod(qp.PauliX(0) ** 1, qp.PauliX(0)), qp.PauliZ(1))
            qp.expval(op=qp.PauliZ(1))

        tape = QuantumScript.from_queue(q_tape)
        simplified_tape_op = qp.PauliZ(1)
        [s_tape], _ = qp.simplify(tape)
        s_op = s_tape.operations[0]
        assert isinstance(s_op, qp.PauliZ)
        assert s_op.data == simplified_tape_op.data
        assert s_op.wires == simplified_tape_op.wires
        assert s_op.arithmetic_depth == simplified_tape_op.arithmetic_depth
        assert dev.execute(tape) == dev.execute(s_tape)


class TestSimplifyMeasurements:
    """Tests for the qp.simplify method used with measurement processes."""

    @pytest.mark.parametrize("measure", [qp.expval, qp.var, qp.sample, qp.counts])
    def test_simplifies_observable(self, measure):
        """Test that only the observable changes, on a new measurement."""
        obs = qp.sum(qp.Z(0))
        mp = measure(obs)
        qp.assert_equal(qp.simplify(mp), measure(qp.Z(0)))
        qp.assert_equal(mp, measure(obs))

    def test_keeps_counts_all_outcomes(self):
        """Test that counts of zero are still returned after simplifying a circuit."""

        @qp.qnode(qp.device("default.qubit"), shots=10)
        def circuit():
            qp.X(0)
            return qp.counts(qp.sum(qp.Z(0)), all_outcomes=True)

        assert circuit() == {1.0: 0, -1.0: 10}
        assert qp.simplify(circuit)() == {1.0: 0, -1.0: 10}

    def test_keeps_sample_dtype(self):
        """Test that samples still have the requested dtype after simplifying a circuit."""

        @qp.qnode(qp.device("default.qubit"), shots=10)
        def circuit():
            return qp.sample(qp.sum(qp.Z(0)), dtype="int8")

        assert circuit().dtype == np.dtype("int8")
        assert qp.simplify(circuit)().dtype == np.dtype("int8")


class TestSimplifyQNodes:  # pylint: disable=too-few-public-methods
    """Tests for the qp.simplify method used with qnodes."""

    def test_simplify_qnode(self):
        """Test the simplify method with a qnode."""
        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def qnode():
            qp.prod(qp.prod(qp.PauliX(0) ** 1, qp.PauliX(0)), qp.PauliZ(1))
            return qp.expval(op=qp.prod(qp.prod(qp.PauliX(0) ** 1, qp.PauliX(0)), qp.PauliZ(1)))

        simplified_tape_op = qp.PauliZ(1)

        s_qnode = qp.simplify(qnode)
        assert s_qnode() == qnode()

        tape = qp.workflow.construct_tape(s_qnode)()
        [s_tape], _ = s_qnode.compile_pipeline([tape])
        assert len(s_tape) == 2

        s_op = s_tape.operations[0]
        s_obs = s_tape.observables[0]
        assert isinstance(s_op, qp.PauliZ)
        assert s_op.data == simplified_tape_op.data
        assert s_op.wires == simplified_tape_op.wires
        assert s_op.arithmetic_depth == simplified_tape_op.arithmetic_depth
        assert isinstance(s_obs, qp.PauliZ)
        assert s_obs.data == simplified_tape_op.data
        assert s_obs.wires == simplified_tape_op.wires
        assert s_obs.arithmetic_depth == simplified_tape_op.arithmetic_depth


class TestSimplifyCallables:
    """Tests for the qp.simplify method used with callables."""

    def test_simplify_qfunc(self):
        """Test the simplify method with a qfunc."""
        dev = qp.device("default.qubit", wires=2)

        def qfunc():
            qp.prod(qp.prod(qp.PauliX(0) ** 1, qp.PauliX(0)), qp.PauliZ(1))
            return qp.probs(wires=0)

        simplified_tape_op = qp.PauliZ(1)

        s_qfunc = qp.simplify(qfunc)

        qnode = qp.QNode(qfunc, dev)
        s_qnode = qp.QNode(s_qfunc, dev)

        assert (s_qnode() == qnode()).all()
        s_tape = qp.workflow.construct_tape(s_qnode)()
        assert len(s_tape) == 2
        s_op = s_tape.operations[0]
        assert isinstance(s_op, qp.PauliZ)
        assert s_op.data == simplified_tape_op.data
        assert s_op.wires == simplified_tape_op.wires
        assert s_op.arithmetic_depth == simplified_tape_op.arithmetic_depth

    @pytest.mark.jax
    def test_jitting_simplified_qfunc(self):
        """Test that we can jit qnodes that have a simplified quantum function."""

        import jax

        @jax.jit
        @qp.qnode(qp.device("default.qubit", wires=1))
        @qp.simplify
        def circuit(x):
            qp.adjoint(qp.RX(x, wires=0))
            _ = qp.PauliX(0) ** 2
            return qp.expval(qp.PauliY(0))

        x = jax.numpy.array(4 * jax.numpy.pi + 0.1)
        res = circuit(x)
        assert qp.math.allclose(res, jax.numpy.sin(x))

        grad = jax.grad(circuit)(x)
        assert qp.math.allclose(grad, jax.numpy.cos(x))
