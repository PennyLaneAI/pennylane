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
Tests for capturing nested plxpr.
"""

# pylint: disable=wrong-import-position


import pytest

import pennylane2 as qp

pytestmark = [pytest.mark.jax, pytest.mark.capture]

jax = pytest.importorskip("jax")

from pennylane2.capture.primitives import adjoint_transform_prim, ctrl_transform_prim, operator_p
from pennylane2.tape.plxpr_conversion import CollectOpsandMeas
from pennylane2.testing import assert_eqn_matches_op


class TestAdjointQfunc:
    """Tests for the adjoint transform."""

    def test_lazy_dispatch(self):
        """Test that the dispatch to capture happens at call time."""

        qp.capture.disable()

        adj_qfunc = qp.adjoint(qp.S)

        qp.capture.enable()

        jaxpr = jax.make_jaxpr(adj_qfunc)(0)
        assert jaxpr.eqns[0].primitive == adjoint_transform_prim
        assert_eqn_matches_op(jaxpr.eqns[0].params["jaxpr"].eqns[0], qp.S)

    def test_adjoint_qfunc(self):
        """Test that the adjoint qfunc transform can be captured."""

        def workflow(x):
            qp.adjoint(qp.PauliRot)(x, pauli_word="XY", wires=(0, 1))

        plxpr = jax.make_jaxpr(workflow)(0.5)

        assert len(plxpr.eqns) == 1
        assert plxpr.eqns[0].primitive == adjoint_transform_prim

        nested_jaxpr = plxpr.eqns[0].params["jaxpr"]
        assert nested_jaxpr.eqns[0].primitive == operator_p
        assert nested_jaxpr.eqns[0].params["op_cls"] is qp.PauliRot
        assert nested_jaxpr.eqns[0].params["pauli_word"][0] == ("XY",)

        with qp.queuing.AnnotatedQueue() as q:
            jax.core.eval_jaxpr(plxpr.jaxpr, plxpr.consts, 1.2)

        assert len(q) == 1
        qp.assert_equal(q.queue[0], qp.adjoint(qp.PauliRot(1.2, "XY", wires=(0, 1))))

    def test_adjoint_qfunc_rot(self):
        """Test that a captured callable preserves its symbolic adjoint."""

        def workflow(x, y, z):
            qp.adjoint(qp.Rot)(x, y, z, 0)

        plxpr = jax.make_jaxpr(workflow)(0.5, 0.7, 0.8)

        assert len(plxpr.eqns) == 1
        assert plxpr.eqns[0].primitive == adjoint_transform_prim

        nested_jaxpr = plxpr.eqns[0].params["jaxpr"]
        assert_eqn_matches_op(nested_jaxpr.eqns[0], qp.Rot)

        with qp.queuing.AnnotatedQueue() as q:
            jax.core.eval_jaxpr(plxpr.jaxpr, plxpr.consts, -1.0, -2.0, -3.0)

        assert len(q) == 1
        qp.assert_equal(q.queue[0], qp.adjoint(qp.Rot(-1.0, -2.0, -3.0, 0)))

    @pytest.mark.parametrize("eqn_out", (None, 2))
    def test_multiple_ops_and_classical_processing(self, eqn_out):
        """Tests applying the adjoint transform with multiple operations and classical processing."""

        def func(x, w):  # pylint: disable=inconsistent-return-statements
            qp.X(w)
            qp.IsingXX(2 * x + 1, (w, w + 1))
            if eqn_out is None:
                return
            return eqn_out  # should be ignored by transform

        def workflow(x):
            return qp.adjoint(func)(x, 5)

        plxpr = jax.make_jaxpr(workflow)(0.5)

        with qp.queuing.AnnotatedQueue() as q:
            out = jax.core.eval_jaxpr(plxpr.jaxpr, plxpr.consts, 1.2)

        assert out == []
        assert workflow(0.5) is None

        expected_op1 = qp.adjoint(qp.IsingXX(jax.numpy.array(2 * 1.2 + 1), wires=(5, 6)))
        qp.assert_equal(q.queue[0], expected_op1)
        expected_op2 = qp.adjoint(qp.X(5))
        qp.assert_equal(q.queue[1], expected_op2)

        assert len(q.queue) == 2

        assert plxpr.eqns[0].primitive == adjoint_transform_prim

        inner_plxpr = plxpr.eqns[0].params["jaxpr"]
        assert len(inner_plxpr.eqns) == 5

    def test_nested_adjoint(self):
        """Test that adjoint can be nested multiple times."""

        def workflow(w):
            return qp.adjoint(qp.adjoint(qp.X))(w)

        plxpr = jax.make_jaxpr(workflow)(10)

        assert plxpr.eqns[0].primitive == adjoint_transform_prim
        assert plxpr.eqns[0].params["jaxpr"].eqns[0].primitive == adjoint_transform_prim
        assert_eqn_matches_op(plxpr.eqns[0].params["jaxpr"].eqns[0].params["jaxpr"].eqns[0], qp.X)

        with qp.queuing.AnnotatedQueue() as q:
            out = jax.core.eval_jaxpr(plxpr.jaxpr, plxpr.consts, 10)

        assert out == []
        qp.assert_equal(q.queue[0], qp.adjoint(qp.adjoint(qp.X(10))))

    def test_qfunc_with_closure_tracer(self):
        """Test that we can take the adjoint of a qfunc with a closure variable tracer."""

        def workflow(x):
            def qfunc(wire):  # x is closure variable and a tracer
                qp.RX(x, wire)

            qp.adjoint(qfunc)(2)

        jaxpr = jax.make_jaxpr(workflow)(0.5)

        assert jaxpr.eqns[0].primitive == adjoint_transform_prim
        assert jaxpr.eqns[0].params["n_consts"] == 1
        assert len(jaxpr.eqns[0].invars) == 2  # one const, one arg

        with qp.queuing.AnnotatedQueue() as q:
            jax.core.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, 2.5)

        assert len(q) == 1
        qp.assert_equal(q.queue[0], qp.adjoint(qp.RX(2.5, 2)))

    def test_adjoint_grad(self):
        """Test that adjoint differentiated with grad can be captured."""
        from pennylane2.capture.primitives import jacobian_prim, qnode_prim

        @qp.grad
        @qp.qnode(qp.device("default.qubit", wires=1))
        def workflow(x):
            qp.adjoint(qp.RX)(x + 0.3, 0)
            return qp.expval(qp.Z(0))

        plxpr = jax.make_jaxpr(workflow)(0.5)

        assert len(plxpr.eqns) == 1
        grad_eqn = plxpr.eqns[0]
        assert grad_eqn.primitive == jacobian_prim
        assert set(grad_eqn.params.keys()) == {
            "argnums",
            "n_consts",
            "jaxpr",
            "method",
            "h",
            "fn",
            "scalar_out",
        }
        assert grad_eqn.params["argnums"] == (0,)
        assert grad_eqn.params["n_consts"] == 0
        assert grad_eqn.params["method"] == "auto"
        assert grad_eqn.params["h"] == 1e-6
        assert len(grad_eqn.params["jaxpr"].eqns) == 1

        qnode_eqn = grad_eqn.params["jaxpr"].eqns[0]
        assert qnode_eqn.primitive == qnode_prim
        adjoint_eqn = qnode_eqn.params["qfunc_jaxpr"].eqns[1]
        assert adjoint_eqn.primitive == adjoint_transform_prim
        assert_eqn_matches_op(adjoint_eqn.params["jaxpr"].eqns[0], qp.RX)


@pytest.mark.usefixtures("enable_disable_dynamic_shapes")
class TestAdjointDynamicShapes:

    def test_dynamic_shape_input(self):
        """Test that the adjoint transform can accept arrays with dynamic shapes."""

        def f(x):
            qp.adjoint(qp.RX)(x, 0)

        jaxpr = jax.make_jaxpr(f, abstracted_axes=("a",))(jax.numpy.arange(4))

        tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts, 2, jax.numpy.arange(2))
        expected = qp.adjoint(qp.RX(jax.numpy.arange(2), 0))
        qp.assert_equal(tape[0], expected)

    def test_execution_of_dynamic_array_creation(self):
        """Test that the inner function can create a dynamic array."""

        def f(i):
            x = jax.numpy.arange(i)
            qp.RX(x, i)

        def w(i):
            qp.adjoint(f)(i)

        jaxpr = jax.make_jaxpr(w)(2)
        collector = CollectOpsandMeas()
        collector.eval(jaxpr.jaxpr, jaxpr.consts, 3)

        expected = qp.adjoint(qp.RX(jax.numpy.arange(3), 3))
        qp.assert_equal(expected, collector.state["ops"][0])

    def test_complicated_dynamic_shape_input(self):
        """Test a dynamic shape input with a more complicate shape."""

        def g(x, y):
            qp.RX(x["a"], 0)
            qp.RY(y, 0)

        def f(x, y):
            qp.adjoint(g)(x, y)

        x_a_axes = {0: "n"}
        y_axes = {0: "m"}
        x = {"a": jax.numpy.arange(2)}
        y = jax.numpy.arange(3)

        abstracted_axes = ({"a": x_a_axes}, y_axes)
        jaxpr = jax.make_jaxpr(f, abstracted_axes=abstracted_axes)(x, y)
        tape = qp.testing.plxpr_to_tape(
            jaxpr.jaxpr, jaxpr.consts, 3, 4, jax.numpy.arange(3), jax.numpy.arange(4)
        )

        op1 = qp.adjoint(qp.RY(jax.numpy.arange(4), 0))
        op2 = qp.adjoint(qp.RX(jax.numpy.arange(3), 0))
        qp.assert_equal(op1, tape[0])
        qp.assert_equal(op2, tape[1])

    def test_dynamic_shape_matches_arg(self):
        """Test that a dynamically shaped array can have a shape that matches another arg."""

        def f(i, x):
            return qp.RX(x, i)

        def workflow(i):
            return qp.adjoint(f)(i, jax.numpy.arange(i))

        jaxpr = jax.make_jaxpr(workflow)(3)
        tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts, 4)
        assert len(tape) == 1
        op1 = qp.adjoint(qp.RX(jax.numpy.arange(4), wires=4))
        qp.assert_equal(op1, tape[0])

    def test_dynamic_shape_before_matching_arg(self):
        """Test that a dynamically shaped array can have a shape that matches another arg."""

        def workflow(i):
            return qp.adjoint(qp.RX)(jax.numpy.arange(i), i)

        jaxpr = jax.make_jaxpr(workflow)(3)
        tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts, 4)
        assert len(tape) == 1
        op1 = qp.adjoint(qp.RX(jax.numpy.arange(4), wires=4))
        qp.assert_equal(op1, tape[0])


class TestCtrlQfunc:
    """Tests for the ctrl primitive."""

    def test_empty_controls(self):
        """Empty controls preserve the captured function and its return value."""

        def qfunc(angle):
            qp.RX(angle, wires=0)
            return angle

        closed = jax.make_jaxpr(qp.ctrl(qfunc, control=[]))(0.123)
        assert len(closed.eqns) == 1
        assert_eqn_matches_op(closed.eqns[0], qp.RX)
        assert closed.jaxpr.outvars == [closed.jaxpr.invars[0]]

    def test_lazy_dispatch_ctrl(self):
        """Test that the dispatch to capture happens at call time."""

        qp.capture.disable()

        adj_qfunc = qp.ctrl(qp.S, 1)

        qp.capture.enable()

        jaxpr = jax.make_jaxpr(adj_qfunc)(0)
        assert jaxpr.eqns[0].primitive == ctrl_transform_prim
        assert jaxpr.eqns[0].invars[1].val == 1
        assert_eqn_matches_op(jaxpr.eqns[0].params["jaxpr"].eqns[0], qp.S)

    def test_operator_type_input(self):
        """Test that an operator type can be the callable."""

        def f(x, w):
            return qp.ctrl(qp.RX, 1)(x, w)

        plxpr = jax.make_jaxpr(f)(0.5, 0)

        with qp.queuing.AnnotatedQueue() as q:
            out = jax.core.eval_jaxpr(plxpr.jaxpr, plxpr.consts, 1.2, 2)

        assert f(0.5, 0) is None
        assert out == []
        expected = qp.ctrl(qp.RX(1.2, 2), 1)
        qp.assert_equal(q.queue[0], expected)

        assert plxpr.eqns[0].primitive == ctrl_transform_prim
        assert plxpr.eqns[0].invars[-1].val
        assert plxpr.eqns[0].params["n_control"] == 1
        assert plxpr.eqns[0].params["n_work_wires"] == 0
        assert plxpr.eqns[0].params["n_consts"] == 0

    def test_dynamic_control_wires(self):
        """Test that control wires can be dynamic."""

        def f(w1, w2, w3):
            return qp.ctrl(qp.X, (w2, w3))(w1)

        plxpr = jax.make_jaxpr(f)(4, 5, 6)

        with qp.queuing.AnnotatedQueue() as q:
            out = jax.core.eval_jaxpr(plxpr.jaxpr, plxpr.consts, 1, 2, 3)

        assert out == []
        expected = qp.ops.ControlledOp2(qp.X(1), control_wires=[2, 3])
        qp.assert_equal(q.queue[0], expected)
        assert len(q) == 1

        assert plxpr.eqns[0].primitive == ctrl_transform_prim
        assert [value.val for value in plxpr.eqns[0].invars[-2:]] == [True, True]
        assert plxpr.eqns[0].params["n_control"] == 2
        assert plxpr.eqns[0].params["n_work_wires"] == 0

    @pytest.mark.parametrize("work_wires", [None, [], 3, [3], [3, 4]])
    def test_work_wires(self, work_wires):
        """Concrete work wires are operands and preserve their labels when evaluated."""

        def f(w):
            return qp.ctrl(qp.S, (1, 2), work_wires=work_wires)(w)

        plxpr = jax.make_jaxpr(f)(6)

        with qp.queuing.AnnotatedQueue() as q:
            out = jax.core.eval_jaxpr(plxpr.jaxpr, plxpr.consts, 5)

        assert out == []
        expected = qp.ctrl(qp.S(5), (1, 2), work_wires=work_wires)
        qp.assert_equal(q.queue[0], expected)
        assert len(q) == 1

        eqn = plxpr.eqns[0]
        expected_wires = [] if work_wires is None else list(qp.wires.Wires(work_wires))
        assert "work_wires" not in eqn.params
        assert eqn.params["n_work_wires"] == len(expected_wires)
        assert [var.val for var in eqn.invars[5:]] == expected_wires
        tape = qp.testing.plxpr_to_tape(plxpr.jaxpr, plxpr.consts, 5)
        qp.assert_equal(tape[0], expected)

    @pytest.mark.parametrize("work_wire_type", ["zeroed", "borrowed"])
    @pytest.mark.parametrize("container", [list, tuple, qp.wires.Wires, jax.numpy.array])
    def test_dynamic_work_wires(self, work_wire_type, container):
        """Work-wire operands survive tracing and use the labels supplied at evaluation."""

        def circuit(theta, target, control, value, work):
            qp.ctrl(
                qp.RX,
                control=[control, 1],
                control_values=[value, True],
                work_wires=container([work, 4]),
                work_wire_type=work_wire_type,
            )(theta, target)

        with jax.checking_leaks():
            plxpr = jax.make_jaxpr(circuit)(0.2, 0, 2, True, 3)

        eqn = plxpr.eqns[-1]
        assert eqn.primitive == ctrl_transform_prim
        assert "work_wires" not in eqn.params
        assert eqn.params["n_work_wires"] == 2
        assert eqn.params["work_wire_type"] == work_wire_type
        if container is not jax.numpy.array:
            assert eqn.invars[-2] == plxpr.jaxpr.invars[-1]
            assert eqn.invars[-1].val == 4

        collector = CollectOpsandMeas()
        collector.eval(plxpr.jaxpr, plxpr.consts, 0.7, 5, 6, False, 7)
        (op,) = collector.state["ops"]

        expected = qp.ctrl(
            qp.RX(0.7, 5),
            control=[6, 1],
            control_values=[False, True],
            work_wires=[7, 4],
            work_wire_type=work_wire_type,
        )
        assert isinstance(op, qp.ops.Controlled2)
        qp.assert_equal(op, expected)
        tape = qp.testing.plxpr_to_tape(plxpr.jaxpr, plxpr.consts, 0.7, 5, 6, False, 7)
        qp.assert_equal(tape[0], expected)

    @pytest.mark.parametrize("work_wire_type", ["zeroed", "borrowed"])
    def test_nested_dynamic_work_wires(self, work_wire_type):
        """A nested callable control can capture a work wire from its enclosing trace."""

        def circuit(theta, work):
            def body(angle):
                qp.ctrl(qp.RX, [1, 2], work_wires=[work], work_wire_type=work_wire_type)(angle, 0)

            qp.ctrl(body, 3)(theta)

        with jax.checking_leaks():
            plxpr = jax.make_jaxpr(circuit)(0.2, 4)

        collector = CollectOpsandMeas()
        collector.eval(plxpr.jaxpr, plxpr.consts, 0.7, 5)
        (op,) = collector.state["ops"]

        expected = qp.ctrl(qp.RX(0.7, 0), [3, 1, 2], work_wires=[5], work_wire_type=work_wire_type)
        qp.assert_equal(op, expected)

    @pytest.mark.parametrize("work_wire_type", ["zeroed", "borrowed"])
    def test_controlled2_rule_forwards_work_wires(self, work_wire_type):
        """Controlled2 rule arguments can be forwarded to a callable control without patching."""

        @qp.register_resources(
            {
                qp.ctrl(
                    qp.RX(qp.typing.Float, qp.typing.Wire[1]),
                    qp.typing.Wire[2],
                    work_wires=qp.typing.Wire[1],
                    work_wire_type=work_wire_type,
                ): 1
            },
            name="rule",
        )
        def rule(base, control_wires, control_values, work_wires, work_wire_type):
            qp.ctrl(
                qp.RX,
                control=control_wires,
                control_values=control_values,
                work_wires=work_wires,
                work_wire_type=work_wire_type,
            )(*base.data, wires=base.wires)

        def circuit(theta, work):
            with qp.capture.pause():
                op = qp.ops.ControlledOp2(
                    qp.RX(theta, 0), [1, 2], work_wires=[work], work_wire_type=work_wire_type
                )
            rule(**op.arguments)

        with jax.checking_leaks():
            plxpr = jax.make_jaxpr(circuit)(0.2, 3)

        eqn = plxpr.eqns[-1]
        assert eqn.primitive == ctrl_transform_prim
        assert eqn.params["n_work_wires"] == 1
        assert "work_wires" not in eqn.params
        assert eqn.invars[-1] == plxpr.jaxpr.invars[-1]

        collector = CollectOpsandMeas()
        collector.eval(plxpr.jaxpr, plxpr.consts, 0.7, 4)
        (op,) = collector.state["ops"]
        expected = qp.ctrl(qp.RX(0.7, 0), [1, 2], work_wires=[4], work_wire_type=work_wire_type)
        qp.assert_equal(op, expected)

    @pytest.mark.parametrize("work_wire_type", ["zeroed", "borrowed"])
    def test_work_wire_type(self, work_wire_type):
        """Test that work_wire_type is forwarded to each inner operator."""

        def f(w):
            return qp.ctrl(qp.S, (1, 2), work_wires=[3], work_wire_type=work_wire_type)(w)

        plxpr = jax.make_jaxpr(f)(6)

        with qp.queuing.AnnotatedQueue() as q:
            out = jax.core.eval_jaxpr(plxpr.jaxpr, plxpr.consts, 5)

        assert out == []
        expected = qp.ctrl(qp.S(5), (1, 2), work_wires=[3], work_wire_type=work_wire_type)
        qp.assert_equal(q.queue[0], expected)
        assert q.queue[0].work_wire_type == work_wire_type
        assert plxpr.eqns[0].params["work_wire_type"] == work_wire_type

    @pytest.mark.parametrize("container", (list, tuple))
    def test_control_values(self, container):
        """Test that integer control values are captured as Booleans."""

        def f(z):
            return qp.ctrl(qp.RZ, (3, 4), container((0, 1)))(z, 0)

        plxpr = jax.make_jaxpr(f)(0.5)

        with qp.queuing.AnnotatedQueue() as q:
            out = jax.core.eval_jaxpr(plxpr.jaxpr, plxpr.consts, 5.4)

        assert out == []
        expected = qp.ctrl(qp.RZ(5.4, 0), (3, 4), [False, True])
        qp.assert_equal(q.queue[0], expected)
        assert len(q) == 1

        assert [value.val for value in plxpr.eqns[0].invars[-2:]] == [False, True]
        assert all(value.aval.dtype == bool for value in plxpr.eqns[0].invars[-2:])
        assert plxpr.eqns[0].params["n_control"] == 2

    @pytest.mark.parametrize(
        "false_value, true_value", [(False, True), (0, -2)], ids=["bool", "int"]
    )
    def test_traced_scalar_control_value(self, false_value, true_value):
        """Test that bare dynamic control values for singly-controlled operators and regions
        can be used."""

        def body(wire):
            qp.H(wire)
            qp.Z(wire)

        def circuit(value):
            qp.ctrl(qp.X(1), control=0, control_values=value)
            qp.ctrl(qp.Y, control=0, control_values=value)(2)
            qp.ctrl(body, control=0, control_values=value)(3)

        plxpr = jax.make_jaxpr(circuit)(false_value)
        for value in (false_value, true_value):
            tape = qp.testing.plxpr_to_tape(plxpr.jaxpr, plxpr.consts, value)
            assert tape.operations == [
                qp.ctrl(op, control=0, control_values=[bool(value)])
                for op in (qp.X(1), qp.Y(2), qp.H(3), qp.Z(3))
            ]

    def test_non_boolean_control_values(self):
        """Concrete control values retain Python truth-value conversion during capture."""

        def circuit(x):
            qp.ctrl(qp.RX, (0, 1, 2), control_values=["", None, 5])(x, 3)

        plxpr = jax.make_jaxpr(circuit)(0.5)
        ctrl_eqn = plxpr.eqns[0]
        assert ctrl_eqn.primitive == ctrl_transform_prim
        assert [value.val for value in ctrl_eqn.invars[-3:]] == [False, False, True]
        assert all(value.aval.dtype == bool for value in ctrl_eqn.invars[-3:])

    @pytest.mark.parametrize("container, static_first", ((tuple, False), (list, True)))
    def test_mixed_control_values(self, container, static_first):
        """Capture supplies runtime control-value operands for qjit lowering."""

        def circuit(x, val):
            values = (True, val) if static_first else (val, True)
            qp.ctrl(qp.RX, (0, 1), container(values))(x, 2)

        with jax.checking_leaks():
            plxpr = jax.make_jaxpr(circuit)(0.5, False)

        assert len(plxpr.eqns) == 1
        ctrl_eqn = plxpr.eqns[0]
        assert ctrl_eqn.primitive == ctrl_transform_prim
        assert "control_values" not in ctrl_eqn.params
        assert ctrl_eqn.params["n_control"] == 2
        value_args = ctrl_eqn.invars[-2:]
        assert value_args[int(static_first)] == plxpr.jaxpr.invars[1]
        assert value_args[1 - int(static_first)].val
        assert [wire.val for wire in ctrl_eqn.invars[-4:-2]] == [0, 1]

        with qp.queuing.AnnotatedQueue() as queue:
            jax.core.eval_jaxpr(plxpr.jaxpr, plxpr.consts, 1.2, False)
        expected_values = [True, False] if static_first else [False, True]
        qp.assert_equal(queue.queue[0], qp.ctrl(qp.RX(1.2, 2), (0, 1), expected_values))

    def test_nested_control(self):
        """Test that control can be nested."""

        def f(x, w1, w2):
            f1 = qp.ctrl(qp.Rot, w1)
            return qp.ctrl(f1, w2)(x, 0.5, 2 * x, 0)

        plxpr = jax.make_jaxpr(f)(-0.5, 1, 2)

        # First equation of plxpr is the multiplication of x by 2
        assert plxpr.eqns[1].params["n_consts"] == 1  # w1 is a const for the outer `ctrl`
        assert (
            plxpr.eqns[1].invars[0] is plxpr.jaxpr.invars[1]
        )  # first input is first control wire, const
        assert plxpr.eqns[1].invars[1] is plxpr.jaxpr.invars[0]  # second input is x, first arg
        assert plxpr.eqns[1].invars[-2] is plxpr.jaxpr.invars[2]  # second control wire
        assert len(plxpr.eqns[1].invars) == 7  # one const, 4 args, one control wire and value

        with qp.queuing.AnnotatedQueue() as q:
            jax.core.eval_jaxpr(plxpr.jaxpr, plxpr.consts, 1.2, 3, 4)

        target = qp.Rot(1.2, 0.5, jax.numpy.array(2 * 1.2), wires=0)
        expected = qp.ctrl(qp.ctrl(target, 3), 4)
        qp.assert_equal(q.queue[0], expected)

    @pytest.mark.parametrize("include_s", (True, False))
    def test_extended_qfunc(self, include_s):
        """Test that the qfunc can contain multiple operations and classical processing."""

        def qfunc(x, wire, include_s=True):
            qp.RX(2 * x, wire)
            qp.RY(x + 1, wire + 1)
            if include_s:
                qp.S(wire)

        def workflow(wire):
            qp.ctrl(qfunc, 0)(0.5, wire, include_s=include_s)

        jaxpr = jax.make_jaxpr(workflow)(1)

        with qp.queuing.AnnotatedQueue() as q:
            jax.core.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, 2)

        expected0 = qp.ctrl(qp.RX(jax.numpy.array(1.0), 2), 0)
        expected1 = qp.ctrl(qp.RY(jax.numpy.array(1.5), 3), 0)
        assert len(q.queue) == 2 + include_s
        qp.assert_equal(q.queue[0], expected0)
        qp.assert_equal(q.queue[1], expected1)
        if include_s:
            qp.assert_equal(q.queue[2], qp.ctrl(qp.S(2), 0))

        eqn = jaxpr.eqns[0]
        assert eqn.invars[-1].val
        assert eqn.params["n_consts"] == 0
        assert eqn.params["n_control"] == 1
        assert eqn.params["n_work_wires"] == 0

        assert len(eqn.params["jaxpr"].eqns) == 5 + include_s

    def test_ctrl_grad(self):
        """Test that ctrl differentiated with grad can be captured."""
        from pennylane2.capture.primitives import jacobian_prim, qnode_prim

        @qp.grad
        @qp.qnode(qp.device("default.qubit", wires=2))
        def workflow(x):
            qp.Hadamard(1)
            qp.ctrl(qp.RX, control=1)(x + 0.3, 0)
            return qp.expval(qp.Z(0))

        plxpr = jax.make_jaxpr(workflow)(0.5)

        assert len(plxpr.eqns) == 1
        grad_eqn = plxpr.eqns[0]
        assert grad_eqn.primitive == jacobian_prim
        assert set(grad_eqn.params.keys()) == {
            "argnums",
            "n_consts",
            "jaxpr",
            "method",
            "h",
            "fn",
            "scalar_out",
        }
        assert grad_eqn.params["argnums"] == (0,)
        assert grad_eqn.params["n_consts"] == 0
        assert grad_eqn.params["method"] == "auto"
        assert grad_eqn.params["h"] == 1e-6
        assert len(grad_eqn.params["jaxpr"].eqns) == 1

        qnode_eqn = grad_eqn.params["jaxpr"].eqns[0]
        assert qnode_eqn.primitive == qnode_prim
        ctrl_eqn = qnode_eqn.params["qfunc_jaxpr"].eqns[2]
        assert ctrl_eqn.primitive == ctrl_transform_prim
        assert_eqn_matches_op(ctrl_eqn.params["jaxpr"].eqns[0], qp.RX)

    def test_pytree_input(self):
        """Test that ctrl can accept pytree inputs."""

        def g(x):
            qp.RX(x["a"], x["wire"])

        def f(x):
            qp.ctrl(g, [1])(x)

        jaxpr = jax.make_jaxpr(f)({"a": 0.5, "wire": 0})
        tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts, 0.5, 0)
        assert len(tape) == 1
        expected = qp.ctrl(qp.RX(0.5, 0), [1])
        qp.assert_equal(tape[0], expected)


@pytest.mark.usefixtures("enable_disable_dynamic_shapes")
class TestCtrlDynamicShapeInput:

    def test_dynamic_shape_input(self):
        """Test that ctrl can accept dynamic shape inputs."""

        def f(x):
            qp.ctrl(qp.RX, (2, 3))(x, 0)

        jaxpr = jax.make_jaxpr(f, abstracted_axes=("a",))(jax.numpy.arange(4))

        tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts, 2, jax.numpy.arange(2))
        expected = qp.ctrl(qp.RX(jax.numpy.arange(2), 0), (2, 3))
        qp.assert_equal(tape[0], expected)

    def test_execution_of_dynamic_array_creation(self):
        """Test that the inner function can create a dynamic array."""

        def f(i):
            x = jax.numpy.arange(i)
            qp.RX(x, i)

        def w(i):
            qp.ctrl(f, 4)(i)

        jaxpr = jax.make_jaxpr(w)(2)
        collector = CollectOpsandMeas()
        collector.eval(jaxpr.jaxpr, jaxpr.consts, 3)

        expected = qp.ctrl(qp.RX(jax.numpy.arange(3), 3), 4)
        qp.assert_equal(expected, collector.state["ops"][0])

    def test_dynamic_shape_matches_arg(self):
        """Test that a dynamically shaped array can have a shape that matches another arg."""

        def f(i, x):
            return qp.RX(x, i)

        def workflow(i):
            return qp.ctrl(f, 2)(i, jax.numpy.arange(i))

        jaxpr = jax.make_jaxpr(workflow)(3)
        tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts, 4)
        assert len(tape) == 1
        op1 = qp.ctrl(qp.RX(jax.numpy.arange(4), wires=4), 2)
        qp.assert_equal(op1, tape[0])

    def test_dynamic_shape_before_matching_arg(self):
        """Test that a dynamically shaped array can have a shape that matches another arg."""

        def workflow(i):
            return qp.ctrl(qp.RX, 6)(jax.numpy.arange(i), i)

        jaxpr = jax.make_jaxpr(workflow)(3)
        tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts, 4)
        assert len(tape) == 1
        op1 = qp.ctrl(qp.RX(jax.numpy.arange(4), wires=4), 6)
        qp.assert_equal(op1, tape[0])
