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
Tests for capturing for while loops into jaxpr.
"""

from functools import partial

import numpy as np
import pytest

import pennylane2 as qp

pytestmark = [pytest.mark.jax, pytest.mark.capture]

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from pennylane2.capture.primitives import while_loop_prim  # pylint: disable=wrong-import-position
from pennylane2.testing import extract_all_primitives  # pylint: disable=wrong-import-position


class TestCaptureWhileLoop:
    """Tests for capturing for while loops into jaxpr."""

    @pytest.mark.parametrize("x", [1.6, 2.4])
    def test_while_loop_simple(self, x):
        """Test simple while-loop primitive"""

        def fn(x):

            @qp.while_loop(lambda x: x < 2)
            def loop(x):
                return x**2

            x2 = loop(x)
            return x2

        expected = x**2 if x < 2 else x
        result = fn(x)
        assert np.allclose(result, expected), f"Expected {expected}, but got {result}"

        jaxpr = jax.make_jaxpr(fn)(x)
        assert jaxpr.eqns[0].primitive == while_loop_prim
        res_ev_jxpr = jax.core.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, x)
        assert np.allclose(res_ev_jxpr, expected), f"Expected {expected}, but got {res_ev_jxpr}"

    @pytest.mark.parametrize("array", [jax.numpy.zeros(0), jax.numpy.zeros(5)])
    def test_while_loop_dynamic_array(self, array):
        """Test while loops with dynamic array inputs."""

        def fn(arg):

            a, b = jax.numpy.ones(arg.shape, dtype=float), jax.numpy.ones(arg.shape, dtype=float)

            # Note: lambda *_, idx: idx < 10 doesn't work - necessary keyword argument not provided
            @qp.while_loop(lambda *args: args[-1] < 10)
            def loop(a, b, idx):
                return a + b, b + a, idx + 2

            return loop(a, b, 0)

        res_arr1, res_arr2, res_idx = fn(array)
        expected = 2**5 * jax.numpy.ones(*array.shape)
        assert jax.numpy.allclose(res_arr1, res_arr2)
        assert jax.numpy.allclose(res_arr1, expected), f"Expected {expected}, but got {res_arr1}"

        jaxpr = jax.make_jaxpr(fn)(array)
        res_arr1_jxpr, res_arr2_jxpr, res_idx_jxpr = jax.core.eval_jaxpr(
            jaxpr.jaxpr, jaxpr.consts, array
        )

        assert np.allclose(res_arr1_jxpr, res_arr2_jxpr)
        assert np.allclose(res_arr1_jxpr, expected), f"Expected {expected}, but got {res_arr1_jxpr}"
        assert np.allclose(res_idx, res_idx_jxpr) and res_idx_jxpr == 10

    def test_error_during_body_fn(self):
        """Test that an error in the body function is reraised."""

        @qp.while_loop(lambda i: i < 5)
        def w(i):
            raise ValueError("my random error")

        with pytest.raises(ValueError, match="my random error"):
            _ = jax.make_jaxpr(w)(0)

    def test_condition_converted_to_bool(self):
        """Test that the cond condition output is converted to bool"""

        @qp.while_loop(lambda i: 5)
        def f(i):
            return i + 1

        jaxpr = jax.make_jaxpr(f)(0.0)
        cond = jaxpr.eqns[0].params["jaxpr_cond_fn"]
        assert cond.outvars[0].aval.dtype == jnp.bool


class TestCaptureCircuitsWhileLoop:
    """Tests for capturing for while loops into jaxpr in the context of quantum circuits."""

    def test_while_loop_capture(self):
        """Test that a while loop is correctly captured into a jaxpr."""
        dev = qp.device("default.qubit", wires=3)

        @qp.qnode(dev)
        def circuit():

            @qp.while_loop(lambda i: i < 3)
            def loop_fn(i):
                qp.RX(i, wires=0)
                return i + 1

            _ = loop_fn(0)

            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(circuit)()
        assert while_loop_prim in extract_all_primitives(jaxpr.jaxpr)

    def test_circuit_args(self):
        """Test that a while loop with arguments is correctly captured into a jaxpr."""

        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(arg):

            qp.Hadamard(wires=0)
            arg1, arg2 = arg + 0.1, arg + 0.2

            @qp.while_loop(lambda x: x < 2.0)
            def loop_body(x):
                qp.RZ(arg1, wires=0)
                qp.RZ(arg2, wires=0)
                qp.RX(x, wires=0)
                qp.RY(jax.numpy.sin(x), wires=0)
                return x**2

            loop_body(arg)

            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(circuit)(1.2)
        assert while_loop_prim in extract_all_primitives(jaxpr.jaxpr)

    @pytest.mark.parametrize("arg, expected", [(3, 5), (11, 21)])
    def test_circuit_closure_vars(self, arg, expected):
        """Test that closure variables within a while loop are correctly captured via jaxpr."""

        def circuit(x):
            y = x + 1

            def while_f(i):
                return i < y

            @qp.while_loop(while_f)
            def f(i):
                return 4 * i + 1

            return f(0)

        result = circuit(arg)
        assert qp.math.allclose(result, expected), f"Expected {expected}, but got {result}"

        jaxpr = jax.make_jaxpr(circuit)(arg)
        res_ev_jxpr = jax.core.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, arg)
        assert np.allclose(res_ev_jxpr, expected), f"Expected {expected}, but got {res_ev_jxpr}"

    def test_while_loop_nested(self):
        """Test that a nested while loop is correctly captured into a jaxpr."""

        dev = qp.device("default.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(upper_bound, arg):

            # while loop with dynamic bounds
            @qp.while_loop(lambda i: i < upper_bound)
            def loop_fn(i):
                qp.Hadamard(wires=i)
                return i + 1

            # nested while loops.
            # outer while loop updates x
            @qp.while_loop(lambda _, i: i < upper_bound)
            def loop_fn_returns(x, i):
                qp.RX(x, wires=i)

                # inner while loop
                @qp.while_loop(lambda j: j < upper_bound)
                def inner(j):
                    qp.RZ(j, wires=0)
                    qp.RY(x**2, wires=0)
                    return j + 1

                inner(i + 1)

                return x + 0.1, i + 1

            loop_fn(0)
            loop_fn_returns(arg, 0)

            return qp.expval(qp.Z(0))

        args = [3, 0.5]
        jaxpr = jax.make_jaxpr(circuit)(*args)
        assert while_loop_prim in extract_all_primitives(jaxpr.jaxpr)

    @pytest.mark.xfail(strict=False)  # mcms only sometimes give the right answer
    @pytest.mark.parametrize("upper_bound, arg", [(3, 0.5), (2, 12)])
    def test_while_and_for_loop_nested(self, upper_bound, arg):
        """Test that a nested while and for loop is correctly captured into a jaxpr."""

        dev = qp.device("default.qubit", wires=3)

        def ry_fn(arg):
            qp.RY(arg, wires=1)

        @qp.qnode(dev)
        def circuit(upper_bound, arg):

            # while loop with dynamic bounds
            @qp.while_loop(lambda i: i < upper_bound)
            def loop_fn(i):
                qp.Hadamard(wires=i)

                @qp.for_loop(0, i, 1)
                def loop_fn_returns(i, x):
                    qp.RX(x, wires=i)
                    m_0 = qp.measure(0)
                    qp.cond(m_0, ry_fn)(x)
                    return i + 1

                loop_fn_returns(arg)
                return i + 1

            loop_fn(0)

            return qp.expval(qp.Z(0))

        args = [upper_bound, arg]
        result = circuit(*args)
        jaxpr = jax.make_jaxpr(circuit)(*args)
        res_ev_jxpr = jax.core.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, *args)
        assert np.allclose(result, res_ev_jxpr), f"Expected {result}, but got {res_ev_jxpr}"

    def test_while_loop_grad(self):
        """Test simple while-loop primitive with gradient."""
        from pennylane2.capture.primitives import jacobian_prim

        @qp.qnode(qp.device("default.qubit", wires=2))
        def inner_func(x):

            @qp.while_loop(lambda i: i < 3)
            def loop_fn(i):
                qp.RX(i * x, wires=0)
                return i + 1

            _ = loop_fn(0)

            return qp.expval(qp.Z(0))

        def func_qp(x):
            return qp.grad(inner_func)(x)

        x = 0.7

        # Check overall jaxpr properties
        jaxpr = jax.make_jaxpr(func_qp)(x)
        assert len(jaxpr.eqns) == 1  # a single grad equation

        grad_eqn = jaxpr.eqns[0]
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
        assert [var.aval for var in grad_eqn.outvars] == jaxpr.out_avals
        assert len(grad_eqn.params["jaxpr"].eqns) == 1  # a single QNode equation


def test_pytree_input_output():
    """Test that the while loop supports pytree input and output."""

    @qp.while_loop(lambda x: x["x"] < 10)
    def f(x):
        return {"x": x["x"] + 1}

    x0 = {"x": 0}
    out = f(x0)
    assert list(out.keys()) == ["x"]
    assert qp.math.allclose(out["x"], 10)


@pytest.mark.usefixtures("enable_disable_dynamic_shapes")
class TestCaptureWhileLoopDynamicShapes:

    def test_while_loop_dynamic_shape_array(self):
        """Test while loop can accept arrays with dynamic shapes."""

        def f(x):
            @qp.while_loop(lambda res: jnp.sum(res) < 10)
            def g(res):
                return res + res

            return g(x)

        jaxpr = jax.make_jaxpr(f, abstracted_axes=("a",))(jnp.arange(2))

        [output] = jax.core.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, 3, jnp.arange(3))
        expected = jnp.array([0, 4, 8])
        assert jnp.allclose(output, expected)

    def test_while_loop_dynamic_array_creation(self):
        """Test that while loop can handle creating dynamic arrays."""

        @qp.while_loop(lambda s: s < 9)
        def f(s):
            a = jnp.ones(s + 1, dtype=int)
            return jnp.sum(a)

        def w():
            return f(3)

        jaxpr = jax.make_jaxpr(w)()
        [r] = qp.capture.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts)
        assert qp.math.allclose(r, 9)  # value that stops iteration

    def test_error_if_resizing_when_forbidden(self):
        """Test that a useful error is raised if the shape pattern changes with
        allow_array_resizing=False"""

        @qp.while_loop(lambda a, b: jnp.sum(a) < 10, allow_array_resizing=False)
        def f(a, b):
            return jnp.ones(a.shape[0] + b.shape[0]), 2 * b

        def w(i0):
            a0, b0 = jnp.ones(i0), jnp.ones(i0)
            return f(a0, b0)

        with pytest.raises(ValueError, match="Detected dynamically shaped arrays being resized"):
            jax.make_jaxpr(w)(1)

    def test_error_if_combining_independent_shapes(self):
        """Test that a useful error is raised if two arrays with dynamic shapes are combined."""

        @qp.while_loop(lambda a, b: jnp.sum(a) < 10, allow_array_resizing=True)
        def f(a, b):
            return a * b, 2 * b

        def w(i0):
            a0, b0 = jnp.ones(i0), jnp.ones(i0)
            return f(a0, b0)

        with pytest.raises(
            ValueError, match="attempt to combine arrays with two different dynamic shapes."
        ):
            jax.make_jaxpr(w)(2)

    def test_array_initialized_with_size_of_other_arg(self):
        """Test that one argument can have a shape that matches another argument, but
        can be resized independently of that arg."""

        @qp.while_loop(lambda i, a: i < 5)
        def f(i, a):
            return i + 1, 2 * a

        def w(i0):
            return f(i0, jnp.ones(i0))

        jaxpr = jax.make_jaxpr(w)(2)
        [final_i, final_a] = qp.capture.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, 2)
        assert qp.math.allclose(final_i, 5)  # loop condition
        assert qp.math.allclose(final_a, jnp.ones(2) * 2**3)  # 2**(5-2)

    @pytest.mark.parametrize("allow_array_resizing", (False, "auto"))
    def test_combine_with_dynamic_closure_var(self, allow_array_resizing):
        """Test that if the closure variable has a dynamic shape that matches an input dynamic shape, they
        can be combined."""

        def w(i0):
            c = jnp.arange(i0)

            @qp.while_loop(lambda a: jnp.sum(a) < 10, allow_array_resizing=allow_array_resizing)
            def f(a):
                return c * a

            return f(jnp.arange(i0))

        jaxpr = jax.make_jaxpr(w)(3)

        _, return_val, c = jaxpr.eqns[-1].outvars
        assert return_val.aval.shape[0] == jaxpr.jaxpr.invars[0]
        assert c.aval.shape[0] == jaxpr.jaxpr.invars[0]
        assert isinstance(c, jax.core.DropVar)

        assert return_val == jaxpr.jaxpr.outvars[0]
        assert len(jaxpr.jaxpr.outvars) == 1

    @pytest.mark.parametrize("allow_array_resizing", ("auto", False))
    def test_loop_with_argument_combining(self, allow_array_resizing):
        """Test that arguments with dynamic shapes can be combined if allow_array_resizing=auto or False."""

        @qp.while_loop(lambda a, b: jnp.sum(a) < 20, allow_array_resizing=allow_array_resizing)
        def f(a, b):
            return a + b, b + 1

        def w(i0):
            a0, b0 = jnp.ones(i0), jnp.ones(i0)
            return f(a0, b0)

        jaxpr = jax.make_jaxpr(w)(2)
        [a, b] = qp.capture.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, 2)
        assert qp.math.allclose(a, jnp.array([11, 11]))  # 11 + 11 > 20 , 11 = 1 + 1+ 2 + 3+ 4
        assert qp.math.allclose(b, jnp.array([5, 5]))

    @pytest.mark.parametrize("allow_array_resizing", ("auto", False))
    def test_loop_args_resized_together(self, allow_array_resizing):
        """Test that arrays can be resized as long as they are resized together."""

        @qp.while_loop(lambda a, b: jnp.sum(a) < 10, allow_array_resizing=allow_array_resizing)
        def f(x, y):
            x = jnp.ones(x.shape[0] + y.shape[0])
            return x, 2 * x

        def workflow(i0):
            x0 = jnp.ones(i0)
            y0 = jnp.ones(i0)
            return f(x0, y0)

        jaxpr = jax.make_jaxpr(workflow)(2)
        [dynamic_shape, x, y] = qp.capture.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, 1)
        assert qp.math.allclose(dynamic_shape, 16)
        x_expected = jnp.ones(16)
        assert qp.math.allclose(x, x_expected)
        assert qp.math.allclose(y, 2 * x_expected)

    @pytest.mark.parametrize("allow_array_resizing", ("auto", True))
    def test_independent_resizing(self, allow_array_resizing):
        """Test that two arrays can be resized independently of each other."""

        @qp.while_loop(
            lambda a, b: jax.numpy.sum(a) < 10, allow_array_resizing=allow_array_resizing
        )
        def f(a, b):
            return jnp.ones(a.shape[0] + b.shape[0]), b + 1

        def w(i0):
            return f(jnp.zeros(i0), jnp.zeros(i0))

        jaxpr = jax.make_jaxpr(w)(2)
        # shape of b was present as input, no need to return
        [shape1, a, b] = qp.capture.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, 3)
        assert jnp.allclose(shape1, 12)
        expected = jnp.ones(12)
        assert jnp.allclose(a, expected)
        assert jnp.allclose(b, jnp.array([3, 3, 3]))

    def test_recombine_after_loop(self):
        """Test that arrays with the same dynamic shape can be recombined after a loop."""

        @qp.while_loop(lambda i, a, b: i < 3)
        def f(i, a, b):
            return i + 1, 2 * a, b

        def w(i0):
            a = jnp.ones(i0)
            _, a_new, b_new = f(0, a, jnp.ones(i0))

            assert a_new.shape[0] is i0
            assert b_new.shape[0] is i0
            c = a_new + b_new
            d = a_new + a
            return c, d

        jaxpr = jax.make_jaxpr(w)(2)
        [c, d] = qp.capture.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, 3)
        assert jnp.allclose(c, jnp.array([9, 9, 9]))  # 2*2*2 + 1
        assert jnp.allclose(d, jnp.array([9, 9, 9]))

    def test_dynamic_size_closure_var(self):
        """Test that a dynamic size can be created from a closure variable."""

        def f(sz):

            @qp.while_loop(lambda i, a: i < 5)
            def loop(i, a):  # pylint: disable=unused-argument
                return i + 1, jnp.ones([sz])

            _, a2 = loop(0, jnp.ones([sz]))
            return a2

        jaxpr = jax.make_jaxpr(f)(3)
        _, _, a = jaxpr.eqns[-1].outvars
        assert a.aval.shape[0] is jaxpr.jaxpr.invars[0]  # sz

    def test_same_closure_variable_multiple_loops(self):
        """Test that if the same variable is used as a closure var multiple times, we don't get leaked tracers.
        When _loop_abstract_axes.promote_consts_to_inputs copied the function, it made it so that we ended
        up with consts with tracer values, leading to leaked tracers when integrated with catalyst.
        This just tests that doesn't happen again.
        """

        def w(x):
            @qp.while_loop(lambda i: i < 3)
            def f(i):
                _ = 2 * x
                return i + 1

            f(0)

            @qp.while_loop(lambda i: i < 3)
            def g(i):
                _ = 3 * x
                return i + 1

            g(0)

        jaxpr = jax.make_jaxpr(w, abstracted_axes={0: "a"})(jnp.array([0, 1, 2]))
        assert len(jaxpr.consts) == 0

    def test_closure_var_has_shape_property_that_isnt_a_shape(self):
        """Test an edge case that a closure variable can have an attribute shape that isn't a tuple of ints.

        Encountered in benchmarking suite.
        """

        class ThingWithShape:  # pylint: disable=too-few-public-methods

            def __init__(self):
                pass

            def shape(self):  # method not property
                return 2

        def w():
            thing = ThingWithShape()

            @qp.while_loop(lambda i: jnp.sum(i) < 3)
            def f(i):
                return i + thing.shape()

            return f(0)

        jaxpr = jax.make_jaxpr(w)()
        assert jaxpr.eqns[0].primitive == while_loop_prim
        assert jaxpr.eqns[0].params["jaxpr_body_fn"].eqns[0].primitive.name == "add"


class TestWhileLoopHintsCapture:
    """Tests that ``num-iters`` reaches the while-loop capture primitive."""

    @pytest.mark.parametrize("inner_key", ["num-iters", "num_iters"])
    @pytest.mark.parametrize("outer_key", ["num-iters", "num_iters"])
    @pytest.mark.parametrize("hint_on_body", [False, True])
    def test_stacked_hint_spellings(self, inner_key, outer_key, hint_on_body):
        """Stacked body hints have the same outer-wins precedence as loop hints."""

        def body(value):
            return value + 1

        if hint_on_body:
            body = qp.hint(qp.hint(body, {inner_key: 7}), {outer_key: 10})
            loop = qp.while_loop(lambda value: value < 3)(body)
        else:
            loop = qp.while_loop(lambda value: value < 3)(body)
            loop = qp.hint(qp.hint(loop, {inner_key: 7}), {outer_key: 10})

        jaxpr = jax.make_jaxpr(loop)(0)
        assert jaxpr.eqns[0].params["estimated_iterations"] == 10

    def test_estimated_iterations_in_jaxpr(self):
        """``num-iters`` should become ``estimated_iterations`` on ``while_loop``."""

        @qp.hint({"num-iters": 7})
        @qp.while_loop(lambda i: i < 3)
        def loop(i):
            return i + 1

        jaxpr = jax.make_jaxpr(loop)(0)
        assert jaxpr.eqns[0].primitive == while_loop_prim
        assert jaxpr.eqns[0].params["estimated_iterations"] == 7

    def test_without_hint_has_none_estimated_iterations(self):
        """Unhinted while loops should bind ``estimated_iterations=None``."""

        @qp.while_loop(lambda i: i < 3)
        def loop(i):
            return i + 1

        jaxpr = jax.make_jaxpr(loop)(0)
        assert jaxpr.eqns[0].params["estimated_iterations"] is None

    def test_apply_hint_form_sets_estimated_iterations(self):
        """``qp.hint(...)(loop)`` should also populate ``estimated_iterations``."""

        @qp.while_loop(lambda i: i < 3)
        def loop(i):
            return i + 1

        hinted = qp.hint({"num-iters": 4})(loop)
        jaxpr = jax.make_jaxpr(hinted)(0)
        assert jaxpr.eqns[0].params["estimated_iterations"] == 4

    def test_hint_under_partial(self):
        """``num-iters`` should be found when the hinted body is wrapped in a partial."""

        def body(i, step):
            return i + step

        loop = qp.while_loop(lambda i: i < 3)(partial(qp.hint(body, {"num-iters": 7}), step=1))
        jaxpr = jax.make_jaxpr(loop)(0)
        assert jaxpr.eqns[0].params["estimated_iterations"] == 7
