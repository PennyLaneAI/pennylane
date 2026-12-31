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
"""Tests for capturing ``Operator2`` instances into plxpr."""

# pylint: disable=too-few-public-methods,protected-access,wrong-import-position


from copy import copy, deepcopy

import numpy as np
import pytest
from operator2_utils import (
    CompilableOp,
    DynOp,
    FullOp,
    HybridOp,
    MixedHybridOp,
    MultiWireOp,
    NonParametricOp,
    OpBuildsNestedOp,
    StaticOp,
    TwoDynOp,
)

jax = pytest.importorskip("jax")
from jax.core import ShapedArray

import pennylane2 as qp
from pennylane2 import apply
from pennylane2.capture import PlxprInterpreter
from pennylane2.capture.primitives import AbstractOperator, operator_p, symbolic_array_prim
from pennylane2.pytrees import unflatten
from pennylane2.testing import find_eqns
from pennylane2.typing import Float, Int, Wire
from pennylane2.wires import AbstractQubit

pytestmark = [pytest.mark.jax, pytest.mark.capture]

# ---------------------- Helpers ----------------------


def _eval(jaxpr, *args):
    """Evaluate a captured jaxpr and return the results.

    Capture is disabled afterwards so that any ``expected`` operators built for
    comparison are constructed normally rather than re-entering the capture
    machinery (operator reconstruction internally re-enables capture).
    """
    return qp.capture.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, *args)


# ---------------------- Tests ----------------------


class TestCaptureBasics:
    """Tests for capturing operators into a single primitive equation."""

    @pytest.mark.parametrize("op", (NonParametricOp([0, 1]), OpBuildsNestedOp([0, 1])))
    def test_operator_as_traced_argument(self, op):
        """Test that operators can be used as traced arguments"""

        def fn(op_):
            qp.apply(op_)

        cjaxpr = jax.make_jaxpr(fn)(op)
        assert len(cjaxpr.eqns) == 1
        assert cjaxpr.eqns[0].params["op_cls"] is type(op)

    def test_tracer_none_without_capture(self):
        """Test that the tracer attribute is ``None`` when capture is disabled."""
        with qp.capture.pause():
            op = DynOp(0.5, wires=0)
            assert op.tracer is None

    def test_no_bind_without_capture(self):
        """Test that the operator primitive is not bound when program capture is disabled."""

        def fn(x):
            with qp.capture.pause():
                DynOp(x, wires=0)
                DynOp(x, wires=0)._bind_primitive()

        jaxpr = jax.make_jaxpr(fn)(1.5)
        assert len(jaxpr.eqns) == 0

    def test_has_tracer_tracks_validity(self):
        """Test that an invalidated trace is unavailable even when its tracer remains attached."""
        op = DynOp(0.5, wires=0)
        assert not op.has_tracer

        jax.make_jaxpr(op._bind_primitive)()
        assert op.has_tracer

        jax.core.Trace.invalidate(op.tracer._trace)
        assert op.tracer is not None
        assert not op.has_tracer

    @pytest.mark.parametrize("copy_op", [copy, deepcopy])
    def test_copy_discards_tracer(self, copy_op):
        """Taking the adjoint of a copy preserves the original gate in the circuit."""

        def circuit():
            original = DynOp(0.5, wires=0)
            copied = copy_op(original)
            assert copied.tracer is None
            qp.adjoint(copied)
            assert original.has_tracer

        original_eqn, adjoint_eqn = jax.make_jaxpr(circuit)().eqns
        assert original_eqn.params["op_cls"] is adjoint_eqn.params["op_cls"] is DynOp
        assert not original_eqn.params["adjoint"]
        assert adjoint_eqn.params["adjoint"]

    def test_queued_during_capture(self):
        """Test that constructing an operator during capture still queues it."""
        with qp.queuing.AnnotatedQueue() as q:
            jax.make_jaxpr(lambda x: DynOp(x, wires=0))(0.5)

        assert len(q) == 1
        assert isinstance(list(q.keys())[0].obj, DynOp)

    def test_unflatten_does_not_bind(self):
        """Test that reconstructing an operator via ``_unflatten`` while capture is
        enabled does not bind the operator primitive."""
        data, metadata = DynOp(0.5, wires=0)._flatten()

        def fn():
            _ = DynOp._unflatten(data, metadata)

        jaxpr = jax.make_jaxpr(fn)()
        assert len(jaxpr.eqns) == 0

    def test_simple_op_eqn(self):
        """Test that capturing an operator produces a single operator equation."""

        jaxpr = jax.make_jaxpr(lambda x: DynOp(x, wires=0))(0.5)
        assert len(jaxpr.eqns) == 1
        eqn = jaxpr.eqns[0]
        assert eqn.primitive is operator_p
        assert eqn.params["op_cls"] is DynOp
        assert eqn.params["wire_lens"] == (1,)
        assert isinstance(eqn.outvars[0].aval, AbstractOperator)

    def test_construction_returns_concrete_instance(self):
        """Test that constructing an operator during capture returns a concrete
        ``Operator2`` instance with a tracer attached (rather than the tracer itself)."""

        def f(x):
            op = DynOp(x, wires=0)
            assert isinstance(op, DynOp)
            assert op.has_tracer
            assert isinstance(op.tracer.aval, AbstractOperator)

        _ = jax.make_jaxpr(f)(0.5)

    def test_dynamic_args_are_inputs(self):
        """Test that dynamic arguments are passed as equation inputs."""
        jaxpr = jax.make_jaxpr(lambda a, b: TwoDynOp(a, b, wires=0))(0.5, 0.6)
        [eqn] = find_eqns(jaxpr, operator_p)
        for invar in jaxpr.jaxpr.invars:
            assert invar in eqn.invars

    def test_wires_passed_as_inputs(self):
        """Test that wires are passed as equation inputs."""
        jaxpr = jax.make_jaxpr(lambda w: DynOp(0.5, wires=w))(0)
        [eqn] = find_eqns(jaxpr, operator_p)
        assert eqn.params["wire_lens"] == (1,)
        assert jaxpr.jaxpr.invars[0] in eqn.invars

    def test_multiple_wire_arguments(self):
        """Test that operators with multiple wire arguments record each length."""
        jaxpr = jax.make_jaxpr(lambda: MultiWireOp(wires=[0, 1], ctrl_wires=2))()
        [eqn] = find_eqns(jaxpr, operator_p)
        assert eqn.params["wire_lens"] == (2, 1)

    def test_static_arg_in_params(self):
        """Test that static arguments are stored as equation parameters."""
        jaxpr = jax.make_jaxpr(lambda: StaticOp("a", wires=0))()
        [eqn] = find_eqns(jaxpr, operator_p)
        assert unflatten(*eqn.params["label"]) == "a"

    def test_compilable_arg_in_params(self):
        """Test that compilable arguments are stored as equation parameters."""
        jaxpr = jax.make_jaxpr(lambda: CompilableOp(5, wires=0))()
        [eqn] = find_eqns(jaxpr, operator_p)
        assert unflatten(*eqn.params["n"]) == 5


class TestCaptureAbstractInputs:
    def test_empty_abstract_parameter(self):
        """Capture an empty parameter with its original shape and dtype."""

        def f():
            DynOp(Int[0, 2], 0)

        jaxpr = jax.make_jaxpr(f)()
        (eqn,) = jaxpr.eqns
        assert eqn.primitive == operator_p
        assert eqn.invars[0].aval.shape == (0, 2)
        assert eqn.invars[0].aval.dtype == Int.dtype

    def test_abstract_single_wire(self):
        """Test that abstract wires are promoted to integers."""

        def f():
            DynOp(0.5, Wire[1])

        jaxpr = jax.make_jaxpr(f)()
        assert jaxpr.eqns[0].primitive == symbolic_array_prim
        assert len(jaxpr.eqns[0].invars) == 0
        assert jaxpr.eqns[0].params == {"shape": (), "dtype": np.int64}
        assert len(jaxpr.eqns[0].outvars) == 1
        assert jaxpr.eqns[0].outvars[0].aval.shape == ()
        assert jaxpr.eqns[0].outvars[0].aval.dtype == jax.numpy.int64
        assert jaxpr.eqns[1].invars[1] == jaxpr.eqns[0].outvars[0]

    def test_abstract_multi_wire(self):
        """Test that multiple abstract wires are promoted to integers."""

        def f():
            DynOp(0.5, qp.typing.Wire[3])

        jaxpr = jax.make_jaxpr(f)()
        assert jaxpr.eqns[-1].invars[0].val == 0.5
        for i in [0, 1, 2]:
            assert jaxpr.eqns[i].primitive == symbolic_array_prim
            assert len(jaxpr.eqns[i].invars) == 0
            assert jaxpr.eqns[i].params == {"shape": (), "dtype": np.int64}
            assert len(jaxpr.eqns[i].outvars) == 1
            assert jaxpr.eqns[i].outvars[0].aval.shape == ()
            assert jaxpr.eqns[i].outvars[0].aval.dtype == jax.numpy.int64
            assert jaxpr.eqns[-1].invars[1 + i] == jaxpr.eqns[i].outvars[0]

    @pytest.mark.parametrize(
        "abstract_type", (qp.typing.Float, qp.typing.Int[3, 4, 5], qp.typing.Bool[4])
    )
    def test_abstract_float_parameter(self, abstract_type):
        """Test that an operator can accept a single abstract float."""

        def f():
            DynOp(abstract_type, 0)

        jaxpr = jax.make_jaxpr(f)()
        assert jaxpr.eqns[1].invars[1].val == 0

        assert jaxpr.eqns[0].primitive == symbolic_array_prim
        assert len(jaxpr.eqns[0].invars) == 0
        assert jaxpr.eqns[0].params == {"shape": abstract_type.shape, "dtype": abstract_type.dtype}
        assert len(jaxpr.eqns[0].outvars) == 1
        assert jaxpr.eqns[0].outvars[0].aval.shape == abstract_type.shape
        assert jaxpr.eqns[0].outvars[0].aval.dtype == abstract_type.dtype
        assert jaxpr.eqns[1].invars[0] == jaxpr.eqns[0].outvars[0]

    def test_hybrid_op(self):
        """Test that we can capture a hybrid op where the inner op has an abstract input."""

        def f():
            HybridOp(DynOp(Float, 0), 0)

        jaxpr = jax.make_jaxpr(f)()
        assert len(jaxpr.eqns) == 3  # one dead symbolic array, one symbolic_array, one hybrid op
        assert jaxpr.eqns[1].primitive == symbolic_array_prim
        assert jaxpr.eqns[2].params["op_cls"] == HybridOp

    def test_hybrid_op_inner_op_defined_outside(self):
        """Test that we can capture a hybrid op where the inner op has an abstract input."""

        op = DynOp(qp.typing.Float, 0)

        def f():
            HybridOp(op, 3)

        jaxpr = jax.make_jaxpr(f)()
        assert len(jaxpr.eqns) == 2  # one symbolic_array, one hybrid op
        assert jaxpr.eqns[0].primitive == symbolic_array_prim
        assert jaxpr.eqns[1].params["op_cls"] == HybridOp

        assert jaxpr.eqns[1].invars[0].val == 3
        assert jaxpr.eqns[1].invars[1] == jaxpr.eqns[0].outvars[0]
        assert jaxpr.eqns[1].invars[2].val == 0


class TestHybridCapture:
    """Tests for capturing hybrid arguments."""

    def test_numeric_hybrid_leaves_are_inputs(self):
        """Test that numeric leaves of a hybrid argument are passed as inputs."""
        jaxpr = jax.make_jaxpr(lambda x: HybridOp([x, 1.0], wires=0))(0.5)
        [eqn] = find_eqns(jaxpr, operator_p)
        assert eqn.params["hybrid_lens"] == (2,)
        assert jaxpr.jaxpr.invars[0] in eqn.invars

    def test_nested_operator_single_equation(self):
        """Test that a nested operator used as data does not leave a dead equation."""

        def f(x):
            inner = DynOp(x, wires=0)
            HybridOp([inner], wires=0)

        jaxpr = jax.make_jaxpr(f)(0.5)
        assert len(jaxpr.eqns) == 1
        assert jaxpr.eqns[0].params["op_cls"] is HybridOp

    def test_nested_operator_in_different_scope(self):
        """Test that operators of operators are captured correctly when the inner operator
        is initialized in a higher scope."""

        @qp.capture.run_autograph
        def f(pred):
            op = DynOp(0.5, 0)

            if pred:
                HybridOp([op], 2)

        jaxpr = jax.make_jaxpr(f)(True)
        assert len(jaxpr.eqns) == 1
        assert jaxpr.eqns[0].primitive.name == "cond"
        inner_jaxpr = jaxpr.eqns[0].params["jaxpr_branches"][0]
        assert len(inner_jaxpr.eqns) == 1

        op_eqn = inner_jaxpr.eqns[0]
        assert op_eqn.primitive is operator_p
        assert op_eqn.params["op_cls"] is HybridOp

    def test_two_level_nested_single_equation(self):
        """Test that two levels of nested operators collapse to a single equation."""

        def f(x):
            inner = DynOp(x, wires=0)
            mid = HybridOp([inner], wires=0)
            HybridOp([mid], wires=0)

        jaxpr = jax.make_jaxpr(f)(0.5)
        assert len(jaxpr.eqns) == 1

    def test_nested_operator_data_flows(self):
        """Test that the dynamic data of a nested operator flows into the equation."""

        def f(x):
            inner = DynOp(x, wires=0)
            HybridOp([inner], wires=0)

        jaxpr = jax.make_jaxpr(f)(0.5)
        [eqn] = find_eqns(jaxpr, operator_p)
        assert jaxpr.jaxpr.invars[0] in eqn.invars

    def test_hybrid_wire_arg_with_other_hybrid(self):
        """Test that hybrid wire arguments mixed with other hybrid arguments are handled correctly."""
        jaxpr = jax.make_jaxpr(lambda x: MixedHybridOp(x, [x, 1.5], [[0], [1, 2]], wires=3))(0.5)
        [eqn] = find_eqns(jaxpr, operator_p)

        assert eqn.params["wire_lens"] == (1,)
        assert eqn.params["hybrid_lens"] == (2, 3)
        assert eqn.invars[0] == jaxpr.jaxpr.invars[0]
        assert eqn.invars[1].val == 3
        assert eqn.invars[2] == jaxpr.jaxpr.invars[0]
        assert eqn.invars[3].val == 1.5
        assert eqn.invars[4].val == 0
        assert eqn.invars[5].val == 1
        assert eqn.invars[6].val == 2

        ops_tree, wires_tree = eqn.params["hybrid_trees"]
        assert "list" in repr(ops_tree)
        assert "Wires" in repr(wires_tree)

    def test_mixed_hybrid_wire_roundtrip(self):
        """Test round-trip when there are both wire and non-wire hybrid arguments."""
        jaxpr = jax.make_jaxpr(lambda x: MixedHybridOp(x, [x, 1.0], [[0], [1, 2]], wires=3).tracer)(
            0.5
        )
        [op] = _eval(jaxpr, 0.7)
        qp.assert_equal(op, MixedHybridOp(0.7, [0.7, 1.0], [[0], [1, 2]], wires=3))

    def test_no_hybrid_forward_mask(self):
        """Operators without hybrid arguments should have an empty forward mask."""
        jaxpr = jax.make_jaxpr(lambda x: DynOp(x, wires=0))(0.5)
        [eqn] = find_eqns(jaxpr, operator_p)
        assert eqn.params["forward_mask"] == ()

    def test_numeric_hybrid_forward_mask(self):
        """Numeric hybrid leaves should not be marked as forward arguments."""
        jaxpr = jax.make_jaxpr(lambda x: HybridOp([x, 1.0], wires=0))(0.5)
        [eqn] = find_eqns(jaxpr, operator_p)
        assert eqn.params["forward_mask"] == (False, False)
        assert len(eqn.params["forward_mask"]) == sum(eqn.params["hybrid_lens"])

    def test_nested_operator_forward_mask(self):
        """Nested operator leaves should be marked as forward arguments."""

        def f(x):
            inner = DynOp(x, wires=0)
            HybridOp([inner], wires=0)

        jaxpr = jax.make_jaxpr(f)(0.5)
        [eqn] = find_eqns(jaxpr, operator_p)
        assert eqn.params["forward_mask"] == (True, False)
        assert len(eqn.params["forward_mask"]) == sum(eqn.params["hybrid_lens"])

    def test_scalar_and_operator_tuple_forward_mask(self):
        """Hybrid tuples with scalar and operator leaves should partition the mask."""

        class TupleHybridOp(qp.core.Operator2):
            hybrid_argnames = ("data",)

            def __init__(self, data, wires):
                super().__init__(data, wires=wires)

        def f(x):
            TupleHybridOp((x, DynOp(x, wires=0)), wires=0)

        jaxpr = jax.make_jaxpr(f)(0.5)
        [eqn] = find_eqns(jaxpr, operator_p)
        assert eqn.params["forward_mask"] == (False, True, False)
        assert len(eqn.params["forward_mask"]) == sum(eqn.params["hybrid_lens"])

    def test_multi_wire_operator_forward_mask(self):
        """Nested operators with multi-wire arguments should mark each wire leaf."""

        class MultiWireDyn(qp.core.Operator2):
            dynamic_argnames = ("phi",)

            def __init__(self, phi, wires):
                super().__init__(phi, wires=wires)

        def f(x):
            HybridOp([MultiWireDyn(x, wires=[0, 1, 2])], wires=0)

        jaxpr = jax.make_jaxpr(f)(0.5)
        [eqn] = find_eqns(jaxpr, operator_p)
        assert eqn.params["forward_mask"] == (True, False, False, False)
        assert len(eqn.params["forward_mask"]) == sum(eqn.params["hybrid_lens"])

    def test_mixed_hybrid_forward_mask(self):
        """Forward masks should only mark non-wire hybrid leaves."""
        jaxpr = jax.make_jaxpr(lambda x: MixedHybridOp(x, [x, 1.5], [[0], [1, 2]], wires=3))(0.5)
        [eqn] = find_eqns(jaxpr, operator_p)
        assert eqn.params["forward_mask"] == (False, False, False, False, False)
        assert len(eqn.params["forward_mask"]) == sum(eqn.params["hybrid_lens"])


class TestReconstruction:
    """Tests that evaluating a captured jaxpr reconstructs the operator."""

    def test_interpreter_rebinds_with_traced_wires(self):
        """Test that interpreting an Operator2 equation rebinds its primitive."""
        captured = jax.make_jaxpr(lambda wire: DynOp(0.5, wires=wire).tracer)(0)

        def interpret(wire):
            [op] = PlxprInterpreter().eval(captured.jaxpr, captured.consts, wire)
            return op

        interpreted = jax.make_jaxpr(interpret)(0)

        assert len(interpreted.eqns) == 1
        assert interpreted.eqns[0].primitive is operator_p
        assert interpreted.eqns[0].params["op_cls"] is DynOp

    def test_simple_roundtrip(self):
        """Test that a simple operator round-trips through capture and evaluation."""
        jaxpr = jax.make_jaxpr(lambda x: DynOp(x, wires=0).tracer)(0.5)
        [op] = _eval(jaxpr, 0.7)
        qp.assert_equal(op, DynOp(0.7, wires=0))

        [aop] = _eval(jaxpr, qp.typing.Float)
        qp.assert_equal(aop, DynOp(Float, wires=0))

    def test_dynamic_args_roundtrip(self):
        """Test that an operator with multiple dynamic args round-trips."""
        jaxpr = jax.make_jaxpr(lambda a, b: TwoDynOp(a, b, wires=0).tracer)(0.5, 0.6)
        [op] = _eval(jaxpr, 0.1, 0.2)
        qp.assert_equal(op, TwoDynOp(0.1, 0.2, wires=0))

    def test_static_roundtrip(self):
        """Test that a static argument round-trips through capture and evaluation."""
        jaxpr = jax.make_jaxpr(lambda x: StaticOp("a", wires=x).tracer)(0)
        [op] = _eval(jaxpr, 1)
        qp.assert_equal(op, StaticOp("a", wires=1))

        [aop] = _eval(jaxpr, qp.wires.AbstractQubit())
        # abstractqubit just promoted back to AbstractWire
        qp.assert_equal(aop, StaticOp("a", qp.typing.Wire[1]))

    def test_compilable_roundtrip(self):
        """Test that a compilable argument round-trips through capture and evaluation."""
        jaxpr = jax.make_jaxpr(lambda x: CompilableOp(5, wires=x).tracer)(0)
        [op] = _eval(jaxpr, 1)
        qp.assert_equal(op, CompilableOp(5, wires=1))

    def test_multiwire_roundtrip(self):
        """Test that an operator with multiple wire arguments round-trips."""
        jaxpr = jax.make_jaxpr(lambda: MultiWireOp(wires=[0, 1], ctrl_wires=2).tracer)()
        [op] = _eval(jaxpr)
        qp.assert_equal(op, MultiWireOp(wires=[0, 1], ctrl_wires=2))

    def test_numeric_hybrid_roundtrip(self):
        """Test that a hybrid argument with numeric leaves round-trips."""
        jaxpr = jax.make_jaxpr(lambda x: HybridOp([x, 2.0], wires=0).tracer)(0.5)
        [op] = _eval(jaxpr, 0.7)
        qp.assert_equal(op, HybridOp([0.7, 2.0], wires=0))

    def test_nested_operator_roundtrip(self):
        """Test that a nested operator round-trips through capture and evaluation."""

        def f(x):
            inner = DynOp(x, wires=0)
            return HybridOp([inner], wires=0).tracer

        jaxpr = jax.make_jaxpr(f)(0.5)
        [op] = _eval(jaxpr, 0.7)
        qp.assert_equal(op, HybridOp([DynOp(0.7, wires=0)], wires=0))

    def test_two_level_nested_roundtrip(self):
        """Test that two levels of nesting round-trip through capture and evaluation."""

        def f(x):
            inner = DynOp(x, wires=0)
            mid = HybridOp([inner], wires=0)
            return HybridOp([mid], wires=0).tracer

        jaxpr = jax.make_jaxpr(f)(0.5)
        [op] = _eval(jaxpr, 0.9)
        expected = HybridOp([HybridOp([DynOp(0.9, wires=0)], wires=0)], wires=0)
        qp.assert_equal(op, expected)

    def test_full_operator_roundtrip(self):
        """Test that an operator using all argument groups round-trips."""
        jaxpr = jax.make_jaxpr(lambda x: FullOp(x, "lbl", [1.0, 2.0], wires=0).tracer)(0.5)
        [op] = _eval(jaxpr, 0.3)
        qp.assert_equal(op, FullOp(0.3, "lbl", [1.0, 2.0], wires=0))

    @pytest.mark.parametrize(
        "wires, expected_wires",
        (
            # single abstract wire
            ((AbstractQubit(),), Wire[1]),
            ((ShapedArray((), np.int64),), Wire[1]),
            ((Int,), Wire[1]),
            ((Wire[1],), Wire[1]),
            # multiple all-abstract wires collapse to AbstractWires
            ((AbstractQubit(), AbstractQubit()), Wire[2]),
            ((ShapedArray((), np.int64), ShapedArray((), np.int64)), Wire[2]),
            ((Int, Int), Wire[2]),
            ((Wire[1], Wire[1]), Wire[2]),
            ((AbstractQubit(), ShapedArray((), np.int64), Int), Wire[3]),
        ),
    )
    def test_abstract_wire_reconstruction(self, wires, expected_wires):
        """Test that ``operator_p`` reconstructs with abstract and mixed wire types."""
        concrete = tuple(range(len(wires)))
        jaxpr = jax.make_jaxpr(lambda *ws: DynOp(0.5, wires=ws).tracer)(*concrete)
        [op] = _eval(jaxpr, *wires)
        qp.assert_equal(op, DynOp(0.5, wires=expected_wires))

    @pytest.mark.parametrize("abstract_wire", (AbstractQubit(), ShapedArray((), int), Wire[1], Int))
    def test_error_if_both_abstract_and_concrete_wires(self, abstract_wire):
        """Test an error is raised if both a type of abstract wire and a type of concrete wire are
        provided."""

        jaxpr = jax.make_jaxpr(lambda *ws: DynOp(0.5, wires=ws).tracer)(0, 1)
        with pytest.raises(ValueError, match="combination of both concrete wires and "):
            _ = _eval(jaxpr, 0, abstract_wire)


class TestApply:
    @pytest.mark.parametrize("op2", [DynOp(1.0, wires=0), FullOp(0.3, "lbl", [1.0, 2.0], wires=0)])
    def test_apply_adds_eqn(self, op2):
        """Tests that when an Operator2 is applied, an equation is added for it."""

        def f():
            apply(op2)

        jaxpr = jax.make_jaxpr(f)()
        [eqn] = find_eqns(jaxpr, operator_p)
        assert eqn.params["op_cls"] == type(op2)

    def test_raises(self):
        """Tests that apply() raises outside of a tracing context."""

        with pytest.raises(RuntimeError, match="non-tracing context"):
            apply(DynOp(1.0, wires=0))


if __name__ == "__main__":
    pytest.main(["-x", __file__])
