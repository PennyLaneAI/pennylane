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

"""Unit tests for the DecompositionRule class."""

# pylint: disable=too-few-public-methods

import inspect
from textwrap import dedent

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.core.operator import Operator, Operator2, abstractify
from pennylane2.decomposition.decomposition_rule import (
    DecompCollection,
    DecompositionRule,
    WorkWireSpec,
    _fix_decomp,
    _get_registered_decomps,
    _list_decomps,
    _verify_is_abstract_and_fixed,
    register_condition,
    register_resources,
)
from pennylane2.decomposition.resources import Resources
from pennylane2.decomposition.utils import to_name
from pennylane2.decomposition_rules.op_math.adjoint2 import adjoint_cancel
from pennylane2.decomposition_rules.op_math.controlled2 import (
    controlled_to_unitary,
    many_zeroed_work_wires,
    single_work_wire,
)
from pennylane2.decomposition_rules.op_math.pow2 import (
    pow_flip_adjoint,
    pow_merge_powers,
    pow_repeat_base,
)
from pennylane2.ops.mid_measure import MidMeasure
from pennylane2.ops.op_math.adjoint2 import Adjoint2
from pennylane2.ops.op_math.change_op_basis2 import ChangeOpBasis2, _change_op_basis_abstract
from pennylane2.ops.op_math.controlled2 import ControlledOp2
from pennylane2.ops.op_math.prod2 import Prod2
from pennylane2.testing.decompositions import assert_valid_decomp_rule
from pennylane2.typing import Bool, Float, Int, Wire
from tests.core.operator.operator2_utils import (
    DynOp,
    DynOpWithMatrix,
    NonParametricOp,
    ParametrizedHybridOp,
)


class CustomOp(Operator):
    pass


@pytest.mark.unit
class TestDecompositionRule:  # pylint: disable=too-many-public-methods
    """Unit tests for DecompositionRule."""

    @pytest.mark.parametrize("name", [None, "custom_strategy"])
    def test_register_resources_optional_name(self, name):
        """Names can be supplied with resources or derived from the function."""

        @register_resources({qp.CNOT: 1}, name=name)
        def _rule(wires):
            qp.CNOT(wires=wires)

        assert _rule.name == ("rule" if name is None else name)
        assert _rule.compute_resources().gate_counts == {abstractify(qp.CNOT): 1}

    @pytest.mark.parametrize("name", ["", " ", "\t\n", 1, False, [], {}])
    def test_register_resources_rejects_invalid_names(self, name):
        """Invalid names fail clearly without modifying an existing rule."""

        def rule(wires):
            qp.CNOT(wires=wires)

        error = ValueError if isinstance(name, str) else TypeError
        message = "must not be blank" if isinstance(name, str) else "must be strings"
        with pytest.raises(error, match=message):
            register_resources(None, rule, name=name)

        named_rule = register_resources({qp.CNOT: 1}, rule, name="public")
        with pytest.raises(error, match=message):
            register_resources(None, named_rule, name=name)
        assert named_rule.name == "public"

    @pytest.mark.parametrize("condition_first", [False, True])
    def test_register_resources_name_preserves_metadata(self, condition_first):
        """Naming with resources preserves conditions and work wire metadata."""

        def rule(wires):
            qp.CNOT(wires=wires)

        conditioned = register_condition(lambda **_: True, rule) if condition_first else rule
        registered = register_resources(
            {qp.CNOT: 1}, conditioned, name="to_cnot", work_wires={"zeroed": 1}, exact=False
        )
        if not condition_first:
            assert register_condition(lambda **_: True, registered) is registered

        assert registered.name == "to_cnot"
        assert registered.compute_resources().gate_counts == {abstractify(qp.CNOT): 1}
        assert registered.get_work_wire_spec().zeroed == 1
        assert registered.is_applicable()
        assert not registered.exact_resources

    def test_named_rule_without_resources(self):
        """Naming a rule does not register resource requirements."""

        @register_resources(None, name="to_cnot")
        def rule(wires):
            qp.CNOT(wires=wires)

        assert rule.name == "to_cnot"
        assert rule._compute_resources is None  # pylint: disable=protected-access

    @pytest.mark.parametrize("name", ["_hidden", "__hidden"])
    def test_underscore_names_rejected(self, name):
        """Private function names cannot be used as public rule names."""

        def _rule(wires):
            qp.CNOT(wires=wires)

        with pytest.raises(ValueError, match="must not start with an underscore"):
            register_resources(None, name=name)(_rule)

        rule = register_resources({qp.CNOT: 1}, _rule, name="public")
        with pytest.raises(ValueError, match="must not start with an underscore"):
            register_resources(None, rule, name=name)
        assert rule.name == "public"

    def test_register_resources_rejects_renaming_registered_rule(self):
        """Registered rules retain their original lookup name."""

        @register_resources({qp.CNOT: 1}, name="custom")
        def rule(wires):
            qp.CNOT(wires=wires)

        with qp.decomposition.local_decomps():
            qp.add_decomps(CustomOp, rule)
            with pytest.raises(ValueError, match="already registered"):
                register_resources(None, rule, name="renamed")
            assert rule.name == "custom"
            assert qp.list_decomps(CustomOp)["custom"] is rule
            assert "renamed" not in qp.list_decomps(CustomOp)

    def test_private_function_default_name(self):
        """Undecorated rule objects derive a public name without leading underscores."""

        def __private_rule(wires):
            qp.CNOT(wires=wires)

        assert DecompositionRule(__private_rule).name == "private_rule"

    @pytest.mark.parametrize("name", [None, "custom_strategy"])
    @pytest.mark.parametrize("existing_rule", [False, True])
    def test_register_resources_direct_name(self, name, existing_rule):
        """The direct form names fresh rules and preserves existing names when omitted."""

        def _rule(wires):
            qp.CNOT(wires=wires)

        func = DecompositionRule(_rule, name="original") if existing_rule else _rule
        if existing_rule:
            func.add_condition(lambda num_wires: num_wires == 2)

        rule = register_resources(
            {qp.CNOT: 1},
            func,
            name=name,
            work_wires={"zeroed": 1},
            exact=False,
        )
        expected_name = name if name is not None else ("original" if existing_rule else "rule")
        assert rule.name == expected_name
        assert inspect.signature(rule) == inspect.signature(_rule)
        assert rule.compute_resources().gate_counts == {abstractify(qp.CNOT): 1}
        assert rule.get_work_wire_spec() == WorkWireSpec(zeroed=1)
        assert not rule.exact_resources
        assert rule.is_applicable(num_wires=2)
        assert rule.is_applicable(num_wires=3) is not existing_rule

    def test_wraps_rule(self):
        """Test that a DecompositionRule has the same sig and docstring as the qfunc."""

        def f(x, wires: qp.wires.Wires, arg: str = "hello"):  # pylint: disable=unused-argument
            """A docstring."""

        rule = qp.decomposition.DecompositionRule(f, {})
        assert inspect.signature(rule) == inspect.signature(f)

        assert rule.__doc__ == """A docstring."""

    @pytest.mark.parametrize("exact_resources", [False, True])
    def test_create_decomposition_rule(self, exact_resources):
        """Test that a DecompositionRule object can be created."""

        def multi_rz_decomposition(theta, wires, **__):
            for w0, w1 in zip(wires[-1:0:-1], wires[-2::-1]):
                qp.CNOT(wires=(w0, w1))
            qp.RZ(theta, wires=wires[0])
            for w0, w1 in zip(wires[1:], wires[:-1]):
                qp.CNOT(wires=(w0, w1))

        def _multi_rz_resources(num_wires):
            return {
                qp.RZ: 1,
                qp.CNOT: 2 * (num_wires - 1),
            }

        multi_rz_decomposition = register_resources(
            _multi_rz_resources,
            multi_rz_decomposition,
            exact=exact_resources,
            name="multi_rz_decomposition",
        )

        assert isinstance(multi_rz_decomposition, DecompositionRule)

        with qp.queuing.AnnotatedQueue() as q:
            multi_rz_decomposition(0.5, wires=[0, 1, 2])

        assert q.queue == [
            qp.CNOT(wires=[2, 1]),
            qp.CNOT(wires=[1, 0]),
            qp.RZ(0.5, wires=[0]),
            qp.CNOT(wires=[1, 0]),
            qp.CNOT(wires=[2, 1]),
        ]

        assert multi_rz_decomposition.compute_resources(num_wires=3) == Resources(
            gate_counts={abstractify(qp.RZ): 1, abstractify(qp.CNOT): 4}
        )
        assert multi_rz_decomposition.exact_resources is exact_resources

    @pytest.mark.parametrize("exact_resources", [False, True])
    def test_decomposition_decorator(self, exact_resources):
        """Tests creating a decomposition rule using the decorator syntax."""

        def _multi_rz_resources(num_wires):
            return {
                qp.RZ: 1,
                qp.CNOT: 2 * (num_wires - 1),
            }

        @register_resources(
            _multi_rz_resources, exact=exact_resources, name="multi_rz_decomposition"
        )
        def multi_rz_decomposition(theta, wires, **__):
            for w0, w1 in zip(wires[-1:0:-1], wires[-2::-1]):
                qp.CNOT(wires=(w0, w1))
            qp.RZ(theta, wires=wires[0])
            for w0, w1 in zip(wires[1:], wires[:-1]):
                qp.CNOT(wires=(w0, w1))

        assert isinstance(multi_rz_decomposition, DecompositionRule)
        assert multi_rz_decomposition.exact_resources is exact_resources

        with qp.queuing.AnnotatedQueue() as q:
            multi_rz_decomposition(0.5, wires=[0, 1, 2])

        assert q.queue == [
            qp.CNOT(wires=[2, 1]),
            qp.CNOT(wires=[1, 0]),
            qp.RZ(0.5, wires=[0]),
            qp.CNOT(wires=[1, 0]),
            qp.CNOT(wires=[2, 1]),
        ]

        assert multi_rz_decomposition.compute_resources(num_wires=3) == Resources(
            gate_counts={abstractify(qp.RZ): 1, abstractify(qp.CNOT): 4}
        )

    def test_decomposition_condition(self):
        """Tests that the register_condition works."""

        @register_resources({qp.H: 2, qp.Toffoli: 1}, name="rule_1")
        @register_condition(lambda num_wires: num_wires == 3)
        def rule_1(wires, **__):
            raise NotImplementedError

        assert isinstance(rule_1, DecompositionRule)
        assert rule_1.is_applicable(num_wires=3)
        assert not rule_1.is_applicable(num_wires=2)
        assert rule_1.compute_resources(num_wires=3) == Resources(
            {abstractify(qp.H): 2, abstractify(qp.Toffoli): 1}
        )

        @register_condition(lambda num_wires: num_wires == 3)
        @register_resources({qp.H: 2, qp.Toffoli: 1}, name="rule_2")
        def rule_2(wires, **__):
            raise NotImplementedError

        assert isinstance(rule_2, DecompositionRule)
        assert rule_2.is_applicable(num_wires=3)
        assert not rule_2.is_applicable(num_wires=2)
        assert rule_2.compute_resources(num_wires=3) == Resources(
            {abstractify(qp.H): 2, abstractify(qp.Toffoli): 1}
        )

        def _resource_fn(**_):
            return {qp.H: 2, qp.Toffoli: 1}

        @register_resources(_resource_fn, name="rule_3")
        @register_condition(lambda num_wires: num_wires == 3)
        def rule_3(wires, **__):
            raise NotImplementedError

        assert isinstance(rule_3, DecompositionRule)
        assert rule_3.is_applicable(num_wires=3)
        assert not rule_3.is_applicable(num_wires=2)
        assert rule_3.compute_resources(num_wires=3) == Resources(
            {abstractify(qp.H): 2, abstractify(qp.Toffoli): 1}
        )

    @pytest.mark.parametrize("exact_resources", [False, True])
    def test_inspect_decomposition_rule(self, exact_resources):
        """Tests that the source code for a decomposition rule can be inspected."""

        @register_resources({qp.H: 2, qp.CNOT: 1}, exact=exact_resources, name="my_cz")
        def my_cz(wires):
            qp.H(wires[0])
            qp.CNOT(wires=wires)
            qp.H(wires[0])

        assert str(my_cz) == dedent("""
                @register_resources({qp.H: 2, qp.CNOT: 1}, exact=exact_resources, name="my_cz")
                def my_cz(wires):
                    qp.H(wires[0])
                    qp.CNOT(wires=wires)
                    qp.H(wires[0])
                """).strip()

    def test_decomposition_rule_name(self):
        """Tests the name attribute of a decomposition rule."""

        name = "custom_cz"

        # Test that the name is correctly set when creating a fresh rule.

        @register_resources({qp.H: 2, qp.CNOT: 1}, name=name)
        def my_cz(wires):
            qp.H(wires[0])
            qp.CNOT(wires=wires)
            qp.H(wires[0])

        expected_name = name
        assert my_cz.name == expected_name
        assert repr(my_cz) == f"DecompositionRule(name={expected_name})"

        # Test that the name is correctly set when decorating an existing
        # rule that was previously created by `register_condition`

        @register_resources({qp.H: 2, qp.CNOT: 1}, name=name)
        @register_condition(lambda **_: True)
        def my_cz_second(wires):
            qp.H(wires[0])
            qp.CNOT(wires=wires)
            qp.H(wires[0])

        expected_name = name
        assert my_cz_second.name == expected_name
        assert repr(my_cz_second) == f"DecompositionRule(name={expected_name})"

    def test_error_raised_with_no_resource_fn(self):
        """Tests that an error is raised when no resource fn is provided."""

        def multi_rz_decomposition(theta, wires, **__):
            for w0, w1 in zip(wires[-1:0:-1], wires[-2::-1]):
                qp.CNOT(wires=(w0, w1))
            qp.RZ(theta, wires=wires[0])
            for w0, w1 in zip(wires[1:], wires[:-1]):
                qp.CNOT(wires=(w0, w1))

        multi_rz_decomposition = register_resources(
            None, multi_rz_decomposition, name="multi_rz_decomposition"
        )

        with pytest.raises(NotImplementedError, match="No resource estimation found"):
            multi_rz_decomposition.compute_resources(num_wires=3)

    def test_custom_symbolic_decomposition(self):
        """Tests that custom decomposition rules for symbolic operators can be registered."""

        @register_resources({qp.RX: 1, qp.RZ: 1}, name="my_adjoint_custom_op")
        def my_adjoint_custom_op(theta, wires, **__):
            qp.RX(theta, wires=wires[0])
            qp.RZ(theta, wires=wires[1])

        qp.add_decomps("Adjoint(NonParametricOp)", my_adjoint_custom_op)
        op = qp.adjoint(NonParametricOp(wires=[0, 1]))
        assert qp.decomposition.has_decomp(op)
        assert list(qp.list_decomps(op)) == [my_adjoint_custom_op]
        assert qp.decomposition.has_decomp(op.name)
        assert list(qp.list_decomps(op.name)) == [my_adjoint_custom_op, adjoint_cancel]

    def test_auto_wrap_in_resource_op(self):
        """Tests that simply classes can be auto-wrapped in a ``CompressionResourceOp``."""

        class DummyOp(Operator):
            resource_keys = set()

        @register_resources({DummyOp: 1}, name="custom_decomp")
        def custom_decomp(*_, **__):
            raise NotImplementedError

        assert custom_decomp.compute_resources() == Resources(gate_counts={abstractify(DummyOp): 1})

        def custom_decomp_2(*_, **__):
            raise NotImplementedError

        custom_decomp_2 = register_resources(
            {abstractify(DummyOp): 1}, custom_decomp_2, name="custom_decomp_2"
        )

        assert custom_decomp_2.compute_resources() == Resources(
            gate_counts={abstractify(DummyOp): 1}
        )

    @pytest.mark.parametrize(
        "my_arg_specs",
        (
            pytest.param(
                {"angles": Float[-1], "eps": Float, "wires": Wire[1]},
                id="full_signature_with_dynamic_axis",
            ),
            pytest.param({"angles": Float[3]}, id="partial_signature"),
            pytest.param(None, id="no_signature"),
        ),
    )
    def test_operator_without_fixed_sig_raises_error(self, my_arg_specs):
        """Tests that if an operator type without a fixed_sig is used, an error is raised."""

        class MissingFixedSigOp(Operator2):
            dynamic_argnames = ("angles", "eps")

            arg_specs = my_arg_specs

            def __init__(self, angles, eps, wires):  # pylint: disable=useless-parent-delegation
                super().__init__(angles, eps, wires)

        @register_resources({MissingFixedSigOp: 1}, name="custom_decomp")
        def custom_decomp(*_, **__):
            raise NotImplementedError

        with pytest.raises(TypeError, match="'MissingFixedSigOp' must set 'arg_specs'"):
            _ = custom_decomp.compute_resources()

    @pytest.mark.parametrize(
        "abstract_sig, concrete_sig",
        [
            (
                {
                    "phi": Float,
                    "matrix": Float[2, 2],
                    "wires": Wire[1],
                },
                {"phi": 1.5, "matrix": np.ones((2, 2), dtype=float), "wires": 5},
            ),
            (
                {
                    "phi": Int,
                    "matrix": Int[2, 2],
                    "wires": Wire[1],
                },
                {"phi": 5, "matrix": np.ones((2, 2), dtype=int), "wires": 5},
            ),
        ],
    )
    def test_resource_keys_are_abstract_operators(self, abstract_sig, concrete_sig):
        """Tests that abstract operators can be used as keys."""

        class FixedSigOp(Operator2):
            dynamic_argnames = ("phi", "matrix")

            arg_specs = abstract_sig

            def __init__(self, phi, matrix, wires):  # pylint: disable=useless-parent-delegation
                super().__init__(phi, matrix, wires)

        @register_resources(
            {
                # all three represent the same abstract operator
                FixedSigOp: 1,
                FixedSigOp(**abstract_sig): 2,
                FixedSigOp(**concrete_sig): 3,
            },
            name="custom_decomp",
        )
        def custom_decomp(*_, **__):
            raise NotImplementedError

        # Gets grouped together
        exp_dict = {FixedSigOp(**abstract_sig): 6}  # 1 + 2 + 3
        assert custom_decomp.compute_resources().gate_counts == exp_dict

    def test_auto_wrap_fails(self):
        """Tests that an op with non-empty resource_keys cannot be auto-wrapped."""

        class DummyOp(Operator):
            resource_keys = {"foo"}

        @register_resources({DummyOp: 1}, name="custom_decomp")
        def custom_decomp(*_, **__):
            raise NotImplementedError

        with pytest.raises(TypeError, match="Missing keyword arguments for resource_rep"):
            custom_decomp.compute_resources()

        def custom_decomp_2(*_, **__):
            raise NotImplementedError

        with pytest.raises(TypeError, match="must be a subclass of Operator"):
            custom_decomp_2 = register_resources({int: 1}, custom_decomp_2, name="custom_decomp_2")
            custom_decomp_2.compute_resources()

    def test_register_work_wires(self):
        """Tests that a decomposition can register work wire requirements"""

        @register_resources(
            {qp.CNOT: 3},
            work_wires={"zeroed": 1, "garbage": 2, "borrowed": 3, "burnable": 4},
            name="custom_decomp",
        )
        def custom_decomp(*_, **__):
            raise NotImplementedError

        assert custom_decomp.get_work_wire_spec() == WorkWireSpec(1, 3, 4, 2)

        @register_resources(
            lambda num_wires: {qp.CNOT: num_wires},
            work_wires=lambda num_wires: {
                "zeroed": num_wires // 2,
                "borrowed": num_wires - num_wires // 2,
            },
            name="custom_decomp_2",
        )
        @register_condition(lambda num_wires: num_wires > 2)
        def custom_decomp_2(*_, **__):
            raise NotImplementedError

        assert custom_decomp_2.get_work_wire_spec(num_wires=5) == WorkWireSpec(zeroed=2, borrowed=3)

    @pytest.mark.parametrize("exact_resources", [False, True])
    def test_set_resources(self, exact_resources):
        """Test that a DecompositionRule object can be assigned new resources."""

        def multi_rz_decomposition(theta, wires, **__):
            for w0, w1 in zip(wires[-1:0:-1], wires[-2::-1]):
                qp.CNOT(wires=(w0, w1))
            qp.RZ(theta, wires=wires[0])
            for w0, w1 in zip(wires[1:], wires[:-1]):
                qp.CNOT(wires=(w0, w1))

        def _multi_rz_resources_old(num_wires):
            return {
                qp.RZ: 500,
                qp.CNOT: 2 * (num_wires - 1),
            }

        def _multi_rz_resources_new(num_wires):
            return {
                qp.RZ: 1,
                qp.CNOT: 2 * (num_wires - 1),
            }

        multi_rz_decomposition = register_resources(
            _multi_rz_resources_old,
            multi_rz_decomposition,
            exact=exact_resources,
            name="multi_rz_decomposition",
        )

        assert isinstance(multi_rz_decomposition, DecompositionRule)
        assert multi_rz_decomposition.compute_resources(num_wires=3) == Resources(
            gate_counts={abstractify(qp.RZ): 500, abstractify(qp.CNOT): 4}
        )
        assert multi_rz_decomposition.exact_resources is exact_resources

        # Overwrite resources
        multi_rz_decomposition.set_resources(
            _multi_rz_resources_new, exact_resources=not exact_resources
        )

        assert multi_rz_decomposition.compute_resources(num_wires=3) == Resources(
            gate_counts={abstractify(qp.RZ): 1, abstractify(qp.CNOT): 4}
        )
        assert multi_rz_decomposition.exact_resources is not exact_resources

    @pytest.mark.parametrize(
        "op",
        [
            ParametrizedHybridOp(Float[-1], Wire[3], DynOp(Float[3], Wire[3])),  # data not fixed
            ParametrizedHybridOp(Float[3], Wire[3], DynOp(Float[...], Wire[3])),  # hybrid not fixed
            ParametrizedHybridOp(Float[3], Wire[3], DynOp(0.5, Wire[3])),  # data not even abstract
        ],
    )
    def test_verify_operator2_is_abstract_and_fixed(self, op):
        """Tests that the resource function can only contain abstract and fixed Operator2."""

        with pytest.raises(TypeError, match="abstract data of undetermined dimensions"):
            _verify_is_abstract_and_fixed(op)

    def test_verify_operator2_with_legacy_resource_rep(self):
        """Tests that a legacy resource rep is a valid fully abstract leaf of an Operator2."""

        # e.g. ``Select`` stores the resource reps of its legacy target operators
        op = ParametrizedHybridOp(Float[3], Wire[3], qp.resource_rep(qp.ops.Sum))
        _verify_is_abstract_and_fixed(op)


class TestDecompDictionary:
    """Tests the behaviour of adding and getting decomposition rules."""

    def test_add_and_list_decomps(self):
        """Tests that decomposition rules can be registered for an operator."""

        class SomeOtherOp(Operator):
            pass

        assert not qp.decomposition.has_decomp(SomeOtherOp)

        @register_resources({qp.RZ: 2, qp.CNOT: 1}, name="custom_decomp")
        def custom_decomp(theta, wires, **__):
            qp.RZ(theta, wires=wires[0])
            qp.CNOT(wires=[wires[0], wires[1]])
            qp.RZ(theta, wires=wires[0])

        @register_resources({qp.RX: 2, qp.CZ: 1}, name="custom_decomp2")
        def custom_decomp2(theta, wires, **__):
            qp.RX(theta, wires=wires[0])
            qp.CZ(wires=[wires[0], wires[1]])
            qp.RX(theta, wires=wires[0])

        @register_resources({qp.RY: 2, qp.CNOT: 1}, name="custom_decomp3")
        def custom_decomp3(theta, wires, **__):
            qp.RY(theta, wires=wires[0])
            qp.CNOT(wires=[wires[0], wires[1]])
            qp.RY(theta, wires=wires[0])

        qp.add_decomps(SomeOtherOp, custom_decomp)
        qp.add_decomps(SomeOtherOp, custom_decomp2, custom_decomp3)

        assert qp.decomposition.has_decomp(SomeOtherOp)
        assert qp.decomposition.has_decomp(SomeOtherOp(wires=[0, 1]))
        assert list(qp.list_decomps(SomeOtherOp)) == [
            custom_decomp,
            custom_decomp2,
            custom_decomp3,
        ]
        assert list(qp.list_decomps(SomeOtherOp(wires=[0, 1]))) == [
            custom_decomp,
            custom_decomp2,
            custom_decomp3,
        ]

        def custom_decomp4(theta, wires, **__):
            qp.RZ(theta, wires=wires[0])
            qp.CZ(wires=[wires[0], wires[1]])
            qp.RZ(theta, wires=wires[0])

        with pytest.raises(TypeError, match="decomposition rule must be a qfunc with a resource"):
            qp.add_decomps(SomeOtherOp, custom_decomp4)

    def test_add_decomp_duplicate_names(self):
        """Tests that you cannot add decomposition rules with duplicate names."""

        class AnotherOp(Operator):
            pass

        @register_resources({qp.RZ: 2, qp.CNOT: 1}, name="custom_decomp")
        def custom_decomp(theta, wires, **_):
            qp.RZ(theta, wires=wires[0])
            qp.CNOT(wires=[wires[0], wires[1]])
            qp.RZ(theta, wires=wires[0])

        @register_resources({}, name="custom_decomp")
        def some_decomp(theta, wires, **_):
            raise NotImplementedError

        with pytest.raises(ValueError, match="multiple decompositions with the same name"):
            qp.add_decomps(AnotherOp, custom_decomp, some_decomp)

        qp.add_decomps(AnotherOp, custom_decomp)

        with pytest.raises(ValueError, match="name: custom_decomp already exists"):
            qp.add_decomps(AnotherOp, some_decomp)

    def test_add_decomp_exact_alias(self):
        """Tests that adding exactly the same decomp rule twice does not error out."""

        class AnotherOp(Operator):
            pass

        @register_resources({qp.RZ: 2, qp.CNOT: 1}, name="custom_decomp")
        def custom_decomp(theta, wires, **_):
            qp.RZ(theta, wires=wires[0])
            qp.CNOT(wires=[wires[0], wires[1]])
            qp.RZ(theta, wires=wires[0])

        qp.add_decomps(AnotherOp, custom_decomp)

        # this shouldn't error out
        qp.add_decomps(AnotherOp, custom_decomp)

        assert list(qp.list_decomps(AnotherOp)) == [custom_decomp]

    def test_local_decomp_context(self):
        """Tests the local context manager for decompositions."""

        assert not qp.decomposition.has_decomp(CustomOp)

        @register_resources({qp.RZ: 2, qp.CNOT: 1}, name="custom_decomp")
        def custom_decomp(theta, wires, **__):
            qp.RZ(theta, wires=wires[0])
            qp.CNOT(wires=[wires[0], wires[1]])
            qp.RZ(theta, wires=wires[0])

        @register_resources({qp.RX: 2, qp.CZ: 1}, name="custom_decomp2")
        def custom_decomp2(theta, wires, **__):
            qp.RX(theta, wires=wires[0])
            qp.CZ(wires=[wires[0], wires[1]])
            qp.RX(theta, wires=wires[0])

        @register_resources({qp.RY: 2, qp.CNOT: 1}, name="custom_decomp3")
        def custom_decomp3(theta, wires, **__):
            qp.RY(theta, wires=wires[0])
            qp.CNOT(wires=[wires[0], wires[1]])
            qp.RY(theta, wires=wires[0])

        with qp.decomposition.local_decomps():
            qp.add_decomps(CustomOp, custom_decomp)
            qp.add_decomps(CustomOp, custom_decomp2, custom_decomp3)
            qp.add_decomps(qp.CRX, custom_decomp)

            assert qp.decomposition.has_decomp(CustomOp)
            assert qp.decomposition.has_decomp(CustomOp(wires=[0, 1]))
            assert list(qp.list_decomps(CustomOp)) == [
                custom_decomp,
                custom_decomp2,
                custom_decomp3,
            ]
            assert custom_decomp in qp.list_decomps(qp.CRX)

        # test that the context properly cleans up.
        assert list(qp.list_decomps(CustomOp)) == []
        assert not qp.decomposition.has_decomp(CustomOp)
        assert custom_decomp not in qp.list_decomps(qp.CRX)

    def test_list_decomps_adjoint2(self):
        """Tests that list_decomps populate the adjoint decomposition rules."""

        @register_resources({qp.RZ: 2, qp.CNOT: 1}, name="adjoint_rule")
        def _adjoint_rule(theta, wires):
            raise NotImplementedError

        @register_resources({qp.RX: 2, qp.CZ: 1}, name="custom_rule")
        def custom_rule(theta, wires):
            raise NotImplementedError

        @register_resources({qp.RY: 2, qp.CNOT: 1}, name="custom_rule2")
        def custom_rule2(theta, wires):
            raise NotImplementedError

        qp.add_decomps("Adjoint(DynOp)", _adjoint_rule)
        qp.add_decomps(DynOp, custom_rule)
        qp.add_decomps(DynOp, custom_rule2)

        rule_names = {rule.name for rule in qp.list_decomps(Adjoint2(DynOp(Float, Wire[1])))}
        assert rule_names == {"adjoint_rule", "adjoint(custom_rule)", "adjoint(custom_rule2)"}

        op = qp.adjoint(qp.adjoint(NonParametricOp(wires=[0, 1])))
        assert [rule.name for rule in qp.list_decomps(op)] == ["cancel"]

    def test_list_decomps_controlled2(self):
        """Tests that list_decomps populate the adjoint decomposition rules."""

        @register_resources({qp.RZ: 2, qp.CNOT: 1}, name="controlled_rule")
        def _controlled_rule(base, control_wires, control_values, **_):
            raise NotImplementedError

        @register_resources({qp.RX: 2, qp.CZ: 1}, name="custom_rule")
        def custom_rule(theta, wires):
            raise NotImplementedError

        @register_resources({qp.RY: 2, qp.CNOT: 1}, work_wires={"zeroed": 1}, name="custom_rule2")
        def custom_rule2(theta, wires):
            raise NotImplementedError

        qp.add_decomps("Controlled(DynOp)", _controlled_rule)
        qp.add_decomps(DynOp, custom_rule)
        qp.add_decomps(DynOp, custom_rule2)

        op = qp.ctrl(qp.adjoint(DynOp(Float, Wire[1])), control=Wire[1])
        rule_names = {rule.name for rule in qp.list_decomps(op)}
        assert rule_names == {"flip_adjoint"}

        op = qp.ctrl(DynOp(Float, Wire[1]), control=Wire[1])
        rule_names = {rule.name for rule in qp.list_decomps(op)}
        assert rule_names == {
            "controlled_rule",
            "controlled(custom_rule)",
            "controlled(custom_rule2)",
        }

        class AnotherOp(DynOp):
            has_matrix = True
            name = "DynOp"

        op = qp.ctrl(AnotherOp(Float, Wire[1]), control=Wire[4])
        rule_names = {rule.name for rule in qp.list_decomps(op)}
        assert rule_names == {
            "controlled_rule",
            "controlled(custom_rule)",
            "controlled(custom_rule2)",
            "single_work_wire",
            "to_unitary",
        }

    def test_list_pow_decomps2(self):
        """Tests the rules listed by _list_pow_decomps for a Pow2, covering all branches."""

        # a fixed decomposition rule overrides everything else
        op = pow(DynOp(0.5, wires=0), 2)
        with qp.decomposition.local_decomps():
            _fix_decomp(op, pow_repeat_base)
            assert list(qp.list_decomps(op)) == [pow_repeat_base]

        # custom decomp registered for the power
        with qp.decomposition.local_decomps():

            @register_resources({DynOp: 1}, name="custom_decomp")
            def _custom_decomp(base, z):
                raise NotImplementedError

            qp.add_decomps("Pow(DynOp)", _custom_decomp)
            assert _custom_decomp in qp.list_decomps(op)

        # nested powers list only the pow_merge_powers rule
        nested = pow(pow(qp.S(0), 3), 2)
        assert list(qp.list_decomps(nested)) == [pow_merge_powers]

        # a power of an adjoint lists only the pow_flip_adjoint rule
        pow_adjoint = pow(qp.adjoint(DynOp(0.5, wires=0)), 2)
        assert list(qp.list_decomps(pow_adjoint)) == [pow_flip_adjoint]

        # an integer power appends pow_repeat_base to the custom rules
        integer_pow = pow(DynOp(0.5, wires=0), 3)
        assert pow_repeat_base in qp.list_decomps(integer_pow)

        # a non-integer power does not append pow_repeat_base
        fractional_pow = pow(DynOp(0.5, wires=0), 0.5)
        assert pow_repeat_base not in qp.list_decomps(fractional_pow)

    def test_mcm_and_allocation_rules_skipped_for_adjoint2(self):
        """Tests that rules containing MCMs and wire allocations can't be adjointed."""

        @register_resources({qp.RX: 2, qp.CZ: 1, MidMeasure(wires=Wire[1]): 1}, name="custom_rule")
        def custom_rule(theta, wires):
            raise NotImplementedError

        @register_resources({qp.RY: 2, qp.CNOT: 1}, work_wires={"zeroed": 1}, name="custom_rule2")
        def custom_rule2(theta, wires, **__):
            raise NotImplementedError

        qp.add_decomps(DynOp, custom_rule)
        qp.add_decomps(DynOp, custom_rule2)

        assert list(qp.list_decomps(Adjoint2(DynOp(Float, Wire[1])))) == []

    def test_mcm_rules_skipped_for_controlled2(self):
        """Tests that rules containing MCMs are skipped for controlled."""

        @register_resources({qp.RX: 2, qp.CZ: 1, MidMeasure(wires=Wire[1]): 1}, name="custom_rule")
        def custom_rule(theta, wires):
            raise NotImplementedError

        qp.add_decomps(DynOp, custom_rule)
        # Single control wire so general multi-control rules are not listed.
        op = ControlledOp2(DynOp(Float, Wire[1]), control_wires=Wire[1])
        assert list(qp.list_decomps(op)) == []


@pytest.mark.unit
class TestListDecompsByName:
    """Tests symbolic fallback candidates retrieved by operator name."""

    @pytest.mark.parametrize("op_name", ["C(DynOp)", "Controlled(DynOp)"])
    def test_custom_and_generic_rules(self, op_name):
        """String lookup includes fallbacks while direct lookup only includes registrations."""

        @register_resources({qp.X: 1})
        def custom_rule(*_, **__):
            raise NotImplementedError

        qp.add_decomps("C(DynOp)", custom_rule)
        expected = [
            custom_rule,
            controlled_to_unitary,
            many_zeroed_work_wires,
            single_work_wire,
        ]
        assert list(qp.list_decomps(op_name)) == expected
        assert list(_get_registered_decomps(to_name(op_name))) == [custom_rule]
        assert list(_list_decomps(op_name)) == expected

        op = ControlledOp2(DynOp(Float, Wire[1]), control_wires=Wire[1])
        assert list(_list_decomps(op)) == [custom_rule]
        assert list(qp.list_decomps(op)) == [custom_rule]

    @pytest.mark.parametrize(
        "family, op, rules",
        [
            ("Adjoint", qp.adjoint(DynOp(0.3, 0)), [adjoint_cancel]),
            (
                "Pow",
                qp.pow(DynOp(0.3, 0), 2),
                [pow_merge_powers, pow_flip_adjoint, pow_repeat_base],
            ),
        ],
    )
    def test_generic_modifier_registry(self, family, op, rules):
        """The family name, wrapper class and specialized name share the generic rules."""
        assert list(qp.list_decomps(family)) == rules
        assert list(qp.list_decomps(type(op))) == rules
        assert list(qp.list_decomps(op.name)) == rules

        @register_resources({}, name="extra_rule")
        def extra_rule(*_, **__):
            pass

        qp.add_decomps(family, extra_rule)
        for key in (type(op), op.name, op):
            assert extra_rule in qp.list_decomps(key)
        with qp.exclude_decomps(family, "extra_rule"):
            for key in (type(op), op.name, op):
                assert extra_rule not in qp.list_decomps(key)

    @pytest.mark.parametrize(
        "name, op",
        [
            ("Adjoint(CustomOp)", qp.adjoint(CustomOp(wires=0))),
            ("Pow(CustomOp)", qp.pow(CustomOp(wires=0), 2)),
        ],
    )
    def test_applicable_to_legacy_modifier(self, name, op):
        """Named lookups retain the matching legacy rule when filtering generic candidates."""

        @register_condition(lambda base_class, **_: base_class is CustomOp)
        @register_resources({})
        def legacy_rule(*_, **__):
            pass

        qp.add_decomps(name, legacy_rule)
        assert list(qp.list_decomps(name).applicable_to(op)) == [legacy_rule]

    @pytest.mark.parametrize(
        "family, op, rule",
        [
            ("Adjoint", qp.adjoint(qp.adjoint(qp.RX(0.3, 0))), adjoint_cancel),
            ("Pow", qp.pow(qp.pow(qp.RX(0.3, 0), 2), 3), pow_merge_powers),
            ("Pow", qp.pow(qp.adjoint(qp.RX(0.3, 0)), 2), pow_flip_adjoint),
        ],
    )
    def test_modifier_shortcut_exclusion(self, family, op, rule):
        """A shortcut can be excluded on the nested operator itself."""
        with qp.exclude_decomps(family, rule.name):
            assert rule not in qp.list_decomps(op.name)
            assert list(qp.list_decomps(op)) == [rule]
        with qp.exclude_decomps(op, rule.name):
            assert rule not in qp.list_decomps(op)

    def test_exclude_pow_fallback(self):
        """Excluding the generic repetition rule also removes it from power instances."""
        op = qp.pow(qp.RX(0.3, 0), 2)
        assert pow_repeat_base in qp.list_decomps(op)
        with qp.exclude_decomps("Pow", "repeat_base"):
            assert pow_repeat_base not in qp.list_decomps(op)

    @pytest.mark.parametrize(
        "family, op, generic_rule",
        [
            ("Pow", qp.pow(DynOp(0.3, 0), 2), pow_repeat_base),
            (
                "ControlledOp",
                ControlledOp2(DynOpWithMatrix(0.1, 0.2, 0.3, wires=0), control_wires=[1]),
                controlled_to_unitary,
            ),
        ],
    )
    def test_duplicate_generic_rule_name(self, family, op, generic_rule):
        """Name and instance lookups both reject conflicting rule names."""
        name = generic_rule.name
        assert generic_rule in qp.list_decomps(op)

        @register_resources({}, name=name)
        def custom_rule(*_, **__):
            pass

        qp.add_decomps(op.name, custom_rule)
        for key in (op.name, op):
            with pytest.raises(ValueError, match="must have unique names"):
                qp.list_decomps(key)
        assert qp.list_decomps(family)[name] is generic_rule

    @pytest.mark.parametrize("op_name", ["C(X)", "Controlled(X)"])
    def test_controlled_aliases_are_normalized_by_dispatch(self, op_name):
        """Dispatch normalizes aliases while the registry helper uses exact names."""

        @register_resources({qp.X: 1})
        def custom_rule(*_, **__):
            raise NotImplementedError

        qp.add_decomps(op_name, custom_rule)
        assert custom_rule in _get_registered_decomps(to_name(op_name))
        assert custom_rule not in _get_registered_decomps(op_name)
        assert custom_rule in qp.list_decomps(op_name)
        assert "to_unitary" in qp.list_decomps(op_name)

    @pytest.mark.parametrize("op_name", ["C(UnregisteredOp)", "Controlled(UnregisteredOp)"])
    def test_unregistered_controlled_name(self, op_name):
        """Controlled names without custom registrations still have generic candidates."""
        assert list(qp.list_decomps(op_name)) == [
            controlled_to_unitary,
            many_zeroed_work_wires,
            single_work_wire,
        ]

    @pytest.mark.parametrize("op_name", ["RX", "X", "UnregisteredOp"])
    def test_other_names(self, op_name):
        """Other names continue to retrieve only direct registrations."""
        assert list(qp.list_decomps(op_name)) == list(_get_registered_decomps(to_name(op_name)))

    def test_registered_lookup_ignores_fixed_rules_and_exclusions(self):
        """The registry helper only returns direct registrations."""

        @register_resources({qp.X: 1})
        def custom_rule(*_, **__):
            raise NotImplementedError

        @register_resources({qp.Y: 1})
        def fixed_rule(*_, **__):
            raise NotImplementedError

        qp.add_decomps("C(DynOp)", custom_rule)
        with qp.decomposition.exclude_decomps("C(DynOp)", "custom_rule"):
            _fix_decomp("C(DynOp)", fixed_rule)
            assert list(_get_registered_decomps("C(DynOp)")) == [custom_rule]
            assert list(_list_decomps("C(DynOp)")) == [fixed_rule]
            assert list(qp.list_decomps("C(DynOp)")) == [fixed_rule]

    def test_fixed_rule_and_exclusions(self):
        """Fixed rules override fallbacks, and exclusions apply to all candidates."""

        @register_resources({qp.X: 1})
        def custom_rule(*_, **__):
            raise NotImplementedError

        qp.add_decomps("C(DynOp)", custom_rule)
        with qp.decomposition.exclude_decomps("C(DynOp)", "custom_rule", "single_work_wire"):
            assert list(qp.list_decomps("C(DynOp)")) == [
                controlled_to_unitary,
                many_zeroed_work_wires,
            ]

        _fix_decomp("C(DynOp)", custom_rule)
        assert list(qp.list_decomps("C(DynOp)")) == [custom_rule]
        with qp.decomposition.exclude_decomps("C(DynOp)", "custom_rule"):
            assert not qp.list_decomps("C(DynOp)")

    def test_controlled_op_registrations(self):
        """Rules added to or excluded from "ControlledOp" apply to controlled operators looked up
        by name and by instance."""

        @register_resources({qp.X: 1})
        def generic_rule(*_, **__):
            raise NotImplementedError

        qp.add_decomps("ControlledOp", generic_rule)
        op = ControlledOp2(DynOp(Float, Wire[1]), control_wires=Wire[1])
        assert generic_rule in qp.list_decomps("C(DynOp)")
        assert generic_rule in qp.list_decomps(op)

        with qp.decomposition.exclude_decomps("ControlledOp", "generic_rule"):
            assert generic_rule not in qp.list_decomps("C(DynOp)")
            assert generic_rule not in qp.list_decomps(op)

    def test_returned_collection_is_a_copy(self):
        """Mutating lookup results does not register new rules."""

        @register_resources({qp.X: 1})
        def custom_rule(*_, **__):
            raise NotImplementedError

        qp.list_decomps("C(DynOp)").append(custom_rule)
        _get_registered_decomps("C(DynOp)").append(custom_rule)
        assert custom_rule not in qp.list_decomps("C(DynOp)")
        assert not _get_registered_decomps("C(DynOp)")

    @pytest.mark.parametrize("has_matrix", [False, True])
    @pytest.mark.parametrize("num_target_wires", [1, 2])
    def test_controlled_unitary_condition(self, has_matrix, num_target_wires):
        """The candidate requires a single target wire and a base matrix."""
        base = (
            DynOpWithMatrix(Float, Float, Float, Wire[num_target_wires])
            if has_matrix
            else DynOp(Float, Wire[num_target_wires])
        )
        op = ControlledOp2(base, control_wires=Wire[1])
        rule = qp.list_decomps(op.name)["to_unitary"]
        assert rule.is_applicable(**op.arguments) == (has_matrix and num_target_wires == 1)

    @pytest.mark.parametrize("num_control_wires", [1, 2, 3, 4])
    def test_single_work_wire_condition(self, num_control_wires):
        """The wrapped candidate requires more than two control wires."""
        op = ControlledOp2(DynOp(Float, Wire[1]), control_wires=Wire[num_control_wires])
        rule = qp.list_decomps(op.name)["single_work_wire"]
        assert rule.is_applicable(**op.arguments) == (num_control_wires > 2)

    @pytest.mark.parametrize(
        "num_control_wires, num_work_wires, work_wire_type, expected",
        [
            (1, 1, "zeroed", False),
            (2, 0, "zeroed", False),
            (2, 1, "zeroed", True),
            (3, 1, "zeroed", False),
            (3, 2, "zeroed", True),
            (3, 2, "borrowed", False),
        ],
    )
    def test_many_work_wires_condition(
        self, num_control_wires, num_work_wires, work_wire_type, expected
    ):
        """The existing condition checks control count and available zeroed work wires."""
        op = ControlledOp2(
            DynOp(Float, Wire[1]),
            control_wires=Wire[num_control_wires],
            work_wires=Wire[num_work_wires],
            work_wire_type=work_wire_type,
        )
        rule = qp.list_decomps(op.name)["many_zeroed_work_wires"]
        assert rule.is_applicable(**op.arguments) == expected


class TestExcludeDecomps:
    """Tests the exclude_decomps function."""

    def test_exclude_without_context(self):
        """Tests that rules stay excluded without a context, but are not removed."""

        all_names = [rule.name for rule in qp.list_decomps(qp.CRX)]

        with qp.decomposition.local_decomps():
            qp.exclude_decomps(qp.CRX, "to_paulirot", "to_h_crz")
            assert "to_paulirot" not in qp.list_decomps(qp.CRX)
            assert "to_h_crz" not in qp.list_decomps(qp.CRX)

        assert [rule.name for rule in qp.list_decomps(qp.CRX)] == all_names

    def test_exclude_as_context_manager(self):
        """Tests that the rules are restored when the context exits."""

        all_names = [rule.name for rule in qp.list_decomps(qp.CRX)]

        with qp.exclude_decomps(qp.CRX, "to_paulirot"):
            assert "to_paulirot" not in qp.list_decomps(qp.CRX)

        assert [rule.name for rule in qp.list_decomps(qp.CRX)] == all_names

    def test_previous_exclusions_preserved(self):
        """Tests that rules excluded before a context remain excluded after it exits."""

        with qp.decomposition.local_decomps():
            qp.exclude_decomps(qp.CRX, "to_paulirot")
            with qp.exclude_decomps(qp.CRX, "to_paulirot", "to_h_crz"):
                assert "to_h_crz" not in qp.list_decomps(qp.CRX)
            assert "to_h_crz" in qp.list_decomps(qp.CRX)
            assert "to_paulirot" not in qp.list_decomps(qp.CRX)

    def test_rule_instance_raises_error(self):
        """Tests that passing a DecompositionRule instead of its name raises an error."""

        rule = qp.list_decomps(qp.CRX)[0]
        with pytest.raises(TypeError, match="must be excluded by name"):
            qp.exclude_decomps(qp.CRX, rule)
        assert rule in qp.list_decomps(qp.CRX)

    def test_unknown_name_raises_error(self):
        """Tests that excluding a rule that does not exist raises an error."""

        all_names = [rule.name for rule in qp.list_decomps(qp.CRX)]
        with pytest.raises(ValueError, match="Cannot find a decomposition rule named '_crx_typo'"):
            qp.exclude_decomps(qp.CRX, "to_paulirot", "_crx_typo")
        assert [rule.name for rule in qp.list_decomps(qp.CRX)] == all_names

    def test_exclude_generic_rule_from_one_power(self):
        """A specialized exclusion leaves the generic rule available for other bases."""
        with qp.exclude_decomps("Pow(DynOp)", pow_repeat_base.name):
            assert pow_repeat_base not in qp.list_decomps("Pow(DynOp)")
            assert pow_repeat_base in qp.list_decomps("Pow(RX)")

    def test_excluded_rules_can_be_excluded_again(self):
        """Tests that an already excluded rule is still recognized as an existing rule."""

        with qp.decomposition.local_decomps():
            qp.exclude_decomps(qp.CRX, "to_paulirot")
            qp.exclude_decomps(qp.CRX, "to_paulirot")
            assert "to_paulirot" not in qp.list_decomps(qp.CRX)


class TestDecompCollection:
    """Tests the DecompCollection class."""

    @pytest.fixture(autouse=True, scope="class")
    def setup(self):
        """Sets up decomposition rules for CustomOp."""

        @register_resources({qp.RZ: 2, qp.CNOT: 1}, name="custom_decomp")
        def custom_decomp(theta, wires, **_):
            qp.RZ(theta, wires=wires[0])
            qp.CNOT(wires=[wires[0], wires[1]])
            qp.RZ(theta, wires=wires[0])

        @register_resources({qp.RX: 2, qp.CZ: 1}, name="custom2")
        def custom_decomp2(theta, wires, **_):
            qp.RX(theta, wires=wires[0])
            qp.CZ(wires=[wires[0], wires[1]])
            qp.RX(theta, wires=wires[0])

        @register_resources({qp.RY: 2, qp.CNOT: 1}, name="custom_decomp3")
        def custom_decomp3(theta, wires, **_):
            qp.RY(theta, wires=wires[0])
            qp.CNOT(wires=[wires[0], wires[1]])
            qp.RY(theta, wires=wires[0])

        with qp.decomposition.local_decomps():
            qp.add_decomps(CustomOp, custom_decomp, custom_decomp2, custom_decomp3)
            yield

    def test_list_decomps_return_collection(self):
        """Tests that list_decomps returns a DecompCollection."""

        collection = qp.list_decomps(CustomOp)
        assert isinstance(collection, DecompCollection)
        assert len(collection) == 3
        assert repr(collection) == dedent("""
            DecompCollection([
                DecompositionRule(name=custom_decomp),
                DecompositionRule(name=custom2),
                DecompositionRule(name=custom_decomp3)
            ])
            """).strip()
        assert str(collection) == dedent("""
            Available Decomposition Rules:
            0: custom_decomp
            1: custom2
            2: custom_decomp3
            """).strip()

    def test_decomp_collection_access(self):
        """Tests that decomposition rules are accessible by name or index."""

        collection = qp.list_decomps(CustomOp)
        assert collection[0].name == "custom_decomp"
        assert collection["custom_decomp3"].name == "custom_decomp3"
        assert len(collection) == 3
        assert all(isinstance(rule, DecompositionRule) for rule in collection)
        assert [r.name for r in collection] == ["custom_decomp", "custom2", "custom_decomp3"]

        assert collection[0] in collection
        assert "custom_decomp" in collection
        assert "hello" not in collection
        assert 42 not in collection

        with pytest.raises(KeyError, match="Cannot find a decomposition with the given name: abc"):
            collection["abc"]  # pylint: disable=pointless-statement

    @pytest.mark.parametrize("use_inspect", [False, True])
    def test_unknown_name_lists_available_names(self, use_inspect):
        """Failed public lookups report the available names in registration order."""
        with pytest.raises(KeyError) as exc:
            if use_inspect:
                qp.inspect_decomps(CustomOp(wires=[0, 1]), "abc")
            else:
                _ = qp.list_decomps(CustomOp)["abc"]
        assert exc.value.args[0] == (
            "Cannot find a decomposition with the given name: abc. "
            "Available names: ['custom_decomp', 'custom2', 'custom_decomp3']."
        )

    def test_unknown_name_in_empty_collection(self):
        """Failed lookups in an empty collection report that no names are available."""
        with pytest.raises(KeyError) as exc:
            _ = DecompCollection()["abc"]
        assert exc.value.args[0] == (
            "Cannot find a decomposition with the given name: abc. Available names: []."
        )

    def test_append(self):
        """Tests the append method."""

        @register_resources({qp.RZ: 2, qp.CNOT: 1}, name="custom_decomp")
        def custom_decomp(*_, **__):
            raise NotImplementedError

        collection = qp.list_decomps(CustomOp)
        with pytest.raises(ValueError, match="name: custom_decomp already exists!"):
            collection.append(custom_decomp)

        custom_decomp.name = "custom3"
        collection.append(custom_decomp)
        assert "custom3" in collection
        assert len(collection) == 4

    @pytest.mark.parametrize("base", [qp.RX(0.5, 0), qp.RX(Float, Wire[1])])
    def test_applicable_to(self, base):
        """Filtering concrete and abstract powers preserves rule order and the source collection."""
        rules = qp.list_decomps("Pow")
        nested = qp.pow(qp.pow(base, 2), 3)
        applicable = rules.applicable_to(nested)

        assert isinstance(applicable, DecompCollection)
        assert list(applicable) == [pow_merge_powers, pow_repeat_base]
        assert list(rules.applicable_to(qp.pow(base, 0.5))) == []
        assert list(rules) == [pow_merge_powers, pow_flip_adjoint, pow_repeat_base]

    def test_subtract_rule_names(self):
        """Subtraction accepts an iterator of names and preserves the order of the other rules."""
        collection = qp.list_decomps(CustomOp)
        first, second, third = collection
        remaining = collection - iter([second.name, "unknown", second.name])

        assert isinstance(remaining, DecompCollection)
        assert list(remaining) == [first, third]
        assert list(collection) == [first, second, third]

    def test_concatenate(self):
        """Tests adding DecompCollection objects."""

        @register_resources({qp.RZ: 2, qp.CNOT: 1}, name="custom3")
        def custom_decomp(*_, **__):
            raise NotImplementedError

        collection = qp.list_decomps(CustomOp)
        other = [custom_decomp]

        new_collection = collection + other
        assert len(new_collection) == 4
        assert "custom3" in new_collection

        collection += other  # uses iadd
        assert len(collection) == 4
        assert "custom3" in collection


class CustomParametrizedOp(Operator):
    """A custom parametrized op for testing."""

    resource_keys = {"num_wires"}

    def __init__(self, theta, wires):
        super().__init__(theta, wires=wires)

    @property
    def resource_params(self) -> dict:
        return {"num_wires": len(self.wires)}


class TestInspectDecomps:
    """Tests inspecting decomposition rules."""

    @pytest.fixture(autouse=True, scope="class")
    def setup(self):
        """Sets up decomposition rules for CustomOp."""

        @register_condition(lambda num_wires: num_wires == 2)
        @register_resources({qp.RZ: 2, qp.CNOT: 1}, name="simple")
        def two_wires_decomp(theta, wires, **_):
            qp.RZ(theta, wires=wires[0])
            qp.CNOT(wires=[wires[0], wires[1]])
            qp.RZ(theta, wires=wires[0])

        @register_resources(
            lambda num_wires: {qp.RX: 2, qp.CZ: 2 * (num_wires - 1), qp.H: 1}, name="general_decomp"
        )
        def general_decomp(theta, wires, **_):
            @qp.for_loop(len(wires) - 1)
            def _loop(i):
                qp.CZ(wires=[wires[i], wires[i + 1]])

            @qp.for_loop(len(wires) - 1, 0, -1)
            def _loop_back(i):
                qp.CZ(wires=[wires[i - 1], wires[i]])

            qp.RX(theta, wires=wires[0])
            _loop()
            qp.H(wires[-1])
            _loop_back()
            qp.RX(theta, wires=wires[0])

        @register_condition(lambda num_wires: num_wires > 3)
        @register_resources(
            lambda num_wires: {
                qp.CZ: 6,
                qp.Toffoli: 2 * (num_wires - 1),
                qp.H: 1,
                qp.RX: 1,
                qp.ops.MidMeasure(wires=Wire[1]): 1,
            },
            work_wires={"zeroed": 2},
            name="with-aux",
        )
        def another_decomp(theta, wires, **_):
            @qp.for_loop(len(wires) - 2)
            def _loop(i):
                qp.Toffoli(wires=[wires[i], wires[i + 1], wires[i + 2]])

            @qp.for_loop(len(wires) - 1, 1, -1)
            def _loop_back(i):
                qp.Toffoli(wires=[wires[i - 2], wires[i - 1], wires[i]])

            with qp.allocate(2, "zero") as aux_wires:
                qp.CZ([wires[0], aux_wires[0]])
                qp.CZ(aux_wires)
                qp.CZ([aux_wires[1], wires[0]])
                _loop()
                qp.H(aux_wires[1])
                m = qp.measure(aux_wires[1])
                qp.cond(m, qp.RX)(theta, aux_wires[0])
                _loop_back()
                qp.CZ([aux_wires[1], wires[0]])
                qp.CZ(aux_wires)
                qp.CZ([wires[0], aux_wires[0]])

        with qp.decomposition.local_decomps():
            qp.add_decomps(CustomParametrizedOp, two_wires_decomp, general_decomp, another_decomp)
            yield

    def test_show_all_decomps(self):
        """Tests showing all decomposition rules associated with an operator."""

        result = qp.inspect_decomps(CustomParametrizedOp(0.5, wires=[0, 1]))
        assert str(result) == dedent("""
            Decomposition 0 (name: simple)
            0: ──RZ(0.50)─╭●──RZ(0.50)─┤
            1: ───────────╰X───────────┤
            Gate Count: {CNOT: 1, RZ: 2}

            Decomposition 1 (name: general_decomp)
            0: ──RX(0.50)─╭●────╭●──RX(0.50)─┤
            1: ───────────╰Z──H─╰Z───────────┤
            Gate Count: {CZ: 2, Hadamard: 1, RX: 2}

            Decomposition 2 (name: with-aux)
            Not applicable (provided operator instance does not meet all conditions for this rule).
""").strip()

        # pylint: disable-next=protected-access
        assert result._repr_markdown_() == dedent("""
            #### Decomposition 0 (name: simple)

            ```
            0: ──RZ(0.50)─╭●──RZ(0.50)─┤
            1: ───────────╰X───────────┤
            ```
            <details><summary>Gate Counts and Wire Allocations</summary>

            | Gate | Count |
            | :--- | :--- |
            | CNOT | 1 |
            | RZ | 2 |
            </details>

            ---

            #### Decomposition 1 (name: general_decomp)

            ```
            0: ──RX(0.50)─╭●────╭●──RX(0.50)─┤
            1: ───────────╰Z──H─╰Z───────────┤
            ```
            <details><summary>Gate Counts and Wire Allocations</summary>

            | Gate | Count |
            | :--- | :--- |
            | CZ | 2 |
            | Hadamard | 1 |
            | RX | 2 |
            </details>

            ---

            #### Decomposition 2 (name: with-aux)

            _Not applicable (provided operator instance does not meet all conditions for this rule)._
""").strip()

        assert repr(result) == str(result)

        result = qp.inspect_decomps(CustomParametrizedOp(0.5, wires=[0, 1, 2, 3, 4]))
        assert str(result) == dedent("""
            Decomposition 0 (name: simple)
            Not applicable (provided operator instance does not meet all conditions for this rule).

            Decomposition 1 (name: general_decomp)
            0: ──RX(0.50)─╭●──────────────────────╭●──RX(0.50)─┤
            1: ───────────╰Z─╭●────────────────╭●─╰Z───────────┤
            2: ──────────────╰Z─╭●──────────╭●─╰Z──────────────┤
            3: ─────────────────╰Z─╭●────╭●─╰Z─────────────────┤
            4: ────────────────────╰Z──H─╰Z────────────────────┤
            Gate Count: {CZ: 8, Hadamard: 1, RX: 2}

            Decomposition 2 (name: with-aux)
            0: ───────╭●────╭Z─╭●──────────────────────╭●─╭Z────╭●────┤
            1: ───────│─────│──├●─╭●────────────────╭●─├●─│─────│─────┤
            2: ───────│─────│──╰X─├●───╭●────────╭●─├●─╰X─│─────│─────┤
            3: ───────│─────│─────╰X───├●────────├●─╰X────│─────│─────┤
            4: ───────│─────│──────────╰X────────╰X───────│─────│─────┤
                 |0>├─╰Z─╭●─│───────────RX(0.50)──────────│──╭●─╰Z──┤
                 |0>├────╰Z─╰●──H──┤↗├──║─────────────────╰●─╰Z─────┤
                                    ╚═══╝
            Estimated Gate Count: {CZ: 6, Hadamard: 1, MidMeasure: 1, RX: 1, Toffoli: 8}
            Actual Gate Count: {CZ: 6, Hadamard: 1, MidMeasure: 1, RX: 1, Toffoli: 6}
            Wire Allocations: {'zero': 2}
""").strip()

        # pylint: disable-next=protected-access
        assert result._repr_markdown_() == dedent("""
            #### Decomposition 0 (name: simple)

            _Not applicable (provided operator instance does not meet all conditions for this rule)._

            ---

            #### Decomposition 1 (name: general_decomp)

            ```
            0: ──RX(0.50)─╭●──────────────────────╭●──RX(0.50)─┤
            1: ───────────╰Z─╭●────────────────╭●─╰Z───────────┤
            2: ──────────────╰Z─╭●──────────╭●─╰Z──────────────┤
            3: ─────────────────╰Z─╭●────╭●─╰Z─────────────────┤
            4: ────────────────────╰Z──H─╰Z────────────────────┤
            ```
            <details><summary>Gate Counts and Wire Allocations</summary>

            | Gate | Count |
            | :--- | :--- |
            | CZ | 8 |
            | Hadamard | 1 |
            | RX | 2 |
            </details>

            ---

            #### Decomposition 2 (name: with-aux)

            ```
            0: ───────╭●────╭Z─╭●──────────────────────╭●─╭Z────╭●────┤
            1: ───────│─────│──├●─╭●────────────────╭●─├●─│─────│─────┤
            2: ───────│─────│──╰X─├●───╭●────────╭●─├●─╰X─│─────│─────┤
            3: ───────│─────│─────╰X───├●────────├●─╰X────│─────│─────┤
            4: ───────│─────│──────────╰X────────╰X───────│─────│─────┤
                 |0>├─╰Z─╭●─│───────────RX(0.50)──────────│──╭●─╰Z──┤
                 |0>├────╰Z─╰●──H──┤↗├──║─────────────────╰●─╰Z─────┤
                                    ╚═══╝
            ```
            <details><summary>Gate Counts and Wire Allocations</summary>

            | Gate | Estimated | Actual |
            | :--- | :--- | :--- |
            | CZ | 6 | 6 |
            | Hadamard | 1 | 1 |
            | MidMeasure | 1 | 1 |
            | RX | 1 | 1 |
            | Toffoli | 8 | 6 |

            | Wire Type | Num Allocated |
            | :--- | :--- |
            | zero | 2 |
            </details>
""").strip()

    def test_exclude_not_applicable(self):
        """Tests that not-applicable rules can be excluded."""

        result = qp.inspect_decomps(
            CustomParametrizedOp(0.5, wires=[0, 1]), show_not_applicable=False
        )
        assert str(result) == dedent("""
            Decomposition 0 (name: simple)
            0: ──RZ(0.50)─╭●──RZ(0.50)─┤
            1: ───────────╰X───────────┤
            Gate Count: {CNOT: 1, RZ: 2}

            Decomposition 1 (name: general_decomp)
            0: ──RX(0.50)─╭●────╭●──RX(0.50)─┤
            1: ───────────╰Z──H─╰Z───────────┤
            Gate Count: {CZ: 2, Hadamard: 1, RX: 2}
""").strip()

        result = qp.inspect_decomps(
            CustomParametrizedOp(0.5, wires=[0, 1, 2, 3, 4]), show_not_applicable=False
        )
        assert str(result) == dedent("""
            Decomposition 1 (name: general_decomp)
            0: ──RX(0.50)─╭●──────────────────────╭●──RX(0.50)─┤
            1: ───────────╰Z─╭●────────────────╭●─╰Z───────────┤
            2: ──────────────╰Z─╭●──────────╭●─╰Z──────────────┤
            3: ─────────────────╰Z─╭●────╭●─╰Z─────────────────┤
            4: ────────────────────╰Z──H─╰Z────────────────────┤
            Gate Count: {CZ: 8, Hadamard: 1, RX: 2}

            Decomposition 2 (name: with-aux)
            0: ───────╭●────╭Z─╭●──────────────────────╭●─╭Z────╭●────┤
            1: ───────│─────│──├●─╭●────────────────╭●─├●─│─────│─────┤
            2: ───────│─────│──╰X─├●───╭●────────╭●─├●─╰X─│─────│─────┤
            3: ───────│─────│─────╰X───├●────────├●─╰X────│─────│─────┤
            4: ───────│─────│──────────╰X────────╰X───────│─────│─────┤
                 |0>├─╰Z─╭●─│───────────RX(0.50)──────────│──╭●─╰Z──┤
                 |0>├────╰Z─╰●──H──┤↗├──║─────────────────╰●─╰Z─────┤
                                    ╚═══╝
            Estimated Gate Count: {CZ: 6, Hadamard: 1, MidMeasure: 1, RX: 1, Toffoli: 8}
            Actual Gate Count: {CZ: 6, Hadamard: 1, MidMeasure: 1, RX: 1, Toffoli: 6}
            Wire Allocations: {'zero': 2}
""").strip()

    def test_num_work_wires(self):
        """Tests that num_work_wires work."""

        result = qp.inspect_decomps(
            CustomParametrizedOp(0.5, wires=[0, 1, 2, 3, 4]), num_work_wires=1
        )
        assert str(result) == dedent("""
            Decomposition 0 (name: simple)
            Not applicable (provided operator instance does not meet all conditions for this rule).

            Decomposition 1 (name: general_decomp)
            0: ──RX(0.50)─╭●──────────────────────╭●──RX(0.50)─┤
            1: ───────────╰Z─╭●────────────────╭●─╰Z───────────┤
            2: ──────────────╰Z─╭●──────────╭●─╰Z──────────────┤
            3: ─────────────────╰Z─╭●────╭●─╰Z─────────────────┤
            4: ────────────────────╰Z──H─╰Z────────────────────┤
            Gate Count: {CZ: 8, Hadamard: 1, RX: 2}

            Decomposition 2 (name: with-aux)
            Insufficient work wires: requires 2 but only 1 available.
""").strip()

        # pylint: disable-next=protected-access
        assert result._repr_markdown_() == dedent("""
            #### Decomposition 0 (name: simple)

            _Not applicable (provided operator instance does not meet all conditions for this rule)._

            ---

            #### Decomposition 1 (name: general_decomp)

            ```
            0: ──RX(0.50)─╭●──────────────────────╭●──RX(0.50)─┤
            1: ───────────╰Z─╭●────────────────╭●─╰Z───────────┤
            2: ──────────────╰Z─╭●──────────╭●─╰Z──────────────┤
            3: ─────────────────╰Z─╭●────╭●─╰Z─────────────────┤
            4: ────────────────────╰Z──H─╰Z────────────────────┤
            ```
            <details><summary>Gate Counts and Wire Allocations</summary>

            | Gate | Count |
            | :--- | :--- |
            | CZ | 8 |
            | Hadamard | 1 |
            | RX | 2 |
            </details>

            ---

            #### Decomposition 2 (name: with-aux)

            _Insufficient work wires: requires 2 but only 1 available._
""").strip()

        result = qp.inspect_decomps(
            CustomParametrizedOp(0.5, wires=[0, 1, 2, 3, 4]),
            num_work_wires=1,
            show_not_applicable=False,
        )
        assert str(result) == dedent("""
            Decomposition 1 (name: general_decomp)
            0: ──RX(0.50)─╭●──────────────────────╭●──RX(0.50)─┤
            1: ───────────╰Z─╭●────────────────╭●─╰Z───────────┤
            2: ──────────────╰Z─╭●──────────╭●─╰Z──────────────┤
            3: ─────────────────╰Z─╭●────╭●─╰Z─────────────────┤
            4: ────────────────────╰Z──H─╰Z────────────────────┤
            Gate Count: {CZ: 8, Hadamard: 1, RX: 2}
""").strip()

    def test_show_no_decomps(self):
        """Tests when no rules are available."""

        result = qp.inspect_decomps(CustomOp(0.5, wires=[0, 1]))
        assert str(result) == "No available decomposition rules."
        # pylint: disable-next=protected-access
        assert result._repr_markdown_() == "No available decomposition rules."

        @qp.register_condition(lambda **_: False)
        @qp.register_resources({}, name="invalid_rule")
        def invalid_rule(*_, **__):
            raise NotImplementedError

        qp.add_decomps(CustomOp, invalid_rule)
        result = qp.inspect_decomps(CustomOp(0.5, wires=[0, 1]), show_not_applicable=False)

        assert (
            str(result) == "No applicable decomposition rules (non-applicable rules are excluded)."
        )
        assert (
            result._repr_markdown_()  # pylint: disable=protected-access
            == "No applicable decomposition rules (non-applicable rules are excluded)."
        )

    def test_show_decomp_by_name(self):
        """Tests inspecting a particular decomp by name."""

        result = qp.inspect_decomps(CustomParametrizedOp(0.5, wires=[0, 1]), "simple")
        assert str(result) == dedent("""
            Decomposition 0 (name: simple)
            0: ──RZ(0.50)─╭●──RZ(0.50)─┤
            1: ───────────╰X───────────┤
            Gate Count: {CNOT: 1, RZ: 2}
""").strip()

    def test_show_decomp_with_rule(self):
        """Tests inspecting a particular decomposition rule."""

        rule = qp.list_decomps(CustomParametrizedOp)["general_decomp"]
        result = qp.inspect_decomps(CustomParametrizedOp(0.5, wires=[0, 1, 2, 3, 4]), rule)
        assert str(result) == dedent("""
            Decomposition 0 (name: general_decomp)
            0: ──RX(0.50)─╭●──────────────────────╭●──RX(0.50)─┤
            1: ───────────╰Z─╭●────────────────╭●─╰Z───────────┤
            2: ──────────────╰Z─╭●──────────╭●─╰Z──────────────┤
            3: ─────────────────╰Z─╭●────╭●─╰Z─────────────────┤
            4: ────────────────────╰Z──H─╰Z────────────────────┤
            Gate Count: {CZ: 8, Hadamard: 1, RX: 2}
""").strip()

    def test_show_multiple_decomps(self):
        """Tests showing multiple decomposition rules."""

        rule = qp.list_decomps(CustomParametrizedOp)["general_decomp"]
        result = qp.inspect_decomps(
            CustomParametrizedOp(0.5, wires=[0, 1, 2, 3, 4]), rule, "with-aux"
        )
        assert str(result) == dedent("""
            Decomposition 0 (name: general_decomp)
            0: ──RX(0.50)─╭●──────────────────────╭●──RX(0.50)─┤
            1: ───────────╰Z─╭●────────────────╭●─╰Z───────────┤
            2: ──────────────╰Z─╭●──────────╭●─╰Z──────────────┤
            3: ─────────────────╰Z─╭●────╭●─╰Z─────────────────┤
            4: ────────────────────╰Z──H─╰Z────────────────────┤
            Gate Count: {CZ: 8, Hadamard: 1, RX: 2}

            Decomposition 1 (name: with-aux)
            0: ───────╭●────╭Z─╭●──────────────────────╭●─╭Z────╭●────┤
            1: ───────│─────│──├●─╭●────────────────╭●─├●─│─────│─────┤
            2: ───────│─────│──╰X─├●───╭●────────╭●─├●─╰X─│─────│─────┤
            3: ───────│─────│─────╰X───├●────────├●─╰X────│─────│─────┤
            4: ───────│─────│──────────╰X────────╰X───────│─────│─────┤
                 |0>├─╰Z─╭●─│───────────RX(0.50)──────────│──╭●─╰Z──┤
                 |0>├────╰Z─╰●──H──┤↗├──║─────────────────╰●─╰Z─────┤
                                    ╚═══╝
            Estimated Gate Count: {CZ: 6, Hadamard: 1, MidMeasure: 1, RX: 1, Toffoli: 8}
            Actual Gate Count: {CZ: 6, Hadamard: 1, MidMeasure: 1, RX: 1, Toffoli: 6}
            Wire Allocations: {'zero': 2}
""").strip()

    def test_type_error(self):
        """Tests that an informative error is raised when operator type is provided."""

        with pytest.raises(TypeError, match="concrete operator instance as its first argument"):
            qp.inspect_decomps(CustomParametrizedOp)


@pytest.mark.usefixtures("enable_and_disable_capture")
class TestChangeOpBasisResources:
    """Test that resource dependencies retain the composites emitted by decomposition rules."""

    @pytest.mark.parametrize("kind", ["product", "legacy", "nested", "symbolic", "nested_product"])
    def test_compute_resources_preserves_composite(self, kind):
        """Tests that nested and wrapped basis changes are kept as graph dependencies
        in both capture modes."""
        x_rep, y_rep, z_rep, h_rep = (abstractify(op) for op in (qp.X, qp.Y, qp.Z, qp.H))
        inner = ChangeOpBasis2(x_rep, y_rep, x_rep)
        if kind == "product":
            composite = ChangeOpBasis2(Prod2((x_rep, y_rep)), h_rep)
        elif kind == "legacy":
            product = qp.resource_rep(qp.ops.Prod, resources={x_rep: 2})
            composite = _change_op_basis_abstract(product, y_rep, x_rep)
        elif kind == "nested":
            composite = ChangeOpBasis2(z_rep, inner, z_rep)
        elif kind == "symbolic":
            composite = qp.adjoint(
                qp.ctrl(inner, control=Wire[1], control_values=Bool[1], work_wires=Wire[0])
            )
        else:
            product = qp.prod(x_rep, inner)
            composite = ChangeOpBasis2(product, h_rep, product)

        @register_resources({composite: 2, z_rep: 3})
        def rule(wires):
            raise NotImplementedError

        assert rule.compute_resources().gate_counts == {composite: 2, z_rep: 3}

    def test_nested_change_op_basis_rule_is_valid(self):
        """Tests that a rule with nested COBs in both its body and its resources is valid."""

        def resources(**_):
            inner_cob = _change_op_basis_abstract(qp.H, qp.Z(Wire[1]), qp.H)
            return {_change_op_basis_abstract(qp.X, inner_cob, qp.X): 1}

        @register_resources(resources, name="rule")
        def rule(wires, **_):
            inner = qp.change_op_basis(qp.H(wires), qp.Z(wires), qp.H(wires))
            qp.change_op_basis(qp.X(wires), inner, qp.X(wires))

        assert_valid_decomp_rule(qp.X(0), rule)
