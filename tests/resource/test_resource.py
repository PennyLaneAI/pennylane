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
Test base Resource class and its associated methods
"""

# pylint: disable=protected-access

import dataclasses
import textwrap
from dataclasses import FrozenInstanceError

import pytest

import pennylane2 as qp
from pennylane2.core.qscript import QuantumScript
from pennylane2.core.shots import Shots
from pennylane2.ops import MeasurementValue
from pennylane2.resource.expression import Expression
from pennylane2.resource.extension import _RESOURCE_EXTENSIONS, weighted_sum
from pennylane2.resource.resource import (
    CircuitSpecs,
    PBCSpecsResources,
    Resources,
    SpecsResources,
    _circuit_depth,
    _collect_vars,
    _count_to_str,
    _flatten_dict,
    _subs_pytree,
    num_to_letters,
    resources_from_tape,
)
from pennylane2.wires import Wires


@pytest.mark.parametrize("compute_depth", (True, False))
def test_specs_compute_depth(compute_depth):
    """Test that depth is skipped with `resources_from_tape`."""

    ops = [
        qp.RX(0.432, wires=0),
        qp.Rot(0.543, 0, 0.23, wires=0),
        qp.CNOT(wires=[0, 13]),
        qp.RX(0.133, wires=4),
    ]
    obs = [qp.expval(qp.PauliX(wires=13)), qp.probs(wires=[0, 13])]

    tape = QuantumScript(ops=ops, measurements=obs)
    resources = resources_from_tape(tape, compute_depth=compute_depth)

    assert resources.depth == (3 if compute_depth else None)


def _classical_dependency():
    mcm = qp.ops.MidMeasure(0)
    return [qp.Hadamard(0), qp.X(0), mcm, qp.ops.Conditional(MeasurementValue([mcm]), qp.X(1))]


@pytest.mark.parametrize(
    "ops, depth",
    [
        ([], 0),
        ([qp.X(0), qp.X(1), qp.X(2)], 1),
        ([qp.X(0), qp.CNOT([0, 1]), qp.X(2), qp.CNOT([1, 2])], 3),
        ([qp.X(0), qp.X(0), qp.X(1)], 2),
        # Cross-wire classical control contributes to the longest path.
        (_classical_dependency(), 4),
        # A wireless operation connects the preceding and succeeding wire chains.
        ([qp.X(0), qp.X(0), qp.GlobalPhase(0.2), qp.X(1)], 4),
    ],
)
def test_circuit_depth(ops, depth):
    """The depth is the longest chain of operations connected through shared wires or
    mid-circuit measurement results."""
    assert _circuit_depth(ops, Wires([0, 1, 2])) == depth


class TestBaseResources:
    """Test the methods and attributes of the base Resources class"""

    @pytest.fixture
    def example_base_resources(self):
        return Resources(counts={"Hadamard": 2, "CNOT": 1})

    @pytest.fixture
    def example_base_resources_extra(self):
        return Resources(counts={"Hadamard": 2, "CNOT": 1}, extra={"n": 10})

    @pytest.fixture
    def example_base_resources_symbolic(self):
        return Resources(counts={"Hadamard": Expression({("x",): 1}), "CNOT": 1}, extra={"n": 10})

    def test_str(self, example_base_resources):
        """Test the string representation of a Resources instance."""

        r = example_base_resources

        expected = textwrap.dedent("""\
            counts:
            - Hadamard: 2
            - CNOT: 1
        """).strip()

        assert str(r) == expected
        assert r.to_pretty_str() == expected
        expected_indented = textwrap.indent(expected, " " * 4)
        assert r.to_pretty_str(preindent=4) == expected_indented

    def test_str_extra(self, example_base_resources_extra):
        """Test the string representation of a Resources instance with extra fields."""

        r = example_base_resources_extra

        expected = textwrap.dedent("""\
            counts:
            - Hadamard: 2
            - CNOT: 1
            Extra fields:
            - n: 10
        """).strip()

        assert str(r) == expected
        assert r.to_pretty_str() == expected
        expected_indented = textwrap.indent(expected, " " * 4)
        assert r.to_pretty_str(preindent=4) == expected_indented

    def test_str_symbolic(self, example_base_resources_symbolic):
        """Test the string representation of a symbolic Resources instance."""

        r = example_base_resources_symbolic

        expected = textwrap.dedent("""\
            Symbolic variables: x
            counts:
            - Hadamard: x
            - CNOT: 1
            Extra fields:
            - n: 10
        """).strip()

        assert str(r) == expected
        assert r.to_pretty_str() == expected
        expected_indented = textwrap.indent(expected, " " * 4)
        assert r.to_pretty_str(preindent=4) == expected_indented

    def test_str_multi_symbolic(self, example_base_resources_symbolic):
        """Test the string representation of a symbolic Resources instance."""

        r = example_base_resources_symbolic

        r = dataclasses.replace(r, counts={**r.counts, "PauliX": Expression({("y",): 1})})

        expected = textwrap.dedent("""\
            Symbolic variables: x, y
            counts:
            - Hadamard: x
            - CNOT: 1
            - PauliX: y
            Extra fields:
            - n: 10
        """).strip()

        assert str(r) == expected
        assert r.to_pretty_str() == expected
        expected_indented = textwrap.indent(expected, " " * 4)
        assert r.to_pretty_str(preindent=4) == expected_indented

    def test_markdown(self, example_base_resources):
        """Test the markdown representation of a Resources instance."""

        r = example_base_resources

        expected = textwrap.dedent("""\
            | **Metric** | **Value** |
            | :--- | ---: |
            | **counts** | |
            | Hadamard | 2 |
            | CNOT | 1 |
        """).strip()

        assert r._repr_markdown_() == expected

    def test_markdown_extra(self, example_base_resources_extra):
        """Test the markdown representation of a Resources instance with extra fields."""

        r = example_base_resources_extra

        expected = textwrap.dedent("""\
            | **Metric** | **Value** |
            | :--- | ---: |
            | **counts** | |
            | Hadamard | 2 |
            | CNOT | 1 |
            | **Extra Fields** | |
            | n | 10 |
        """).strip()

        assert r._repr_markdown_() == expected

    def test_markdown_symbolic(self, example_base_resources_symbolic):
        """Test the markdown representation of a symbolic Resources instance."""

        r = example_base_resources_symbolic

        expected = textwrap.dedent("""\
            | **Metric** | **Value** |
            | :--- | ---: |
            | **counts** | |
            | Hadamard | x |
            | CNOT | 1 |
            | **Extra Fields** | |
            | n | 10 |
        """).strip()

        assert r._repr_markdown_() == expected

    def test_subs(self, example_base_resources_symbolic):
        """Test that the subs method correctly substitutes values for variables."""

        r = example_base_resources_symbolic

        new_r = r.subs({"x": 3})
        assert new_r.counts == {"Hadamard": 3, "CNOT": 1}
        assert new_r.vars == set()

    def test_subs_doesnt_mutate(self, example_base_resources_symbolic):
        """Test that the subs method doesn't mutate the incoming dictionary."""

        r = example_base_resources_symbolic

        input = {}
        _ = r.subs(input, x=3)
        # NOTE: input shouldn't be mutated
        assert input == {}

    def test_invalid_subs(self, example_base_resources_symbolic):
        """Test that the subs method raises a ValueError when substituting a variable not present in the expression."""
        r = example_base_resources_symbolic

        # Substituting a variable that doesn't exist should raise
        with pytest.raises(
            ValueError,
            match="Substitutions contain variables {'y'} which are not in the expression's variables",
        ):
            r.subs({"y": 5})


class TestBaseResourcesExtension:
    """Test the methods and attributes of the base Resources class correctly handle
    extensions automatically"""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class DummyResources(Resources):
        """Dummy class to test automatic subclass field handling"""

        # pylint: disable-next=disallowed-name
        foo: int = dataclasses.field(default=5, metadata={"display_name": "My field"})
        bar: dict = dataclasses.field(  # pylint: disable=disallowed-name
            default_factory=lambda: {"a": 1, "b": 2}, metadata={"display_name": "My dict field"}
        )

    @pytest.fixture
    def example_dummy_resources(self):
        return self.DummyResources(counts={"Hadamard": 2, "CNOT": 1}, extra={"n": 10}, foo=12)

    @pytest.fixture
    def example_dummy_resources_symbolic(self):
        return self.DummyResources(
            counts={"Hadamard": Expression({("x",): 1}), "CNOT": 1},
            extra={"n": 10},
            foo=Expression({("x",): 2}),
            bar={"a": Expression({("y",): 1}), "b": 2},
        )

    def test_str(self, example_dummy_resources):
        """Test the string representation of a Resources instance."""

        r = example_dummy_resources

        expected = textwrap.dedent("""\
            counts:
            - Hadamard: 2
            - CNOT: 1
            My field: 12
            My dict field:
            - a: 1
            - b: 2
            Extra fields:
            - n: 10
        """).strip()

        assert str(r) == expected
        assert r.to_pretty_str() == expected
        expected_indented = textwrap.indent(expected, " " * 4)
        assert r.to_pretty_str(preindent=4) == expected_indented

    def test_str_empty(self):
        """Test the string representation of a Resources instance with empty fields."""
        r = Resources(counts={})

        expected = textwrap.dedent("""\
            counts:
            - None present.
        """).strip()

        assert str(r) == expected

    def test_str_symbolic(self, example_dummy_resources_symbolic):
        """Test the string representation of a symbolic Resources instance."""

        r = example_dummy_resources_symbolic

        expected = textwrap.dedent("""\
            Symbolic variables: x, y
            counts:
            - Hadamard: x
            - CNOT: 1
            My field: 2*x
            My dict field:
            - a: y
            - b: 2
            Extra fields:
            - n: 10
        """).strip()

        assert str(r) == expected
        assert r.to_pretty_str() == expected
        expected_indented = textwrap.indent(expected, " " * 4)
        assert r.to_pretty_str(preindent=4) == expected_indented

    def test_str_multi_symbolic(self, example_dummy_resources_symbolic):
        """Test the string representation of a symbolic Resources instance."""

        r = example_dummy_resources_symbolic

        r = dataclasses.replace(r, foo=Expression({("y",): 1}))

        expected = textwrap.dedent("""\
            Symbolic variables: x, y
            counts:
            - Hadamard: x
            - CNOT: 1
            My field: y
            My dict field:
            - a: y
            - b: 2
            Extra fields:
            - n: 10
        """).strip()

        assert str(r) == expected
        assert r.to_pretty_str() == expected
        expected_indented = textwrap.indent(expected, " " * 4)
        assert r.to_pretty_str(preindent=4) == expected_indented

    def test_markdown(self, example_dummy_resources):
        """Test the markdown representation of a Resources instance."""

        r = example_dummy_resources

        expected = textwrap.dedent("""\
            | **Metric** | **Value** |
            | :--- | ---: |
            | **counts** | |
            | Hadamard | 2 |
            | CNOT | 1 |
            | **My field** | 12 |
            | **My dict field** | |
            | a | 1 |
            | b | 2 |
            | **Extra Fields** | |
            | n | 10 |
        """).strip()

        assert r._repr_markdown_() == expected

    def test_markdown_empty(self):
        """Test the string representation of a Resources instance with empty fields."""
        r = Resources(counts={})

        expected = textwrap.dedent("""\
            | **Metric** | **Value** |
            | :--- | ---: |
            | **counts** | |
            | *None present* | |
        """).strip()

        assert r._repr_markdown_() == expected

    def test_markdown_symbolic(self, example_dummy_resources_symbolic):
        """Test the markdown representation of a symbolic Resources instance."""

        r = example_dummy_resources_symbolic

        expected = textwrap.dedent("""\
            | **Metric** | **Value** |
            | :--- | ---: |
            | **counts** | |
            | Hadamard | x |
            | CNOT | 1 |
            | **My field** | 2*x |
            | **My dict field** | |
            | a | y |
            | b | 2 |
            | **Extra Fields** | |
            | n | 10 |
        """).strip()

        assert r._repr_markdown_() == expected

    def test_subs(self, example_dummy_resources_symbolic):
        """Test that the subs method correctly substitutes values for variables."""

        r = example_dummy_resources_symbolic

        new_r = r.subs({"x": 3, "y": 2})
        assert new_r.counts == {"Hadamard": 3, "CNOT": 1}
        assert new_r.foo == 6
        assert new_r.bar == {"a": 2, "b": 2}
        assert new_r.vars == set()


class TestNestedDictHelpers:
    """Test the recursion helpers used to display and substitute nested dictionaries."""

    def test_flatten_dict_flat(self):
        """A flat dictionary should be returned essentially unchanged."""
        assert _flatten_dict({"a": 1, "b": 2}) == {"a": 1, "b": 2}

    def test_flatten_dict_nested(self):
        """Nested dictionaries should be collapsed into dotted keys."""
        assert _flatten_dict({"a": 1, "b": {"c": 2, "d": {"e": 3}}}) == {
            "a": 1,
            "b.c": 2,
            "b.d.e": 3,
        }

    def test_flatten_dict_arbitrary_depth(self):
        """Flattening should recurse to arbitrary depth."""
        data = {"a": {"b": {"c": {"d": {"e": 5}}}}}
        assert _flatten_dict(data) == {"a.b.c.d.e": 5}

    def test_flatten_dict_custom_separator(self):
        """A custom separator should be respected."""
        assert _flatten_dict({"a": {"b": 1}}, sep="/") == {"a/b": 1}

    def test_flatten_dict_empty_nested(self):
        """Empty nested dictionaries contribute no keys."""
        assert _flatten_dict({"a": 1, "empty": {}}) == {"a": 1}

    def test_flatten_dict_preserves_non_dict_values(self):
        """Non-dict values (including Expressions) should be preserved as-is."""
        expr = Expression({("x",): 1})
        flat = _flatten_dict({"a": expr, "b": {"c": "str"}})
        assert flat == {"a": expr, "b.c": "str"}
        assert flat["a"] is expr

    def test_collect_vars_flat(self):
        """Variables should be collected from top-level Expression values."""
        data = {"a": Expression({("x",): 1}), "b": 2}
        assert set(_collect_vars(data)) == {"x"}

    def test_collect_vars_nested(self):
        """Variables should be collected from Expressions at arbitrary depth."""
        data = {
            "a": Expression({("x",): 1}),
            "b": {"c": Expression({("y",): 1}), "d": {"e": Expression({("z",): 1})}},
        }
        assert set(_collect_vars(data)) == {"x", "y", "z"}

    def test_collect_vars_none(self):
        """A dictionary without Expressions should yield an empty set."""
        assert set(_collect_vars({"a": 1, "b": {"c": 2}})) == set()

    def test_collect_vars_scalar_expression(self):
        """A bare Expression (not in a container) should have its variables collected."""
        assert set(_collect_vars(Expression({("x",): 1}))) == {"x"}

    def test_collect_vars_through_lists_and_tuples(self):
        """Using pytrees, variables should also be found inside lists and tuples."""
        data = {
            "a": [Expression({("x",): 1}), 2],
            "b": (3, {"c": Expression({("y",): 1})}),
        }
        assert set(_collect_vars(data)) == {"x", "y"}

    def test_subs_pytree_flat(self):
        """Substitution should apply to top-level Expression values."""
        data = {"a": Expression({("x",): 2}), "b": 3}
        assert _subs_pytree(data, {"x": 5}) == {"a": 10, "b": 3}

    def test_subs_pytree_nested(self):
        """Substitution should recurse into nested dictionaries and preserve structure."""
        data = {"a": Expression({("x",): 1}), "b": {"c": Expression({("x",): 2})}}
        assert _subs_pytree(data, {"x": 3}) == {"a": 3, "b": {"c": 6}}

    def test_subs_pytree_preserves_non_expression(self):
        """Non-Expression values should be left untouched by substitution."""
        data = {"a": 1, "b": {"c": "unchanged"}}
        assert _subs_pytree(data, {"x": 3}) == {"a": 1, "b": {"c": "unchanged"}}

    def test_subs_pytree_scalar_expression(self):
        """A bare Expression (not in a container) should be substituted."""
        assert _subs_pytree(Expression({("x",): 2}), {"x": 4}) == 8

    def test_subs_pytree_through_lists_and_tuples(self):
        """Using pytrees, substitution should also reach into lists and tuples, preserving type."""
        data = {
            "a": [Expression({("x",): 1}), 2],
            "b": (3, {"c": Expression({("x",): 2})}),
        }
        result = _subs_pytree(data, {"x": 5})
        assert result == {"a": [5, 2], "b": (3, {"c": 10})}
        assert isinstance(result["a"], list)
        assert isinstance(result["b"], tuple)


class TestNestedDictResources:
    """Test that the base Resources class displays and substitutes nested dictionaries."""

    @pytest.fixture
    def example_nested_resources(self):
        return Resources(
            counts={"Hadamard": 2, "Controlled": {"CNOT": 1, "CY": 3}},
            extra={"n": 10, "meta": {"depth": {"a": 4}}},
        )

    @pytest.fixture
    def example_nested_resources_symbolic(self):
        return Resources(
            counts={
                "Hadamard": Expression({("x",): 1}),
                "Controlled": {"CNOT": Expression({("y",): 2}), "CY": 3},
            },
        )

    def test_str_nested(self, example_nested_resources):
        """Nested dictionaries should be flattened into dotted keys in the pretty string."""
        r = example_nested_resources

        expected = textwrap.dedent("""\
            counts:
            - Hadamard: 2
            - Controlled.CNOT: 1
            - Controlled.CY: 3
            Extra fields:
            - n: 10
            - meta.depth.a: 4
        """).strip()

        assert str(r) == expected
        assert r.to_pretty_str() == expected

    def test_markdown_nested(self, example_nested_resources):
        """Nested dictionaries should be flattened into dotted keys in the markdown table."""
        r = example_nested_resources

        expected = textwrap.dedent("""\
            | **Metric** | **Value** |
            | :--- | ---: |
            | **counts** | |
            | Hadamard | 2 |
            | Controlled.CNOT | 1 |
            | Controlled.CY | 3 |
            | **Extra Fields** | |
            | n | 10 |
            | meta.depth.a | 4 |
        """).strip()

        assert r._repr_markdown_() == expected

    def test_vars_collected_from_nested(self, example_nested_resources_symbolic):
        """Symbolic variables should be collected from Expressions at any depth."""
        r = example_nested_resources_symbolic
        assert r.vars == {"x", "y"}
        assert r.is_symbolic

    def test_subs_nested(self, example_nested_resources_symbolic):
        """Substitution should reach Expressions inside nested dictionaries."""
        r = example_nested_resources_symbolic
        new_r = r.subs({"x": 5, "y": 2})

        # The nested structure is preserved, but Expressions are resolved to concrete values
        assert new_r.counts == {"Hadamard": 5, "Controlled": {"CNOT": 4, "CY": 3}}
        assert new_r.vars == set()

    def test_subs_partial_nested(self):
        """Partial substitution should leave other nested variables symbolic."""
        r = Resources(
            counts={"grouped": {"a": Expression({("x",): 1}), "b": Expression({("y",): 1})}},
        )
        new_r = r.subs({"x": 3})
        assert new_r.counts["grouped"]["a"] == 3
        assert new_r.counts["grouped"]["b"] == Expression({("y",): 1})
        assert new_r.vars == {"y"}

    def test_deeply_nested_vars_and_subs(self):
        """Variables buried several levels deep should be collected and substituted."""
        r = Resources(counts={"a": {"b": {"c": Expression({("z",): 2})}}})
        assert r.vars == {"z"}

        new_r = r.subs({"z": 4})
        assert new_r.counts == {"a": {"b": {"c": 8}}}

    def test_invalid_subs_nested(self):
        """Substituting a variable absent from a nested dict should still raise."""
        r = Resources(counts={"grouped": {"a": Expression({("x",): 1})}})
        with pytest.raises(
            ValueError,
            match="Substitutions contain variables {'w'} which are not in the expression's variables",
        ):
            r.subs({"w": 1})


class TestNestedDictSpecsResources:
    """Test that SpecsResources displays and totals nested operation/measurement dictionaries."""

    @pytest.fixture
    def example_nested_specs(self):
        return SpecsResources(
            counts={"Hadamard": 1, "Controlled": {"CNOT": 2, "CY": 3}},
            measurement_processes={"grouped": {"expval(PauliZ)": 1}},
            num_wires=2,
            circuit_depth=2,
        )

    def test_total_counts_nested_leaves(self, example_nested_specs):
        """The total should sum the leaf values of nested operation dictionaries."""
        assert example_nested_specs.total_quantum_operations == 6

    def test_str_nested(self, example_nested_specs):
        """Nested operations and measurements should be flattened in the pretty string."""
        s = example_nested_specs

        expected = textwrap.dedent("""\
            Quantum operations:
            - Total: 6
              - Hadamard: 1
              - Controlled.CNOT: 2
              - Controlled.CY: 3
            Measurement processes:
            - grouped.expval(PauliZ): 1
            Total wires: 2
            Circuit Depth: 2""")

        assert str(s) == expected

    def test_markdown_nested(self, example_nested_specs):
        """Nested operations and measurements should be flattened in the markdown table."""
        s = example_nested_specs

        expected = textwrap.dedent("""\
            | **Metric** | **Value** |
            | :--- | ---: |
            | **Quantum operations:** | |
            | *Total* | 6 |
            | Hadamard | 1 |
            | Controlled.CNOT | 2 |
            | Controlled.CY | 3 |
            | **Measurement processes:** | |
            | grouped.expval(PauliZ) | 1 |
            | **Total wires** | 2 |
            | **Circuit depth** | 2 |""")

        assert s._repr_markdown_() == expected

    def test_symbolic_nested_subs(self):
        """Substitution should reach Expressions nested inside quantum operations."""
        s = SpecsResources(
            counts={"Hadamard": 1, "grouped": {"CNOT": Expression({("n",): 1})}},
            measurement_processes={},
            num_wires=Expression({("n",): 1}),
            circuit_depth=None,
        )
        assert s.vars == {"n"}

        subbed = s.subs({"n": 3})
        assert subbed.counts == {"Hadamard": 1, "grouped": {"CNOT": 3}}
        assert subbed.num_wires == 3
        assert subbed.total_quantum_operations == 4
        assert subbed.vars == set()


class TestNestedDictCircuitSpecs:
    """Test that CircuitSpecs tabular displays flatten nested operation dictionaries."""

    @pytest.fixture
    def example_nested_circuit_specs(self):
        return CircuitSpecs(
            device_name="default.qubit",
            num_device_wires=5,
            shots=Shots(1000),
            level={1: "l1", 2: "l2"},
            resources={
                1: SpecsResources(
                    counts={"Hadamard": 4, "Controlled": {"CNOT": 2, "CY": 1}},
                    measurement_processes={"expval(PauliX)": 1},
                    num_wires=2,
                    circuit_depth=2,
                ),
                2: SpecsResources(
                    counts={"Controlled": {"CNOT": 1}},
                    measurement_processes={"grouped": {"expval(PauliZ)": 1}},
                    num_wires=2,
                    circuit_depth=1,
                ),
            },
        )

    def test_tabular_str_nested(self, example_nested_circuit_specs):
        """Nested operations/measurements should appear as dotted rows in the tabular string."""
        r = example_nested_circuit_specs

        expected = textwrap.dedent("""\
            Device: default.qubit
            Device wires: 5
            Shots: Shots(total=1000)
            Levels:
            - 1: l1
            - 2: l2

            ↓Metric           Level→ |  1 |  2
            ----------------------------------
            Quantum operations:      |
            - Total                  |  7 |  1
              - Hadamard             |  4 |  0
              - Controlled.CNOT      |  2 |  1
              - Controlled.CY        |  1 |  0
            Measurement processes:   |
            - expval(PauliX)         |  1 |  0
            - grouped.expval(PauliZ) |  0 |  1
            Total wires              |  2 |  2
            Circuit depth            |  2 |  1""")

        assert str(r) == expected

    def test_tabular_markdown_nested(self, example_nested_circuit_specs):
        """Nested operations/measurements should appear as dotted rows in the markdown table."""
        r = example_nested_circuit_specs

        expected = textwrap.dedent("""\
            | ↓Metric / Level→ | 1 | 2 |
            | :--- | ---: | ---: |
            | **Quantum operations** |  |  |
            | *Total* | 7 | 1 |
            | Hadamard | 4 | 0 |
            | Controlled.CNOT | 2 | 1 |
            | Controlled.CY | 1 | 0 |
            | **Measurement processes** |  |  |
            | expval(PauliX) | 1 | 0 |
            | grouped.expval(PauliZ) | 0 | 1 |
            | **Total wires** | 2 | 2 |
            | **Circuit depth** | 2 | 1 |""")

        assert r._to_markdown_tabular() == expected


class TestSpecsResources:
    """Test the methods and attributes of the SpecsResource class"""

    @pytest.fixture
    def example_specs_resource(self):
        """Generate an example SpecsResources instance."""
        return SpecsResources(
            counts={"Hadamard": 2, "CNOT": 1},
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=2,
            circuit_depth=2,
        )

    def test_depth_autoassign(self):
        """Test that the SpecsResources class auto-assigns depth as None if not provided."""

        s = SpecsResources(
            counts={"Hadamard": 2, "CNOT": 1},
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=2,
        )

        assert s.depth is None

    def test_total_operations(self, example_specs_resource):
        """Test that the SpecsResources class handles `total_quantum_operations` as expected."""

        s = example_specs_resource

        assert s.total_quantum_operations == 3

    def test_immutable(self, example_specs_resource):
        """Test that SpecsResources is immutable."""

        s = example_specs_resource

        with pytest.raises(FrozenInstanceError, match="cannot assign to field"):
            s.counts = {}

        with pytest.raises(FrozenInstanceError, match="cannot assign to field"):
            s.measurement_processes = {}

        with pytest.raises(FrozenInstanceError, match="cannot assign to field"):
            s.circuit_depth = 0

    def test_getitem(self, example_specs_resource):
        """Test that SpecsResources supports indexing via __getitem__."""

        s = example_specs_resource

        assert s["counts"] == s.counts
        assert s["quantum_operations"] == s.quantum_operations
        assert s["measurement_processes"] == s.measurement_processes
        assert s["depth"] == s.depth

        assert s["total_quantum_operations"] == s.total_quantum_operations

        # Try nonexistent key
        with pytest.raises(
            KeyError,
            match="key 'potato' not available. Options are ",
        ):
            _ = s["potato"]

    def test_str(self, example_specs_resource):
        """Test the string representation of a SpecsResources instance."""

        s = example_specs_resource

        expected = textwrap.dedent("""\
            Quantum operations:
            - Total: 3
              - Hadamard: 2
              - CNOT: 1
            Measurement processes:
            - expval(PauliZ): 1
            Total wires: 2
            Circuit Depth: 2""")

        assert str(s) == expected
        assert s.to_pretty_str() == expected
        expected_indented = textwrap.indent(expected, " " * 4)
        assert s.to_pretty_str(preindent=4) == expected_indented

        # Check with no depth, gates, or measurements

        s = SpecsResources(counts={}, measurement_processes={}, num_wires=0)

        expected = textwrap.dedent("""\
            Quantum operations:
            - No operations.
            Measurement processes:
            - No measurement processes.
            Total wires: 0
            Circuit Depth: Not computed""")

        expected_indented = textwrap.indent(expected, " " * 4)

        assert str(s) == expected
        assert s.to_pretty_str() == expected
        assert s.to_pretty_str(preindent=4) == expected_indented

    def test_to_dict(self, example_specs_resource):
        """Test the to_dict method of SpecsResources."""

        s = example_specs_resource

        expected = {
            "quantum_operations": {"Hadamard": 2, "CNOT": 1},
            "measurement_processes": {"expval(PauliZ)": 1},
            "num_wires": 2,
            "circuit_depth": 2,
            "total_quantum_operations": 3,
            "vars": frozenset(),
            "extra": {},
        }

        assert s.to_dict() == expected


class TestResourceExtensionDisplay:
    """Test registered extension fields alongside the standard resource display."""

    @pytest.fixture(scope="class")
    @classmethod
    def example_specs(cls):
        """Complete reports with registered and unregistered extension data."""
        original = _RESOURCE_EXTENSIONS.copy()
        qp.resource.register_resource_extension(
            "example_count", aggregate=weighted_sum, display_name="Example resources"
        )
        yield CircuitSpecs(
            device_name="default.qubit",
            num_device_wires=5,
            shots=Shots(1000),
            level={0: "before", 1: "after"},
            resources={
                n: SpecsResources(
                    counts={"Hadamard": 2, "CNOT": 3},
                    measurement_processes={"expval(PauliZ)": 2},
                    num_wires=2,
                    circuit_depth=3,
                    extra={
                        "example_count": {
                            "count": str(n) if n == 0 else n,
                            "unavailable_count": None,
                        },
                        "unknown": {"hidden_count": 7},
                    },
                )
                for n in range(2)
            },
        )
        _RESOURCE_EXTENSIONS.clear()
        _RESOURCE_EXTENSIONS.update(original)

    def test_str(self, example_specs):
        """Registered fields appear under their heading; unregistered fields stay hidden."""
        expected = textwrap.dedent("""\
            Quantum operations:
            - Total: 5
              - Hadamard: 2
              - CNOT: 3
            Measurement processes:
            - expval(PauliZ): 2
            Total wires: 2
            Circuit Depth: 3
            Example resources:
            - count: 1
            - unavailable_count: Not computed
        """).strip()

        assert str(example_specs.resources[1]) == expected

    def test_ipython_display(self, example_specs):
        """Registered fields appear in the Markdown table with the standard fields."""
        expected = textwrap.dedent("""\
            | **Metric** | **Value** |
            | :--- | ---: |
            | **Quantum operations:** | |
            | *Total* | 5 |
            | Hadamard | 2 |
            | CNOT | 3 |
            | **Measurement processes:** | |
            | expval(PauliZ) | 2 |
            | **Total wires** | 2 |
            | **Circuit depth** | 3 |
            | **Example resources** | |
            | count | 1 |
            | unavailable_count | Not computed |
        """).strip()

        assert example_specs.resources[1]._repr_markdown_().strip() == expected

    def test_circuit_specs_str(self, example_specs):
        """Extension values align with their resource columns in the text table."""
        expected = textwrap.dedent("""\
            Device: default.qubit
            Device wires: 5
            Shots: Shots(total=1000)
            Levels:
            - 0: before
            - 1: after

            ↓Metric         Level→ |  0 |  1
            --------------------------------
            Quantum operations:    |
            - Total                |  5 |  5
              - Hadamard           |  2 |  2
              - CNOT               |  3 |  3
            Measurement processes: |
            - expval(PauliZ)       |  2 |  2
            Total wires            |  2 |  2
            Circuit depth          |  3 |  3
            Example resources:     |
            - count                |  0 |  1
            - unavailable_count    |  - |  -
        """).strip()

        assert str(example_specs) == expected

    def test_circuit_specs_md(self, example_specs):
        """Extension values align with their resource columns in the Markdown table."""
        expected = textwrap.dedent("""\
            <details open>
            <summary>Circuit Specs</summary>

            | Metric | Value |
            | :--- | ---: |
            | **Device** | default.qubit |
            | **Device wires** | 5 |
            | **Shots** | Shots(total=1000) |
            | **Levels** | |
            | 0 | before |
            | 1 | after |

            </details>
            <details open>
            <summary>Resources</summary>

            | ↓Metric / Level→ | 0 | 1 |
            | :--- | ---: | ---: |
            | **Quantum operations** |  |  |
            | *Total* | 5 | 5 |
            | Hadamard | 2 | 2 |
            | CNOT | 3 | 3 |
            | **Measurement processes** |  |  |
            | expval(PauliZ) | 2 | 2 |
            | **Total wires** | 2 | 2 |
            | **Circuit depth** | 3 | 3 |
            | **Example resources** |  |  |
            | count | 0 | 1 |
            | unavailable_count | N/A | N/A |

            </details>
        """).strip()

        assert example_specs._repr_markdown_() == expected


class TestPBCSpecsResources:
    """Separate class for testing PBC depth counting since it will be refactor soon."""

    @pytest.fixture
    def example_resource(self):
        return PBCSpecsResources(
            counts={"Hadamard": 1, "CNOT": 2},
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=2,
            any_commuting_depth=3,
            qubit_disjoint_depth=6,
        )

    def test_pbc_depths_required(self):
        with pytest.raises(
            TypeError,
            match="missing 2 required keyword-only arguments: 'any_commuting_depth' and 'qubit_disjoint_depth'",
        ):
            PBCSpecsResources(
                counts={"Hadamard": 1, "CNOT": 2},
                measurement_processes={"expval(PauliZ)": 1},
                num_wires=2,
            )

    def test_str_pbc_depth(self, example_resource):
        """Test the string representation of a SpecsResources instance with PBC depth."""
        s = example_resource

        expected = textwrap.dedent("""\
            Quantum operations:
            - Total: 3
              - Hadamard: 1
              - CNOT: 2
            Measurement processes:
            - expval(PauliZ): 1
            Total wires: 2
            PBC Depths:
            - Any commuting depth: 3
            - Qubit disjoint depth: 6
        """)

        assert str(s) == expected.strip()

    def test_ipython_display_pbc_depth(self, example_resource):
        """Test the IPython display of a SpecsResources instance with PBC depth."""
        expected = textwrap.dedent("""\
            | **Metric** | **Value** |
            | :--- | ---: |
            | **Quantum operations:** | |
            | *Total* | 3 |
            | Hadamard | 1 |
            | CNOT | 2 |
            | **Measurement processes:** | |
            | expval(PauliZ) | 1 |
            | **Total wires** | 2 |
            | **PBC Depths** | |
            | Any commuting depth | 3 |
            | Qubit disjoint depth | 6 |
        """)
        actual = example_resource._repr_markdown_()

        assert actual.strip() == expected.strip()

    def test_circuit_specs_str(self, example_resource):
        """Test the string representation of a CircuitSpecs instance with PBC depth."""
        s = CircuitSpecs(
            device_name="default.qubit",
            num_device_wires=5,
            shots=Shots(1000),
            level={1: "l1"},
            resources={1: example_resource},
        )

        expected = textwrap.dedent("""\
            Device: default.qubit
            Device wires: 5
            Shots: Shots(total=1000)
            Levels:
            - 1: l1

            ↓Metric         Level→ |  1
            ---------------------------
            Quantum operations:    |
            - Total                |  3
              - Hadamard           |  1
              - CNOT               |  2
            Measurement processes: |
            - expval(PauliZ)       |  1
            Total wires            |  2
            PBC Depths:            |
            - Any commuting depth  |  3
            - Qubit disjoint depth |  6
        """).strip()

        assert str(s) == expected

    def test_circuit_specs_md(self, example_resource):
        """Test the string representation of a CircuitSpecs instance with PBC depth."""
        s = CircuitSpecs(
            device_name="default.qubit",
            num_device_wires=5,
            shots=Shots(1000),
            level={1: "l1"},
            resources={1: example_resource},
        )

        expected = textwrap.dedent("""\
            <details open>
            <summary>Circuit Specs</summary>

            | Metric | Value |
            | :--- | ---: |
            | **Device** | default.qubit |
            | **Device wires** | 5 |
            | **Shots** | Shots(total=1000) |
            | **Levels** | |
            | 1 | l1 |

            </details>
            <details open>
            <summary>Resources</summary>

            | ↓Metric / Level→ | 1 |
            | :--- | ---: |
            | **Quantum operations** |  |
            | *Total* | 3 |
            | Hadamard | 1 |
            | CNOT | 2 |
            | **Measurement processes** |  |
            | expval(PauliZ) | 1 |
            | **Total wires** | 2 |
            | **PBC Depths** |  |
            | Any commuting depth | 3 |
            | Qubit disjoint depth | 6 |

            </details>
        """)

        assert s._repr_markdown_() == expected.strip()

    def test_symbolic_pbc_depth_subs(self):
        """Test that symbolic PBC depth is correctly displayed in the string representation."""
        s = PBCSpecsResources(
            counts={"Hadamard": Expression({("x",): 2})},
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=2,
            any_commuting_depth=Expression({("x",): 3}),
            qubit_disjoint_depth=Expression({("x",): 6}),
        )

        assert s.subs({"x": 2}) == PBCSpecsResources(
            counts={"Hadamard": 4},
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=2,
            any_commuting_depth=6,
            qubit_disjoint_depth=12,
        )

    def test_symbolic_pbc_depth_str(self):
        """Test that symbolic PBC depth is correctly displayed in the string representation."""
        s = CircuitSpecs(
            device_name="default.qubit",
            num_device_wires=5,
            shots=Shots(1000),
            level={1: "l1"},
            resources={
                1: PBCSpecsResources(
                    counts={"Hadamard": Expression({("x",): 2})},
                    measurement_processes={"expval(PauliZ)": 1},
                    num_wires=2,
                    any_commuting_depth=Expression({("x",): 3}),
                    qubit_disjoint_depth=Expression({("x",): 6}),
                )
            },
        )

        expected = textwrap.dedent("""\
            Device: default.qubit
            Device wires: 5
            Shots: Shots(total=1000)
            Levels:
            - 1: l1

            ↓Metric         Level→ |   1
            ----------------------------
            Quantum operations:    |
            - Total                | 2*x
              - Hadamard           | 2*x
            Measurement processes: |
            - expval(PauliZ)       |   1
            Total wires            |   2
            PBC Depths:            |
            - Any commuting depth  | 3*x
            - Qubit disjoint depth | 6*x
        """).strip()

        assert str(s) == expected

    def test_mixed_pbc_and_normal_tabular(self):
        """Test that symbolic PBC depth is correctly displayed in the string representation."""
        s = CircuitSpecs(
            device_name="default.qubit",
            num_device_wires=5,
            shots=Shots(1000),
            level={1: "l1", 2: "l2"},
            resources={
                1: SpecsResources(
                    counts={"Hadamard": 2},
                    measurement_processes={"expval(PauliZ)": 1},
                    num_wires=2,
                    circuit_depth=2,
                ),
                2: PBCSpecsResources(
                    counts={"Hadamard": 2},
                    measurement_processes={"expval(PauliZ)": 1},
                    num_wires=2,
                    any_commuting_depth=2,
                    qubit_disjoint_depth=4,
                ),
            },
        )

        expected = textwrap.dedent("""\
            Device: default.qubit
            Device wires: 5
            Shots: Shots(total=1000)
            Levels:
            - 1: l1
            - 2: l2

            ↓Metric         Level→ |  1 |  2
            --------------------------------
            Quantum operations:    |
            - Total                |  2 |  2
              - Hadamard           |  2 |  2
            Measurement processes: |
            - expval(PauliZ)       |  1 |  1
            Total wires            |  2 |  2
            Circuit depth          |  2 |  -
            PBC Depths:            |
            - Any commuting depth  |  - |  2
            - Qubit disjoint depth |  - |  4
        """).strip()

        assert str(s) == expected

    def test_mixed_pbc_and_normal_tabular_markdown(self):
        """Test that symbolic PBC depth is correctly displayed in the Markdown representation."""
        s = CircuitSpecs(
            device_name="default.qubit",
            num_device_wires=5,
            shots=Shots(1000),
            level={1: "l1", 2: "l2"},
            resources={
                1: SpecsResources(
                    counts={"Hadamard": 2},
                    measurement_processes={"expval(PauliZ)": 1},
                    num_wires=2,
                    circuit_depth=2,
                ),
                2: PBCSpecsResources(
                    counts={"Hadamard": 2},
                    measurement_processes={"expval(PauliZ)": 1},
                    num_wires=2,
                    any_commuting_depth=2,
                    qubit_disjoint_depth=4,
                ),
            },
        )

        expected = textwrap.dedent("""\
            **Circuit Specs:**

            | Metric | Value |
            | :--- | ---: |
            | **Device** | default.qubit |
            | **Device wires** | 5 |
            | **Shots** | Shots(total=1000) |
            | **Levels** | |
            | 1 | l1 |
            | 2 | l2 |

            **Resources:**

            | ↓Metric / Level→ | 1 | 2 |
            | :--- | ---: | ---: |
            | **Quantum operations** |  |  |
            | *Total* | 2 | 2 |
            | Hadamard | 2 | 2 |
            | **Measurement processes** |  |  |
            | expval(PauliZ) | 1 | 1 |
            | **Total wires** | 2 | 2 |
            | **Circuit depth** | 2 | N/A |
            | **PBC Depths** |  |  |
            | Any commuting depth | N/A | 2 |
            | Qubit disjoint depth | N/A | 4 |
        """).strip()

        assert s._repr_markdown_(collapsible=False) == expected

    def test_eq(self):
        s1 = PBCSpecsResources(
            counts={"Hadamard": Expression({("x,"): 1})},
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=1,
            any_commuting_depth=2,
            qubit_disjoint_depth=1,
        )
        s2 = PBCSpecsResources(
            counts={"Hadamard": Expression({("x,"): 1})},
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=1,
            any_commuting_depth=2,
            qubit_disjoint_depth=1,
        )
        s3 = PBCSpecsResources(
            counts={"Hadamard": Expression({("x,"): 1})},
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=1,
            any_commuting_depth=2,
            qubit_disjoint_depth=11,
        )

        assert s1 == s2
        assert s2 == s1
        assert s1 != s3


class TestPPMTotal:
    """Test that reports show the total number of PPMs above the PPMs of each weight."""

    def test_single_level(self):
        """Test that the weighted PPMs are sorted by weight below their total."""
        res = SpecsResources(
            counts={"PPM-w10": 1, "PPM-w2": 3, "X": 1}, measurement_processes={}, num_wires=2
        )

        assert "PPM" not in res.counts
        assert "  - X: 1\n  - PPM: 4\n    - PPM-w2: 3\n    - PPM-w10: 1\n" in str(res)
        assert "| X | 1 |\n| PPM | 4 |\n| ├─ PPM-w2 | 3 |\n| └─ PPM-w10 | 1 |" in (
            res._repr_markdown_()
        )

    def test_single_weight(self):
        """Test that PPMs of a single weight are listed without a total."""
        res = SpecsResources(counts={"PPM-w2": 1, "X": 1}, measurement_processes={}, num_wires=2)

        assert "  - PPM-w2: 1\n  - X: 1\n" in str(res)
        assert "| PPM-w2 | 1 |\n| X | 1 |" in res._repr_markdown_()

    def test_multi_level(self):
        """Test that weighted PPMs appearing at different levels are grouped under their total."""
        specs = CircuitSpecs(
            level={1: "l1", 2: "l2"},
            resources={
                1: SpecsResources(
                    counts={"PPM-w2": 1, "X": 1}, measurement_processes={}, num_wires=2
                ),
                2: SpecsResources(
                    counts={"PPM-w1": 3, "PPM-w2": 1}, measurement_processes={}, num_wires=2
                ),
            },
        )

        expected = textwrap.dedent("""\
            - Total                |  2 |  4
              - X                  |  1 |  0
              - PPM                |  1 |  4
                - PPM-w1           |  0 |  3
                - PPM-w2           |  1 |  1
        """)
        assert expected in str(specs)
        assert "| X | 1 | 0 |\n| PPM | 1 | 4 |\n| ├─ PPM-w1 | 0 | 3 |\n| └─ PPM-w2 | 1 | 1 |" in (
            specs._repr_markdown_()
        )


class TestSymbolicSpecsResources:
    @pytest.fixture
    def example_resource(self) -> SpecsResources:
        """
        Generate an example SpecsResources instance.
        The resources roughly correspond to the following circuit:

        .. code-block:: python

            def circ():
                qp.Hadamard(0)
                qp.PauliX(0)
                for i in range(x):
                    qp.PauliX(i)
                    for _ in range(z):
                        qp.CNOT(wires=[0, 1])
                for j in range(2 * z):
                    qp.PauliZ(j)
                return expval(qp.PauliZ(0))
        """
        return SpecsResources(
            counts={
                "Hadamard": Expression({(): 1}),
                "PauliX": Expression({("x"): 1, (): 1}),
                "CNOT": Expression({("x", "z"): 1}),
                "PauliZ": Expression({("z",): 2}),
            },
            measurement_processes={"expval(PauliZ)": 1},
            # The values for allocs and depth are a bit off, but are helpful for testing substitutions
            num_wires=Expression({("x",): 1, ("z",): 2, (): 1}),
            circuit_depth=Expression({("x", "z"): 1, ("z",): 2, ("x",): 1, (): 2}),
        )

    @pytest.fixture
    def example_resource_concrete(self) -> SpecsResources:
        """
        Generate an example SpecsResources instance for a non-dynamic circuit.

        Specifically, returns the resources for a simple Bell state circuit with a measurement.
        """
        return SpecsResources(
            counts={"Hadamard": 1, "CNOT": 1},
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=1,
            circuit_depth=1,
        )

    def test_total_ops(self, example_resource):
        s = example_resource
        assert s.total_quantum_operations == Expression(
            {("x", "z"): 1, ("z",): 2, ("x",): 1, (): 2}
        )

    def test_blank_subs(self, example_resource):
        s = example_resource
        assert s.subs() == s

    def test_partial_subs(self, example_resource):
        s = example_resource

        # Substitute x=2, leaving z symbolic
        partially_substituted = s.subs({"x": 2})

        expected = SpecsResources(
            counts={
                "Hadamard": Expression({(): 1}),
                "PauliX": Expression({(): 3}),
                "CNOT": Expression({("z",): 2}),
                "PauliZ": Expression({("z",): 2}),
            },
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=Expression({("z",): 2, (): 3}),
            circuit_depth=Expression({("z",): 4, (): 4}),
        )

        assert partially_substituted == expected

    def test_full_subs(self, example_resource):
        s = example_resource

        # Substitute x=2 and z=3
        fully_substituted = s.subs({"x": 2, "z": 3})

        expected = SpecsResources(
            counts={"Hadamard": 1, "PauliX": 3, "CNOT": 6, "PauliZ": 6},
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=9,
            circuit_depth=16,
        )

        assert fully_substituted == expected

    def test_subs_kwargs(self, example_resource):
        assert example_resource.subs(x=2, z=3) == example_resource.subs({"x": 2, "z": 3})

    def test_invalid_subs(self, example_resource):
        """Test that the subs method raises a TypeError for invalid substitutions."""
        with pytest.raises(TypeError):
            example_resource.subs({"x": "not an int"})
        with pytest.raises(ValueError):
            example_resource.subs({"not a var": 3})

    def test_eq(self):
        s1 = SpecsResources(
            counts={"Hadamard": Expression({("x,"): 1})},
            measurement_processes={"expval(PauliZ)": Expression(1)},
            num_wires=Expression(1),
            circuit_depth=Expression(1),
        )
        s2 = SpecsResources(
            counts={"Hadamard": Expression({("x,"): 1})},
            measurement_processes={"expval(PauliZ)": Expression(1)},
            num_wires=Expression(1),
            circuit_depth=Expression(1),
        )
        s3 = SpecsResources(
            counts={"Hadamard": Expression({("z,"): 1})},
            measurement_processes={"expval(PauliZ)": Expression(1)},
            num_wires=Expression(1),
            circuit_depth=Expression(1),
        )

        assert s1 == s2
        assert s1 != s3
        assert s2 != s3
        assert s1 != SpecsResources(
            counts={"Hadamard": 1},
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=1,
            circuit_depth=1,
        )

    def test_eq_no_var(self):
        s1 = SpecsResources(
            counts={"Hadamard": Expression(1)},
            measurement_processes={"expval(PauliZ)": Expression(1)},
            num_wires=Expression(1),
            circuit_depth=Expression(1),
        )

        s2 = SpecsResources(
            counts={"Hadamard": Expression(1)},
            measurement_processes={"expval(PauliZ)": Expression(1)},
            num_wires=Expression(1),
            circuit_depth=Expression(1),
        )

        s3 = SpecsResources(
            counts={"Hadamard": Expression(2)},  # different value here
            measurement_processes={"expval(PauliZ)": Expression(1)},
            num_wires=Expression(1),
            circuit_depth=Expression(1),
        )

        assert s1 == s2
        assert s1 != s3
        assert s2 != s3

        assert s1 == SpecsResources(
            counts={"Hadamard": 1},
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=1,
            circuit_depth=1,
        )

    def test_eq_invalid(self, example_resource):
        assert example_resource != "not a SpecsResource"

    def test_str(self, example_resource):
        s = example_resource

        expected = "Symbolic Variables: x, z\n"
        expected += "Quantum operations:\n"
        expected += "- Total: x*z + 2*z + x + 2\n"
        expected += "  - Hadamard: 1\n"
        expected += "  - PauliX: x + 1\n"
        expected += "  - CNOT: x*z\n"
        expected += "  - PauliZ: 2*z\n"
        expected += "Measurement processes:\n"
        expected += "- expval(PauliZ): 1\n"
        expected += "Total wires: 2*z + x + 1\n"
        expected += "Circuit Depth: x*z + 2*z + x + 2"

        assert str(s) == expected


class TestCircuitSpecs:
    @pytest.fixture
    def example_specs_result(self):
        """Generate an example CircuitSpecs instance."""
        return CircuitSpecs(
            device_name="default.qubit",
            num_device_wires=5,
            shots=Shots(1000),
            level=2,
            resources=SpecsResources(
                counts={"Hadamard": 2, "CNOT": 1},
                measurement_processes={"expval(PauliZ)": 1},
                num_wires=2,
                circuit_depth=2,
            ),
        )

    @pytest.fixture
    def example_specs_result_multi(self):
        """Generate an example CircuitSpecs instance with multiple levels and batches."""
        return CircuitSpecs(
            device_name="default.qubit",
            num_device_wires=5,
            shots=Shots(1000),
            level={1: "l1", 2: "l2"},
            resources={
                1: SpecsResources(
                    counts={"Hadamard": 4, "CNOT": 2},
                    measurement_processes={"expval(PauliX)": 1, "expval(PauliZ)": 1},
                    num_wires=2,
                    circuit_depth=2,
                ),
                2: [
                    SpecsResources(
                        counts={"CNOT": 1},
                        measurement_processes={"expval(PauliX)": 1},
                        num_wires=2,
                        circuit_depth=1,
                    ),
                    SpecsResources(
                        counts={"CNOT": 1},
                        measurement_processes={"expval(PauliZ)": 1},
                        num_wires=2,
                        circuit_depth=1,
                    ),
                ],
            },
        )

    @pytest.fixture
    def example_specs_result_multi_symbolic(self):
        """Generate an example CircuitSpecs instance with multiple levels and batches, as well as symbolic resources."""
        return CircuitSpecs(
            device_name="default.qubit",
            num_device_wires=5,
            shots=Shots(1000),
            level={1: "l1", 2: "l2"},
            resources={
                1: SpecsResources(
                    counts={
                        "Hadamard": Expression({("x",): 2, (): 2}),
                        "CNOT": Expression({("x",): 2}),
                    },
                    measurement_processes={"expval(PauliX)": 1, "expval(PauliZ)": 1},
                    num_wires=2,
                    circuit_depth=2,
                ),
                2: [
                    SpecsResources(
                        counts={"CNOT": Expression({("x",): 1})},
                        measurement_processes={"expval(PauliX)": 1},
                        num_wires=2,
                        circuit_depth=1,
                    ),
                    SpecsResources(
                        counts={"CNOT": Expression({("x",): 1})},
                        measurement_processes={"expval(PauliZ)": 1},
                        num_wires=2,
                        circuit_depth=1,
                    ),
                ],
            },
        )

    def test_blank_init(self):
        """Test that CircuitSpecss can be instantiated with no arguments."""
        r = CircuitSpecs()  # should not raise any errors

        assert r.device_name is None
        assert r.num_device_wires is None
        assert r.shots is None
        assert r.level is None
        assert r.resources is None

    def test_getitem(self, example_specs_result):
        """Test that CircuitSpecs supports indexing via __getitem__."""

        r = example_specs_result

        assert r["device_name"] == r.device_name
        assert r["num_device_wires"] == r.num_device_wires
        assert r["shots"] == r.shots
        assert r["level"] == r.level
        assert r["resources"] == r.resources

    def test_getitem_invalid(self, example_specs_result):
        """Test that CircuitSpecs raises a KeyError for invalid keys."""

        r = example_specs_result

        with pytest.raises(
            KeyError,
            match="key 'foo' not available",
        ):
            _ = r["foo"]

    def test_to_dict(self, example_specs_result):
        """Test the to_dict method of CircuitSpecs."""

        r = example_specs_result

        expected = {
            "device_name": "default.qubit",
            "num_device_wires": 5,
            "shots": Shots(1000),
            "level": 2,
            "resources": {
                "quantum_operations": {"Hadamard": 2, "CNOT": 1},
                "measurement_processes": {"expval(PauliZ)": 1},
                "num_wires": 2,
                "circuit_depth": 2,
                "total_quantum_operations": 3,
                "vars": frozenset(),
                "extra": {},
            },
        }

        assert r.to_dict() == expected

    def test_to_dict_multi(self, example_specs_result_multi, example_specs_result_multi_symbolic):
        """Test the to_dict method of CircuitSpecs when multiple resources are present."""
        r = example_specs_result_multi

        expected = {
            "device_name": "default.qubit",
            "num_device_wires": 5,
            "shots": Shots(1000),
            "level": {1: "l1", 2: "l2"},
            "resources": {
                1: {
                    "quantum_operations": {"Hadamard": 4, "CNOT": 2},
                    "measurement_processes": {"expval(PauliX)": 1, "expval(PauliZ)": 1},
                    "num_wires": 2,
                    "circuit_depth": 2,
                    "total_quantum_operations": 6,
                    "vars": frozenset(),
                    "extra": {},
                },
                2: [
                    {
                        "quantum_operations": {"CNOT": 1},
                        "measurement_processes": {"expval(PauliX)": 1},
                        "num_wires": 2,
                        "circuit_depth": 1,
                        "total_quantum_operations": 1,
                        "vars": frozenset(),
                        "extra": {},
                    },
                    {
                        "quantum_operations": {"CNOT": 1},
                        "measurement_processes": {"expval(PauliZ)": 1},
                        "num_wires": 2,
                        "circuit_depth": 1,
                        "total_quantum_operations": 1,
                        "vars": frozenset(),
                        "extra": {},
                    },
                ],
            },
        }

        assert r.to_dict() == expected

        r = example_specs_result_multi_symbolic

        expected = {
            "device_name": "default.qubit",
            "num_device_wires": 5,
            "shots": Shots(1000),
            "level": {1: "l1", 2: "l2"},
            "resources": {
                1: {
                    "quantum_operations": {
                        "Hadamard": Expression({("x",): 2, (): 2}),
                        "CNOT": Expression({("x",): 2}),
                    },
                    "measurement_processes": {"expval(PauliX)": 1, "expval(PauliZ)": 1},
                    "num_wires": 2,
                    "circuit_depth": 2,
                    "total_quantum_operations": Expression({("x",): 4, (): 2}),
                    "vars": frozenset({"x"}),
                    "extra": {},
                },
                2: [
                    {
                        "quantum_operations": {"CNOT": Expression({("x",): 1})},
                        "measurement_processes": {"expval(PauliX)": 1},
                        "num_wires": 2,
                        "circuit_depth": 1,
                        "total_quantum_operations": Expression({("x",): 1}),
                        "vars": frozenset({"x"}),
                        "extra": {},
                    },
                    {
                        "quantum_operations": {"CNOT": Expression({("x",): 1})},
                        "measurement_processes": {"expval(PauliZ)": 1},
                        "num_wires": 2,
                        "circuit_depth": 1,
                        "total_quantum_operations": Expression({("x",): 1}),
                        "vars": frozenset({"x"}),
                        "extra": {},
                    },
                ],
            },
        }

        assert r.to_dict() == expected

        # Test with a list of resources
        r = example_specs_result_multi
        r = dataclasses.replace(
            r, resources=[r.resources[1], r.resources[2][0], r.resources[2][1]], level=1
        )

        expected = {
            "device_name": "default.qubit",
            "num_device_wires": 5,
            "shots": Shots(1000),
            "level": 1,
            "resources": [
                {
                    "quantum_operations": {"Hadamard": 4, "CNOT": 2},
                    "measurement_processes": {"expval(PauliX)": 1, "expval(PauliZ)": 1},
                    "num_wires": 2,
                    "circuit_depth": 2,
                    "total_quantum_operations": 6,
                    "vars": frozenset(),
                    "extra": {},
                },
                {
                    "quantum_operations": {"CNOT": 1},
                    "measurement_processes": {"expval(PauliX)": 1},
                    "num_wires": 2,
                    "circuit_depth": 1,
                    "total_quantum_operations": 1,
                    "vars": frozenset(),
                    "extra": {},
                },
                {
                    "quantum_operations": {"CNOT": 1},
                    "measurement_processes": {"expval(PauliZ)": 1},
                    "num_wires": 2,
                    "circuit_depth": 1,
                    "total_quantum_operations": 1,
                    "vars": frozenset(),
                    "extra": {},
                },
            ],
        }

        assert r.to_dict() == expected

    def test_str(self, example_specs_result):
        """Test the string representation of a CircuitSpecs instance."""

        r = example_specs_result

        expected = "Device: default.qubit\n"
        expected += "Device wires: 5\n"
        expected += "Shots: Shots(total=1000)\n"
        expected += "Level: 2\n"
        expected += "\n"
        expected += r.resources.to_pretty_str()

        assert str(r) == expected

    def test_str_multi_tabular(self, example_specs_result_multi):
        """Test the tabular string representation of a CircuitSpecs instance."""

        r = example_specs_result_multi
        assert str(r) == textwrap.dedent("""\
        Device: default.qubit
        Device wires: 5
        Shots: Shots(total=1000)
        Levels:
        - 1: l1
        - 2: l2

        ↓Metric         Level→ |    1 |  2-a |  2-b
        -------------------------------------------
        Quantum operations:    |
        - Total                |    6 |    1 |    1
          - Hadamard           |    4 |    0 |    0
          - CNOT               |    2 |    1 |    1
        Measurement processes: |
        - expval(PauliX)       |    1 |    1 |    0
        - expval(PauliZ)       |    1 |    0 |    1
        Total wires            |    2 |    2 |    2
        Circuit depth          |    2 |    1 |    1
        """).strip()

    def test_str_multi_tabular_symbolic(self, example_specs_result_multi_symbolic):
        """Test the tabular string representation of a CircuitSpecs instance with symbolic resources."""

        r = example_specs_result_multi_symbolic
        assert str(r) == textwrap.dedent("""\
            Device: default.qubit
            Device wires: 5
            Shots: Shots(total=1000)
            Levels:
            - 1: l1
            - 2: l2

            ↓Metric         Level→ |     1 |   2-a |   2-b
            ----------------------------------------------
            Quantum operations:    |
            - Total                | 4*x+2 |     x |     x
              - Hadamard           | 2*x+2 |     0 |     0
              - CNOT               |   2*x |     x |     x
            Measurement processes: |
            - expval(PauliX)       |     1 |     1 |     0
            - expval(PauliZ)       |     1 |     0 |     1
            Total wires            |     2 |     2 |     2
            Circuit depth          |     2 |     1 |     1
            """).strip()

    def test_str_multi_non_tabular(self, example_specs_result_multi):
        """Test the non-tabular string representation of a CircuitSpecs instance."""
        r = example_specs_result_multi

        expected = "Device: default.qubit\n"
        expected += "Device wires: 5\n"
        expected += "Shots: Shots(total=1000)\n"
        expected += "Levels:\n"
        expected += "- 1: l1\n"
        expected += "- 2: l2\n"
        expected += "\n\n"

        expected += "Level = 1:\n"
        expected += r.resources[1].to_pretty_str(preindent=4)

        expected += "\n\n" + "-" * 60 + "\n\n"

        expected += "Level = 2:\n"
        expected += "    Batched qnode a:\n"
        expected += r.resources[2][0].to_pretty_str(preindent=8)
        expected += "\n\n    Batched qnode b:\n"
        expected += r.resources[2][1].to_pretty_str(preindent=8)

        assert r.to_pretty_str(tabular=False) == expected


class TestIPythonDisplays:
    """
    Test the IPython display methods for all applicable resource classes.

    Note that we don't test the `_ipython_display_` methods directly since this method does not
    return a value (it uses side-effects only). Instead, we check the output of the _repr_markdown_
    or other related methods.

    See also: https://ipython.readthedocs.io/en/stable/config/integrating.html#custom-methods
    """

    @pytest.fixture
    def example_specs_resource(self) -> SpecsResources:
        return SpecsResources(
            # Pick a number that forces scientific notation
            counts={"Hadamard": 1, "CNOT": 100_001},
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=2,
            circuit_depth=2,
        )

    @pytest.fixture
    def example_symbolic_specs_resource(self) -> SpecsResources:
        return SpecsResources(
            counts={
                "Hadamard": Expression({("a", "a", "b"): 1, ("a", "a"): 1, ("a",): 1}),
                "CNOT": 1,
            },
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=2,
            circuit_depth=2,
        )

    @pytest.fixture
    def example_pbc_specs_resource(self) -> PBCSpecsResources:
        return PBCSpecsResources(
            counts={"Hadamard": 1, "CNOT": 100_001},
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=2,
            any_commuting_depth=2,
            qubit_disjoint_depth=3,
        )

    def test_specs_resources_ipython_display(self, example_specs_resource):
        """Test the IPython display of a SpecsResources instance."""
        expected = textwrap.dedent("""\
            | **Metric** | **Value** |
            | :--- | ---: |
            | **Quantum operations:** | |
            | *Total* | 1.000E+5 |
            | Hadamard | 1 |
            | CNOT | 1.000E+5 |
            | **Measurement processes:** | |
            | expval(PauliZ) | 1 |
            | **Total wires** | 2 |
            | **Circuit depth** | 2 |
        """)
        actual = example_specs_resource._repr_markdown_()

        assert actual.strip() == expected.strip()

    def test_symbolic_specs_resources_ipython_display(self, example_symbolic_specs_resource):
        """Test the IPython display of a SpecsResources instance with symbolic data."""
        expected = textwrap.dedent("""\
            | **Metric** | **Value** |
            | :--- | ---: |
            | **Quantum operations:** | |
            | *Total* | a\\*a\\*b + a\\*a + a + 1 |
            | Hadamard | a\\*a\\*b + a\\*a + a |
            | CNOT | 1 |
            | **Measurement processes:** | |
            | expval(PauliZ) | 1 |
            | **Total wires** | 2 |
            | **Circuit depth** | 2 |
        """)
        actual = example_symbolic_specs_resource._repr_markdown_()

        assert actual.strip() == expected.strip()

    def test_pbc_specs_resources_ipython_display(self, example_pbc_specs_resource):
        """Test the IPython display of a SpecsResources instance."""
        expected = textwrap.dedent("""\
            | **Metric** | **Value** |
            | :--- | ---: |
            | **Quantum operations:** | |
            | *Total* | 1.000E+5 |
            | Hadamard | 1 |
            | CNOT | 1.000E+5 |
            | **Measurement processes:** | |
            | expval(PauliZ) | 1 |
            | **Total wires** | 2 |
            | **PBC Depths** | |
            | Any commuting depth | 2 |
            | Qubit disjoint depth | 3 |
        """)
        actual = example_pbc_specs_resource._repr_markdown_()

        assert actual.strip() == expected.strip()

    def test_single_level_circuit_specs_ipython_display(self, example_specs_resource):
        """Test the IPython display of a single-level CircuitSpecs instance."""
        s = CircuitSpecs(
            device_name="default.qubit",
            num_device_wires=5,
            shots=Shots(1000),
            level=2,
            resources=example_specs_resource,
        )
        actual = s._repr_markdown_(collapsible=False)
        expected = textwrap.dedent("""\
            **Circuit Specs:**

            | Metric | Value |
            | :--- | ---: |
            | **Device** | default.qubit |
            | **Device wires** | 5 |
            | **Shots** | Shots(total=1000) |
            | **Level** | 2 |

            **Resources:**

            | **Metric** | **Value** |
            | :--- | ---: |
            | **Quantum operations:** | |
            | *Total* | 1.000E+5 |
            | Hadamard | 1 |
            | CNOT | 1.000E+5 |
            | **Measurement processes:** | |
            | expval(PauliZ) | 1 |
            | **Total wires** | 2 |
            | **Circuit depth** | 2 |
        """)

        assert actual.strip() == expected.strip()

    def test_single_level_circuit_specs_ipython_display_collapsible(self, example_specs_resource):
        """Test the IPython display of a single-level CircuitSpecs instance."""
        s = CircuitSpecs(
            device_name="default.qubit",
            num_device_wires=5,
            shots=Shots(1000),
            level=2,
            resources=example_specs_resource,
        )
        actual = s._repr_markdown_(collapsible=True)
        expected = textwrap.dedent("""\
            <details open>
            <summary>Circuit Specs</summary>

            | Metric | Value |
            | :--- | ---: |
            | **Device** | default.qubit |
            | **Device wires** | 5 |
            | **Shots** | Shots(total=1000) |
            | **Level** | 2 |

            </details>
            <details open>
            <summary>Resources</summary>

            | **Metric** | **Value** |
            | :--- | ---: |
            | **Quantum operations:** | |
            | *Total* | 1.000E+5 |
            | Hadamard | 1 |
            | CNOT | 1.000E+5 |
            | **Measurement processes:** | |
            | expval(PauliZ) | 1 |
            | **Total wires** | 2 |
            | **Circuit depth** | 2 |

            </details>
        """)

        assert actual.strip() == expected.strip()

    def test_batched_circuit_specs_ipython_display(self, example_specs_resource):
        """Test the IPython display of a single-level CircuitSpecs instance."""
        s = CircuitSpecs(
            device_name="default.qubit",
            num_device_wires=5,
            shots=Shots(1000),
            level=2,
            resources=[example_specs_resource, example_specs_resource],
        )
        actual = s._repr_markdown_(collapsible=False)
        expected = textwrap.dedent("""\
            **Circuit Specs:**

            | Metric | Value |
            | :--- | ---: |
            | **Device** | default.qubit |
            | **Device wires** | 5 |
            | **Shots** | Shots(total=1000) |
            | **Level** | 2 |

            **Resources:**

            **Batched qnode a:**

            | **Metric** | **Value** |
            | :--- | ---: |
            | **Quantum operations:** | |
            | *Total* | 1.000E+5 |
            | Hadamard | 1 |
            | CNOT | 1.000E+5 |
            | **Measurement processes:** | |
            | expval(PauliZ) | 1 |
            | **Total wires** | 2 |
            | **Circuit depth** | 2 |

            **Batched qnode b:**

            | **Metric** | **Value** |
            | :--- | ---: |
            | **Quantum operations:** | |
            | *Total* | 1.000E+5 |
            | Hadamard | 1 |
            | CNOT | 1.000E+5 |
            | **Measurement processes:** | |
            | expval(PauliZ) | 1 |
            | **Total wires** | 2 |
            | **Circuit depth** | 2 |
        """)

        assert actual.strip() == expected.strip()

    def test_batched_circuit_specs_ipython_display_collapsible(self, example_specs_resource):
        """Test the IPython display of a single-level CircuitSpecs instance."""
        s = CircuitSpecs(
            device_name="default.qubit",
            num_device_wires=5,
            shots=Shots(1000),
            level=2,
            resources=[example_specs_resource, example_specs_resource],
        )
        actual = s._repr_markdown_(collapsible=True)
        expected = textwrap.dedent("""\
            <details open>
            <summary>Circuit Specs</summary>

            | Metric | Value |
            | :--- | ---: |
            | **Device** | default.qubit |
            | **Device wires** | 5 |
            | **Shots** | Shots(total=1000) |
            | **Level** | 2 |

            </details>
            <details open>
            <summary>Resources</summary>

            <details open>
            <summary>Batched qnode a</summary>

            | **Metric** | **Value** |
            | :--- | ---: |
            | **Quantum operations:** | |
            | *Total* | 1.000E+5 |
            | Hadamard | 1 |
            | CNOT | 1.000E+5 |
            | **Measurement processes:** | |
            | expval(PauliZ) | 1 |
            | **Total wires** | 2 |
            | **Circuit depth** | 2 |

            </details>
            <details open>
            <summary>Batched qnode b</summary>

            | **Metric** | **Value** |
            | :--- | ---: |
            | **Quantum operations:** | |
            | *Total* | 1.000E+5 |
            | Hadamard | 1 |
            | CNOT | 1.000E+5 |
            | **Measurement processes:** | |
            | expval(PauliZ) | 1 |
            | **Total wires** | 2 |
            | **Circuit depth** | 2 |

            </details>

            </details>
            """)

        assert actual.strip() == expected.strip()

    @pytest.mark.parametrize("with_depth", [True, False])
    def test_multi_level_circuit_specs_ipython_display(
        self, example_symbolic_specs_resource, example_specs_resource, with_depth
    ):
        """Test the IPython display of a single-level CircuitSpecs instance."""
        s = CircuitSpecs(
            device_name="default.qubit",
            num_device_wires=5,
            shots=Shots(1000),
            level={0: "l1", 1: "l2"},
            resources={
                0: example_symbolic_specs_resource,
                1: [example_specs_resource, example_specs_resource],
            },
        )

        if not with_depth:
            s.resources[0] = dataclasses.replace(s.resources[0], circuit_depth=None)
            s.resources[1][0] = dataclasses.replace(s.resources[1][0], circuit_depth=None)
            s.resources[1][1] = dataclasses.replace(s.resources[1][1], circuit_depth=None)

        actual = s._repr_markdown_(collapsible=False)
        expected = textwrap.dedent("""\
            **Circuit Specs:**

            | Metric | Value |
            | :--- | ---: |
            | **Device** | default.qubit |
            | **Device wires** | 5 |
            | **Shots** | Shots(total=1000) |
            | **Levels** | |
            | 0 | l1 |
            | 1 | l2 |

            **Resources:**

            | ↓Metric / Level→ | 0 | 1-a | 1-b |
            | :--- | ---: | ---: | ---: |
            | **Quantum operations** |  |  |  |
            | *Total* | a\\*a\\*b + a\\*a + a + 1 | 1.000E+5 | 1.000E+5 |
            | Hadamard | a\\*a\\*b + a\\*a + a | 1 | 1 |
            | CNOT | 1 | 1.000E+5 | 1.000E+5 |
            | **Measurement processes** |  |  |  |
            | expval(PauliZ) | 1 | 1 | 1 |
            | **Total wires** | 2 | 2 | 2 |
        """)

        if with_depth:
            expected += textwrap.dedent("""\
            | **Circuit depth** | 2 | 2 | 2 |
            """)

        assert actual.strip() == expected.strip()

    def test_empty_resources_ipython_display(self):
        """Test the IPython display of an empty SpecsResources instance."""
        s = SpecsResources(
            counts={},
            measurement_processes={},
            num_wires=1,
        )
        actual = s._repr_markdown_()
        expected = textwrap.dedent("""\
            | **Metric** | **Value** |
            | :--- | ---: |
            | **Quantum operations:** | |
            | *No operations* | |
            | **Measurement processes:** | |
            | *No measurement processes* | |
            | **Total wires** | 1 |
            | **Circuit depth** | Not computed |
        """)

        assert actual.strip() == expected.strip()


def test_count_to_str():
    """Test the _count_to_str helper function."""
    assert _count_to_str(0) == "0"
    assert _count_to_str(0.0) == "0"
    assert _count_to_str(3.0) == "3"
    assert _count_to_str(999) == "999"
    assert _count_to_str(1_000) == "1,000"
    assert _count_to_str(10_000) == "10,000"
    assert _count_to_str(100_000) == "1.000E+5"
    assert _count_to_str(12_345_678) == "1.235E+7"
    assert _count_to_str(3.14) == "3.140E+0"
    assert _count_to_str(Expression(0)) == "0"
    assert _count_to_str(Expression(15)) == "15"
    assert _count_to_str(Expression(100_000)) == "1.000E+5"
    assert _count_to_str(Expression({("y",): 3, ("x",): 2})) == "3*y + 2*x"


def test_num_to_letters():
    """Test the num_to_letters helper function."""
    assert num_to_letters(0) == "a"
    assert num_to_letters(1) == "b"
    assert num_to_letters(25) == "z"
    assert num_to_letters(26) == "aa"
    assert num_to_letters(27) == "ab"
    assert num_to_letters(51) == "az"
    assert num_to_letters(52) == "ba"
