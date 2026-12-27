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

"""Unit tests for DecompRuleSet."""

# pylint: disable=protected-access

import pytest

import pennylane2 as qp
from pennylane2.decomposition import DecompCollection, DecompRuleSet, register_resources


@pytest.fixture(name="rules")
def fixture_rules():
    """Three distinct, named rules for exercising rule-set operations."""

    def decomposition(wires):
        qp.X(wires=wires)

    return tuple(
        register_resources({qp.X: 1}, decomposition, name=name)
        for name in ("first", "second", "third")
    )


class TestDecompRuleSet:
    """Construction, lookup, fallback, and freezing behaviour."""

    def test_defaults(self):
        """A new set is empty, mutable, unnamed, and has no fallback."""
        ruleset = DecompRuleSet()
        assert not ruleset
        assert ruleset.name is None
        assert ruleset.fallback is None
        assert not ruleset.frozen

    @pytest.mark.parametrize("collection_type", [list, tuple, DecompCollection])
    def test_initial_collections(self, collection_type, rules):
        """Initial rule sequences become name-addressable collections in order."""
        ruleset = DecompRuleSet({qp.X: collection_type(rules)}, name="example")

        assert ruleset.name == "example"
        assert list(ruleset) == ["PauliX"]
        assert isinstance(ruleset[qp.X], DecompCollection)
        assert list(ruleset[qp.X]) == list(rules)
        assert ruleset[qp.X]["second"] is rules[1]

    @pytest.mark.parametrize("op_key", [qp.X, "X", "PauliX"])
    def test_operator_keys(self, op_key, rules):
        """Operator types and aliases address the same stored collection."""
        ruleset = DecompRuleSet({op_key: rules})
        assert list(ruleset) == ["PauliX"]
        assert ruleset[op_key] is ruleset[qp.X]
        assert list(ruleset["X"]) == list(rules)

    def test_initial_mapping_is_not_modified(self, rules):
        """Adding or replacing entries does not change the constructor's input mapping."""
        mapping = {qp.X: list(rules)}
        ruleset = DecompRuleSet(mapping)
        ruleset[qp.Y] = [rules[0]]
        ruleset[qp.X] = [rules[1]]

        assert list(mapping) == [qp.X]
        assert mapping[qp.X] == list(rules)

    def test_missing_operator_creates_mutable_collection(self, rules):
        """A missing operator without a fallback can be populated through lookup."""
        ruleset = DecompRuleSet()
        collection = ruleset[qp.X]
        assert isinstance(collection, DecompCollection)
        assert not collection

        collection.append(rules[0])
        assert ruleset["X"] is collection
        assert list(ruleset[qp.X]) == [rules[0]]

    def test_fallback_chain_and_local_override(self, rules):
        """Local rules replace fallback rules, and missing operators traverse the chain."""
        last = DecompRuleSet({qp.X: [rules[0]], qp.Y: [rules[1]]})
        fallback = DecompRuleSet({qp.X: [rules[2]]}, fallback=last)
        ruleset = DecompRuleSet({qp.X: [rules[1]]}, fallback=fallback)

        assert ruleset.fallback is fallback
        assert list(ruleset[qp.X]) == [rules[1]]
        assert list(ruleset[qp.Y]) == [rules[1]]
        assert list(fallback[qp.X]) == [rules[2]]
        assert list(ruleset) == ["PauliX"]
        assert list(fallback) == ["PauliX"]

    def test_global_fallback(self):
        """The global fallback supplies registered rules without storing local entries."""
        ruleset = DecompRuleSet(fallback="global")
        assert ruleset.fallback.name == "global"
        assert list(ruleset[qp.X]) == list(qp.list_decomps(qp.X))
        assert not ruleset

    @pytest.mark.parametrize("fallback_kind", ["none", "custom", "global"])
    @pytest.mark.parametrize("frozen", [False, True])
    def test_update_fallback(self, fallback_kind, frozen, rules):
        """Changing a fallback returns a new set while preserving its name, rules, and lock."""
        original_fallback = DecompRuleSet({qp.Y: [rules[1]]})
        new_fallback = {
            "none": None,
            "custom": DecompRuleSet({qp.Y: [rules[2]]}),
            "global": "global",
        }[fallback_kind]
        ruleset = DecompRuleSet(
            {qp.X: [rules[0]]}, name="example", fallback=original_fallback, frozen=frozen
        )

        updated = ruleset.update_fallback(new_fallback)

        assert updated is not ruleset
        assert updated.name == "example"
        assert updated.frozen is frozen
        assert list(updated[qp.X]) == [rules[0]]
        assert ruleset.fallback is original_fallback
        if fallback_kind == "global":
            assert updated.fallback.name == "global"
            assert list(updated[qp.Y]) == list(qp.list_decomps(qp.Y))
        else:
            assert updated.fallback is new_fallback

    @pytest.mark.parametrize("initially_frozen", [False, True])
    def test_frozen_lookup_returns_copies(self, initially_frozen, rules):
        """Collections retrieved from a frozen set cannot mutate its stored rules."""
        ruleset = DecompRuleSet({qp.X: [rules[0]]}, frozen=initially_frozen)
        if not initially_frozen:
            ruleset.freeze()

        collection = ruleset[qp.X]
        collection.append(rules[1])

        assert ruleset.frozen
        assert list(collection) == list(rules[:2])
        assert list(ruleset[qp.X]) == [rules[0]]
        assert collection is not ruleset[qp.X]

    def test_frozen_missing_lookup_does_not_add_entries(self, rules):
        """Missing lookups on a frozen set return detached empty collections."""
        ruleset = DecompRuleSet(frozen=True)
        collection = ruleset[qp.X]
        collection.append(rules[0])

        assert not ruleset
        assert not ruleset[qp.X]

    def test_frozen_fallback_lookup_returns_copy(self, rules):
        """A frozen view does not expose its mutable fallback collection."""
        fallback = DecompRuleSet({qp.X: [rules[0]]})
        ruleset = DecompRuleSet(fallback=fallback, frozen=True)
        collection = ruleset[qp.X]
        collection.append(rules[1])

        assert list(fallback[qp.X]) == [rules[0]]
        assert list(ruleset[qp.X]) == [rules[0]]
        assert not ruleset


class TestDecompRuleSetDictMethods:
    """Dictionary methods preserve rule-set invariants and respect freezing."""

    def test_clear(self, rules):
        """Clearing removes local rules while retaining metadata and the fallback."""
        fallback = DecompRuleSet({qp.X: [rules[1]]})
        ruleset = DecompRuleSet({qp.X: [rules[0]]}, name="example", fallback=fallback)

        assert ruleset.clear() is None

        assert not ruleset
        assert ruleset.name == "example"
        assert ruleset.fallback is fallback
        assert list(ruleset[qp.X]) == [rules[1]]
        assert list(fallback[qp.X]) == [rules[1]]

    @pytest.mark.parametrize("initially_frozen", [False, True])
    def test_frozen_clear(self, initially_frozen, rules):
        """A frozen set cannot be cleared, regardless of how it was frozen."""
        ruleset = DecompRuleSet({qp.X: [rules[0]]}, frozen=initially_frozen)
        if not initially_frozen:
            ruleset.freeze()

        with pytest.raises(ValueError, match="is frozen and can no longer be changed"):
            ruleset.clear()

        assert list(ruleset[qp.X]) == [rules[0]]

    def test_update_mapping_and_keywords(self, rules):
        """Updates normalize operator keys and replace collections, like assignment."""
        ruleset = DecompRuleSet({qp.X: [rules[0]]})

        assert ruleset.update({qp.X: rules[1:]}, Y=[rules[0]]) is None

        assert list(ruleset) == ["PauliX", "PauliY"]
        assert isinstance(ruleset[qp.X], DecompCollection)
        assert list(ruleset[qp.X]) == list(rules[1:])
        assert isinstance(ruleset[qp.Y], DecompCollection)
        assert list(ruleset[qp.Y]) == [rules[0]]

    def test_update_iterable(self, rules):
        """Updates accept key-value iterables and apply keyword entries last."""
        ruleset = DecompRuleSet()
        ruleset.update([("X", [rules[0]]), (qp.Y, (rules[1],))], X=[rules[2]])

        assert list(ruleset) == ["PauliX", "PauliY"]
        assert list(ruleset[qp.X]) == [rules[2]]
        assert list(ruleset[qp.Y]) == [rules[1]]
        assert ruleset.update() is None
        assert list(ruleset[qp.X]) == [rules[2]]

    @pytest.mark.parametrize("initially_frozen", [False, True])
    @pytest.mark.parametrize("empty", [False, True])
    def test_frozen_update(self, initially_frozen, empty, rules):
        """Frozen sets reject updates, including updates with no entries."""
        ruleset = DecompRuleSet({qp.X: [rules[0]]}, frozen=initially_frozen)
        if not initially_frozen:
            ruleset.freeze()

        with pytest.raises(ValueError, match="is frozen and can no longer be changed"):
            ruleset.update({} if empty else {qp.Y: [rules[1]]})

        assert list(ruleset) == ["PauliX"]
        assert list(ruleset[qp.X]) == [rules[0]]

    def test_mutable_values_view(self, rules):
        """Values remain a live view of mutable collections in insertion order."""
        ruleset = DecompRuleSet({qp.X: [rules[0]]})
        values = ruleset.values()
        next(iter(values)).append(rules[1])
        ruleset[qp.Y] = [rules[2]]

        assert len(values) == 2
        assert [list(collection) for collection in values] == [list(rules[:2]), [rules[2]]]
        assert list(ruleset[qp.X]) == list(rules[:2])

    @pytest.mark.parametrize("initially_frozen", [False, True])
    def test_frozen_values_view(self, initially_frozen, rules):
        """Values yield copies even when the view was obtained before freezing."""
        ruleset = DecompRuleSet({qp.X: [rules[0]], qp.Y: [rules[1]]}, frozen=initially_frozen)
        values = ruleset.values()
        if not initially_frozen:
            ruleset.freeze()

        for collection in values:
            collection.append(rules[2])

        assert len(values) == 2
        assert [list(collection) for collection in values] == [[rules[0]], [rules[1]]]
        assert list(ruleset[qp.X]) == [rules[0]]
        assert list(ruleset[qp.Y]) == [rules[1]]


class TestDecompRuleSetRegistration:
    """Inline, decorator, and assignment registration."""

    def test_add_multiple_rules(self, rules):
        """Inline registration appends rules in order and preserves existing ones."""
        ruleset = DecompRuleSet({qp.X: [rules[0]]})
        assert ruleset.add_decomps("X", *rules[1:]) is None
        assert list(ruleset[qp.X]) == list(rules)

    def test_add_rule_decorator(self):
        """The registration decorator preserves the decorated rule's identity."""
        ruleset = DecompRuleSet()

        @ruleset.add_decomps(qp.X)
        @register_resources({qp.X: 1})
        def custom_rule(wires):
            qp.X(wires=wires)

        assert ruleset[qp.X]["custom_rule"] is custom_rule

    def test_duplicate_rule_identity_is_idempotent(self, rules):
        """Registering the same rule again does not duplicate it."""
        ruleset = DecompRuleSet({qp.X: [rules[0]]})
        ruleset.add_decomps(qp.X, rules[0])
        assert list(ruleset[qp.X]) == [rules[0]]

    def test_conflicting_rule_name_is_rejected(self, rules):
        """Distinct rules cannot share a name within one operator's collection."""
        duplicate = register_resources({}, lambda: None, name=rules[0].name)
        ruleset = DecompRuleSet({qp.X: [rules[0]]})

        with pytest.raises(ValueError, match="first already exists"):
            ruleset.add_decomps(qp.X, duplicate)
        assert list(ruleset[qp.X]) == [rules[0]]

    @pytest.mark.parametrize("collection_type", [list, tuple, DecompCollection])
    def test_assignment_replaces_collection(self, collection_type, rules):
        """Assignment normalizes operator names and replaces rather than appends rules."""
        ruleset = DecompRuleSet({qp.X: [rules[0]]})
        ruleset["X"] = collection_type(rules[1:])

        assert list(ruleset) == ["PauliX"]
        assert isinstance(ruleset[qp.X], DecompCollection)
        assert list(ruleset[qp.X]) == list(rules[1:])

    def test_freeze_rejects_assignment(self, rules):
        """Freezing an existing set prevents replacing its collections."""
        ruleset = DecompRuleSet({qp.X: [rules[0]]})
        ruleset.freeze()

        with pytest.raises(ValueError, match="is frozen and can no longer be changed"):
            ruleset[qp.X] = [rules[1]]
        assert list(ruleset[qp.X]) == [rules[0]]


class TestDecompRuleSetRemoval:
    """Removing rules locally and from fallback-backed lookups."""

    @pytest.mark.parametrize("by_name", [False, True])
    def test_remove_rule(self, by_name, rules):
        """Rules can be removed by instance or public name without reordering survivors."""
        ruleset = DecompRuleSet({qp.X: rules})
        ruleset.remove_decomps(qp.X, rules[1].name if by_name else rules[1])

        assert list(ruleset[qp.X]) == [rules[0], rules[2]]

    def test_remove_multiple_rules(self, rules):
        """One call accepts a mixture of rule instances and names."""
        ruleset = DecompRuleSet({qp.X: rules})
        ruleset.remove_decomps("X", rules[0], rules[2].name)
        assert list(ruleset[qp.X]) == [rules[1]]

    def test_remove_fallback_rule_creates_local_override(self, rules):
        """Removing fallback rules creates local survivors without changing the fallback."""
        fallback = DecompRuleSet({qp.X: rules})
        ruleset = DecompRuleSet(fallback=fallback)
        ruleset.remove_decomps(qp.X, rules[1])

        assert list(ruleset) == ["PauliX"]
        assert list(ruleset[qp.X]) == [rules[0], rules[2]]
        assert list(fallback[qp.X]) == list(rules)

    @pytest.mark.parametrize("use_fallback", [False, True])
    def test_remove_last_local_rule_drops_operator(self, use_fallback, rules):
        """Dropping the last local rule exposes a fallback or leaves the operator absent."""
        fallback = DecompRuleSet({qp.X: [rules[1]]}) if use_fallback else None
        ruleset = DecompRuleSet({qp.X: [rules[0]]}, fallback=fallback)
        ruleset.remove_decomps(qp.X, rules[0])

        assert "PauliX" not in ruleset
        assert list(ruleset[qp.X]) == ([rules[1]] if use_fallback else [])

    @pytest.mark.parametrize("invalid", [None, 1, qp.X])
    def test_invalid_rule_type(self, invalid, rules):
        """Invalid arguments fail before removing any valid rule in the same call."""
        ruleset = DecompRuleSet({qp.X: rules})
        with pytest.raises(TypeError, match="must be removed by DecompositionRule or by name"):
            ruleset.remove_decomps(qp.X, rules[0], invalid)
        assert list(ruleset[qp.X]) == list(rules)

    def test_unknown_rule_name(self, rules):
        """Missing names report available rules without partially removing known names."""
        ruleset = DecompRuleSet({qp.X: rules})
        with pytest.raises(ValueError, match="Cannot find a decomposition rule named 'missing'"):
            ruleset.remove_decomps(qp.X, rules[0], "missing")
        assert list(ruleset[qp.X]) == list(rules)


class TestDecompRuleSetArithmetic:
    """Combining and pruning sets without mutating their inputs."""

    @pytest.mark.parametrize("frozen", [False, True])
    def test_addition(self, frozen, rules):
        """Addition keeps left-hand name conflicts and fallback, and copies collections."""
        duplicate = register_resources({}, lambda: None, name=rules[0].name)
        fallback = DecompRuleSet(name="left fallback")
        left = DecompRuleSet({qp.X: [rules[0]]}, name="left", fallback=fallback, frozen=frozen)
        right = DecompRuleSet(
            {qp.X: [duplicate, rules[1]], qp.Y: [rules[2]]},
            name="right",
            fallback=DecompRuleSet(name="right fallback"),
            frozen=frozen,
        )

        combined = left + right

        assert combined.name == "left+right"
        assert combined.fallback is fallback
        assert not combined.frozen
        assert list(combined[qp.X]) == list(rules[:2])
        assert combined[qp.X][0] is rules[0]
        assert list(combined[qp.Y]) == [rules[2]]
        combined[qp.X].append(rules[2])
        combined[qp.Y].append(rules[0])
        assert list(left[qp.X]) == [rules[0]]
        assert list(right[qp.X]) == [duplicate, rules[1]]
        assert list(right[qp.Y]) == [rules[2]]
        assert "PauliY" not in left

    @pytest.mark.parametrize("frozen", [False, True])
    def test_subtraction(self, frozen, rules):
        """Subtraction matches names, leaves fallback-only operators, and copies survivors."""
        duplicate = register_resources({}, lambda: None, name=rules[0].name)
        fallback = DecompRuleSet({qp.Y: [rules[0]], qp.Z: [rules[1]]})
        left = DecompRuleSet(
            {qp.X: rules[:2], qp.Y: [rules[2]]}, name="left", fallback=fallback, frozen=frozen
        )
        right = DecompRuleSet(
            {qp.X: [duplicate], qp.Y: [rules[2]], qp.Z: [rules[1]]}, name="right", frozen=frozen
        )

        remaining = left - right

        assert remaining.name == "left-right"
        assert remaining.fallback is fallback
        assert not remaining.frozen
        assert list(remaining) == ["PauliX"]
        assert list(remaining[qp.X]) == [rules[1]]
        assert list(remaining[qp.Y]) == [rules[0]]
        assert list(remaining[qp.Z]) == [rules[1]]
        remaining[qp.X].append(rules[2])
        assert list(left[qp.X]) == list(rules[:2])
        assert list(left[qp.Y]) == [rules[2]]
        assert list(right[qp.X]) == [duplicate]
        assert list(fallback[qp.Y]) == [rules[0]]


class TestDecompRuleSetString:
    """Tests the plain-text representation of stored decomposition rules."""

    @pytest.mark.parametrize("frozen", [False, True])
    def test_stored_rule_names(self, frozen):
        """Names appear verbatim in indented lists without evaluating or expanding fallbacks."""

        @register_resources({}, name="first<&>")
        def first():
            raise AssertionError("Displaying a rule must not evaluate it.")

        @register_resources({}, name="second")
        def second():
            raise AssertionError("Displaying a rule must not evaluate it.")

        fallback = DecompRuleSet({"FallbackOp": [first]}, name="fallback")
        ruleset = DecompRuleSet(
            {"Operator<&>": [first, second], "EmptyOp": []},
            name="example<&>",
            fallback=fallback,
            frozen=frozen,
        )

        assert str(ruleset) == (
            "DecompRuleSet: example<&>\n"
            f"fallback=fallback, frozen={frozen}\n"
            "Operator<&>:\n"
            "    - first<&>\n"
            "    - second\n"
            "EmptyOp:\n"
            "    No stored decomposition rules."
        )
        assert list(ruleset) == ["Operator<&>", "EmptyOp"]

    def test_empty(self):
        """An empty set identifies its metadata without listing fallback rules."""
        ruleset = DecompRuleSet(name="empty", fallback="global")
        assert str(ruleset) == (
            "DecompRuleSet: empty\n"
            "fallback=global, frozen=False\n"
            "No stored decomposition rules."
        )
        assert not ruleset

    def test_compact_repr_and_frozen_errors(self):
        """Nested repr and frozen-set errors retain the compact representation."""
        fallback = DecompRuleSet(name="fallback")
        ruleset = DecompRuleSet(name="example", fallback=fallback, frozen=True)
        expected = (
            "<DecompRuleSet: example, "
            "fallback=<DecompRuleSet: fallback, fallback=None, frozen=False>, frozen=True>"
        )
        assert repr(ruleset) == expected
        for method in (ruleset.add_decomps, ruleset.remove_decomps):
            with pytest.raises(ValueError) as exc:
                method(qp.X)
            assert str(exc.value) == (
                f"{expected} is frozen and can no longer be changed. "
                "Please create a new instance first."
            )


class TestDecompRuleSetMarkdown:
    """Tests the notebook representation of stored decomposition rules."""

    @pytest.mark.parametrize("frozen", [False, True])
    def test_operator_sections_with_rule_names(self, frozen):
        """Each collapsed operator section lists rule names without source code."""
        rules = qp.list_decomps(qp.CRX)
        ruleset = DecompRuleSet(
            {qp.CRX: rules, qp.X: qp.list_decomps(qp.X)}, name="example", frozen=frozen
        )
        before = list(ruleset.items())

        markdown = ruleset._repr_markdown_()

        assert markdown.startswith(
            "### DecompRuleSet: example\n\n"
            f"fallback=None, frozen={frozen}\n\n"
            "<details><summary>All decomposition rules</summary>\n\n"
            '<div style="margin-left: 2em;">\n\n'
        )
        assert "<details><summary>CRX</summary>" in markdown
        assert "<details><summary>PauliX</summary>" in markdown
        for collection in ruleset.values():
            for rule in collection:
                assert f"<li>{rule.name}</li>" in markdown
                assert str(rule) not in markdown
        assert markdown.count("<details>") == markdown.count("</details>") == len(ruleset) + 1
        assert markdown.endswith("</details>\n\n</div>\n\n</details>")
        assert markdown.count('<ul style="padding-left: 4em;">') == len(ruleset)
        assert markdown.count("</ul>") == len(ruleset)
        assert markdown.count("<li>") == sum(len(collection) for collection in ruleset.values())
        assert "<details open" not in markdown
        assert list(ruleset.items()) == before

    def test_empty_and_fallback(self):
        """Fallback rules are not displayed as rules stored in this set."""
        fallback = DecompRuleSet({qp.X: qp.list_decomps(qp.X)}, name="fallback")
        ruleset = DecompRuleSet(name="empty", fallback=fallback)

        assert ruleset._repr_markdown_() == (
            "### DecompRuleSet: empty\n\n"
            "fallback=fallback, frozen=False\n\n"
            "No stored decomposition rules."
        )
        ruleset.add_decomps(qp.CRX, *qp.list_decomps(qp.CRX))
        markdown = ruleset._repr_markdown_()
        assert "<summary>CRX</summary>" in markdown
        assert "<summary>PauliX</summary>" not in markdown
        assert list(ruleset) == ["CRX"]

    def test_empty_operator_collection(self):
        """An explicitly stored empty collection has a readable section."""
        ruleset = DecompRuleSet({"CustomOp": []})

        assert (
            "<details><summary>CustomOp</summary>\n\n"
            "No stored decomposition rules.\n\n</details>"
        ) in ruleset._repr_markdown_()

    def test_escape_labels(self):
        """Names containing HTML characters display as text."""

        @register_resources({}, name="rule<&>")
        def custom_rule():
            raise AssertionError("Displaying a rule must not evaluate it.")

        ruleset = DecompRuleSet({"Operator<&>": [custom_rule]}, name="set<&>")
        markdown = ruleset._repr_markdown_()

        assert "DecompRuleSet: set&lt;&amp;&gt;" in markdown
        assert "<summary>Operator&lt;&amp;&gt;</summary>" in markdown
        assert "<li>rule&lt;&amp;&gt;</li>" in markdown
        assert str(custom_rule) not in markdown
