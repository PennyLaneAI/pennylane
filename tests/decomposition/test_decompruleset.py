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

"""Unit tests for DecompRuleSet representations."""

import pytest

import pennylane2 as qp
from pennylane2.decomposition import DecompRuleSet, register_resources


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
