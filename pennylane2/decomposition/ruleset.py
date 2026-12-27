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

"""Named collections of decomposition rules with optional fallbacks."""

from __future__ import annotations

from collections.abc import Callable, ValuesView
from html import escape
from typing import Literal, overload

from pennylane2.core.operator import Operator, Operator2

from .decomposition_rule import DecompCollection, DecompositionRule
from .utils import to_name


def _to_collection_if_not(rules):
    if isinstance(rules, DecompCollection):
        return rules
    return DecompCollection(rules)


class DecompRuleSet(dict):
    """A localized collection of decomposition rules.

    Args:
        mapping (dict or None): initial operator-to-rule collections
        name (str or None): name for the rule set
        fallback (DecompRuleSet or str or None): Rule set to use for operators without stored
            rules. Use ``"global"`` for the global registry.
        frozen (bool): whether the rule set is locked against modification.

    **Example**

    >>> ruleset = qp.decomposition.DecompRuleSet({qp.X: qp.list_decomps(qp.X)}, name="example")
    >>> [rule.name for rule in ruleset[qp.X]]
    ['to_rx', 'to_ppr']

    .. details::
        :title: Usage Details

        **Fallbacks**

        Sometimes you want to restrict the ruleset for particular operations, but leave generic
        operations to have access to their default rules. This can be done by setting a fallback.
        Even though the new ``ruleset`` itself doesn't have any rules registered, we get the
        globally registered rules out.

        >>> ruleset = qp.decomposition.DecompRuleSet(name="fallback_example", fallback="global")
        >>> ruleset[qp.X]
        DecompCollection([
            DecompositionRule(name=to_rx),
            DecompositionRule(name=to_ppr)
        ])

        **Freezing**

        A class can be locked to further modification by calling ``freeze()``. This can be done
        to prevent accidental modification later on. Any returned ``DecompCollection``'s will
        also be copies that will prevent the original ruleset from being accidentally mutated.

        >>> my_ruleset = qp.decomposition.DecompRuleSet(name="my_set")
        >>> my_ruleset.freeze()
        >>> my_ruleset.add_decomps(qp.X, *qp.list_decomps(qp.X))
        Traceback (most recent call last):
            ...
        ValueError: <DecompRuleSet: my_set, fallback=None, frozen=True> is frozen and can no longer be changed. Please create a new instance first.

        **Combining rulesets:**

        Rule sets can also be combined with addition and pruned with subtraction.

        >>> from pennylane2.decomposition import DecompRuleSet
        >>> rules1 = DecompRuleSet({qp.X: [qp.list_decomps(qp.X)[0]]}, name="set1")
        >>> rules2 = DecompRuleSet({qp.Y: [qp.list_decomps(qp.Y)[0]]}, name="set2")
        >>> combined = rules1 + rules2
        >>> print(combined)
        DecompRuleSet: set1+set2
        fallback=None, frozen=False
        PauliX:
            - to_rx
        PauliY:
            - to_ry_gp
        >>> print(combined - rules1)
        DecompRuleSet: set1+set2-set1
        fallback=None, frozen=False
        PauliY:
            - to_ry_gp

    """

    def __init__(
        self,
        mapping: None | dict[type[Operator] | str, DecompCollection] = None,
        name: str | None = None,
        fallback: None | DecompRuleSet | Literal["global"] = None,
        frozen: bool = False,
    ):
        if mapping is None:
            mapping = {}
        else:
            mapping = {to_name(op): _to_collection_if_not(rules) for op, rules in mapping.items()}
        super().__init__(mapping)
        self._name = name
        if fallback == "global":
            # potentially add global ruleset to this file?
            # pylint: disable=import-outside-toplevel
            from .global_registry import _decompositions_private

            fallback = _decompositions_private
        self._fallback = fallback
        self._frozen = frozen

    @property
    def name(self) -> str | None:
        """The name to use for this ruleset."""
        return self._name

    @property
    def frozen(self) -> bool:
        """Whether or not this class can be further modified."""
        return self._frozen

    def freeze(self) -> None:
        """Forbid further modifications to the rule set."""
        self._frozen = True

    def clear(self) -> None:
        """Remove all locally stored rules unless the set is frozen."""
        if self.frozen:
            raise ValueError(
                f"{self!r} is frozen and can no longer be changed. Please create a new instance first."
            )
        super().clear()

    def update(self, *args, **kwargs) -> None:
        """Update rule collections using the same normalization and freezing checks as assignment."""
        if self.frozen:
            raise ValueError(
                f"{self!r} is frozen and can no longer be changed. Please create a new instance first."
            )
        for op_name, rules in dict(*args, **kwargs).items():
            self[op_name] = rules

    def values(self) -> ValuesView[DecompCollection]:
        """Return a live view that yields copies of collections when the set is frozen."""
        return ValuesView(self)

    @property
    def fallback(self) -> None | DecompRuleSet:
        """Another ``DecompRuleSet`` to pull rules from if this one does not register any rules."""
        return self._fallback

    def update_fallback(
        self, new_fallback: None | DecompRuleSet | Literal["global"]
    ) -> DecompRuleSet:
        """Create a new rule set with a different fallback."""
        return DecompRuleSet(self, name=self.name, fallback=new_fallback, frozen=self._frozen)

    def __repr__(self):
        return f"<DecompRuleSet: {self._name}, fallback={self.fallback!r}, frozen={self._frozen}>"

    def __str__(self) -> str:
        sections = [
            f"DecompRuleSet: {self.name}",
            f"fallback={getattr(self.fallback, 'name', None)}, frozen={self.frozen}",
        ]
        if not self:
            return "\n".join([*sections, "No stored decomposition rules."])
        for op_name, rules in self.items():
            rule_names = "\n".join(f"    - {rule.name}" for rule in rules)
            contents = rule_names or "    No stored decomposition rules."
            sections.append(f"{op_name}:\n{contents}")
        return "\n".join(sections)

    def _repr_markdown_(self) -> str:
        sections = [
            f"### DecompRuleSet: {escape(str(self.name))}",
            f"fallback={getattr(self.fallback, 'name', None)}, frozen={self.frozen}",
        ]
        if not self:
            return "\n\n".join([*sections, "No stored decomposition rules."])
        sections.append(
            "<details><summary>All decomposition rules</summary>\n\n"
            '<div style="margin-left: 2em;">\n\n'
        )
        for op_name, rules in self.items():
            rule_names = "\n".join(f"<li>{escape(rule.name)}</li>" for rule in rules)
            contents = (
                f'<ul style="padding-left: 4em;">\n{rule_names}\n</ul>'
                if rules
                else "No stored decomposition rules."
            )
            sections.append(
                f"<details><summary>{escape(op_name)}</summary>\n\n{contents}\n\n</details>"
            )
        sections.append("</div>\n\n</details>")
        return "\n\n".join(sections)

    def __getitem__(self, key):
        name_key = to_name(key)
        if name_key in self:
            out = super().__getitem__(name_key)
            if self._frozen:
                return DecompCollection(out)
            return out
        if self._fallback is not None:
            out = self._fallback[name_key]
            return out.copy() if self._frozen else out
        if self._frozen:
            return DecompCollection()
        return self.setdefault(name_key, DecompCollection())

    def __setitem__(self, key, value):
        if self.frozen:
            raise ValueError(
                f"{self!r} is frozen and can no longer be changed. Please create a new instance first."
            )
        super().__setitem__(to_name(key), _to_collection_if_not(value))

    @overload
    def add_decomps(
        self, op_type: type[Operator2] | str
    ) -> Callable[[DecompositionRule], DecompositionRule]: ...
    @overload
    def add_decomps(self, op_type: type[Operator2] | str, *rules: DecompositionRule) -> None: ...
    def add_decomps(
        self, op_type: type[Operator] | str, *rules: DecompositionRule
    ) -> Callable[[DecompositionRule], DecompositionRule] | None:
        """Add decomposition rules directly or as a decorator.

        Args:
            op_type (str | type[Operator2]): the operator to register new rules for
            *rules (DecompositionRule): rules to add

        Returns:
            Callable or None: A decorator if no rules are supplied; otherwise, ``None``.

        **Example**

        This method can be used either as a decorator:

        .. code-block:: python

            my_ruleset = qp.decomposition.DecompRuleSet(name="my_set")

            @my_ruleset.add_decomps(qp.X)
            @qp.register_resources({qp.GlobalPhase: 1, qp.RX: 1}, name="to_rx")
            def paulix_to_rx(wires):
                qp.RX(np.pi, wires=wires)
                qp.GlobalPhase(-np.pi / 2)

        or inline with multiple rules:

        .. code-block:: python

            my_ruleset.add_decomps(qp.X, paulix_to_rx)

        """
        if self._frozen:
            raise ValueError(
                f"{self!r} is frozen and can no longer be changed. Please create a new instance first."
            )
        collection = self.setdefault(to_name(op_type), DecompCollection())
        if rules:
            collection.extend(rules)
            return None

        def add_decomps_decorator(rule):
            collection.append(rule)
            return rule

        return add_decomps_decorator

    def remove_decomps(self, op_type: type[Operator] | str, *rules: DecompositionRule | str):
        """Remove decomposition rules of an operator from this rule set, by rule or by name.

        Rules the set only sees through its fallback are copied into the set without the removed
        rules, so the fallback is left unchanged. An operator left with no rules is dropped, so it
        falls back.

        Raises:
            TypeError: if a rule is neither a ``DecompositionRule`` nor a string.
            ValueError: if no decomposition rule with a given name exists for ``op_type``.
        """
        if self._frozen:
            raise ValueError(
                f"{self!r} is frozen and can no longer be changed. Please create a new instance first."
            )
        op_name = to_name(op_type)
        if invalid := [r for r in rules if not isinstance(r, (str, DecompositionRule))]:
            raise TypeError(
                "Decomposition rules must be removed by DecompositionRule or by name, "
                f"got {invalid[0]!r}."
            )
        names = {r if isinstance(r, str) else r.name for r in rules}
        current = self[op_name]
        available = [rule.name for rule in current]
        if missing := sorted(names - set(available)):
            raise ValueError(
                f"Cannot find a decomposition rule named '{missing[0]}' for {op_name}. "
                f"Available decomposition rules: {available}."
            )
        remaining = [r for r in current if r.name not in names]
        if remaining:
            self[op_name] = DecompCollection(remaining)
        else:
            self.pop(op_name, None)

    def _copy(self, name: str | None) -> DecompRuleSet:
        """Copy the set and each of its own collections, keeping the fallback."""
        new = DecompRuleSet(name=name, fallback=self.fallback)
        for op_name, collection in self.items():
            new[op_name] = collection.copy()
        return new

    def __add__(self, other: DecompRuleSet) -> DecompRuleSet:
        """Return a new rule set with the rules of both sets, keeping this set's fallback.

        Where both sets hold a rule with the same name for an operator, this set's rule is kept.
        """
        new = self._copy(name=f"{self.name}+{other.name}")
        for op_name, collection in other.items():
            current = new.setdefault(op_name, DecompCollection())
            current.extend([rule for rule in collection if rule.name not in current])
        return new

    def __sub__(self, other: DecompRuleSet) -> DecompRuleSet:
        """Return a new rule set without the rules, matched by name, held by ``other``.

        Only operators this set holds itself are changed; operators it only sees through its
        fallback are left unchanged. An operator left with no rules is dropped, so it falls back.
        """
        new = self._copy(name=f"{self.name}-{other.name}")
        for op_name, collection in other.items():
            if op_name not in new:
                continue
            names = {rule.name for rule in collection}
            remaining = [r for r in new[op_name] if r.name not in names]
            if remaining:
                new[op_name] = DecompCollection(remaining)
            else:
                del new[op_name]
        return new
