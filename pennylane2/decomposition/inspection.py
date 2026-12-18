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

"""Inspect decomposition circuits, gate counts, and measurement resources."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import pennylane2 as qp
from pennylane2.core import queuing
from pennylane2.core.operator import Operator, abstractify

from .decomposition_rule import DecompositionRule
from .global_registry import list_decomps
from .resources import CompressedResourceOp, _gate_count_dict_to_str
from .utils import _get_decomp_args


class _DecompInfo:  # pylint: disable=too-few-public-methods
    """A data structure that stores a decomposition rule and an operator for inspectability."""

    def __init__(self, op: Operator, rule: DecompositionRule, num_work_wires: int | None) -> None:
        self._op = op
        self._rule = rule
        self._decomp_args = _get_decomp_args(op)
        self._conditions_met = rule.is_applicable(**self._decomp_args[0])
        self._work_wire_spec = rule.get_work_wire_spec(**self._decomp_args[0])
        n_work_wires = self._work_wire_spec.total
        self._enough_work_wires = num_work_wires is None or n_work_wires <= num_work_wires
        self._num_work_wires = num_work_wires

    def __str__(self) -> str:
        if not self._conditions_met:
            return "Not applicable (provided operator instance does not meet all conditions for this rule)."
        if not self._enough_work_wires:
            req = self._work_wire_spec.total
            avail = self._num_work_wires
            return f"Insufficient work wires: requires {req} but only {avail} available."
        if self._rule.resource_only:
            return self._gate_counts_and_allocations
        return self._circuit_drawing + "\n" + self._gate_counts_and_allocations

    def _repr_markdown_(self) -> str:
        """The string representation of this rule in Markdown format."""
        if not self._conditions_met:
            return "_Not applicable (provided operator instance does not meet all conditions for this rule)._"
        if not self._enough_work_wires:
            req = self._work_wire_spec.total
            avail = self._num_work_wires
            return f"_Insufficient work wires: requires {req} but only {avail} available._"
        if self._rule.resource_only:
            return self._gate_counts_and_allocations_md
        circuit_drawing = "```\n" + self._circuit_drawing + "\n```"
        gate_counts_title = "Gate Counts and Wire Allocations"
        return (
            circuit_drawing
            + "\n"
            + f"<details><summary>{gate_counts_title}</summary>\n\n"
            + f"{self._gate_counts_and_allocations_md}\n</details>"
        )

    @property
    def _circuit_drawing(self) -> str:
        """The circuit drawing of this decomposition rule."""
        _, args, kwargs = _get_decomp_args(self._op)
        assert self._conditions_met and self._enough_work_wires
        return qp.draw(self._rule)(*args, **kwargs)

    @property
    def _name(self) -> str:
        """The name of the decomposition rule."""
        return self._rule.name

    @property
    def _gate_counts_and_allocations(self) -> str:
        """Declared counts, with actual counts and allocations when implemented."""
        assert self._conditions_met and self._enough_work_wires
        estimated_count = self._rule.compute_resources(**self._decomp_args[0]).gate_counts
        if self._rule.resource_only:
            return f"Estimated Gate Count: {_gate_count_dict_to_str(estimated_count)}"
        actual_count, allocations = _count_gates(self._op, self._rule)
        gate_count_str = self._get_gate_count_str(estimated_count, actual_count)
        if allocations:
            gate_count_str += f"\nWire Allocations: {allocations}"
        return gate_count_str

    @property
    def _gate_counts_and_allocations_md(self) -> str:
        """Declared counts and any implementation counts and allocations in Markdown."""
        assert self._conditions_met and self._enough_work_wires
        estimated_count = self._rule.compute_resources(**self._decomp_args[0]).gate_counts
        if self._rule.resource_only:
            return self._make_table(list(estimated_count.items()), ("Gate", "Estimated"))
        actual_count, allocations = _count_gates(self._op, self._rule)
        gate_count_str = self._get_gate_count_markdown(estimated_count, actual_count)
        if allocations:
            entries = list(allocations.items())
            gate_count_str += "\n\n" + self._make_table(entries, ("Wire Type", "Num Allocated"))
        return gate_count_str

    def _get_gate_count_str(self, estimated_count, actual_count) -> str:
        """Get the section of the string that specifies the gate count."""
        estimated_count = {k: v for k, v in estimated_count.items() if v > 0}
        estimated_str = _gate_count_dict_to_str(estimated_count)
        if estimated_count == actual_count:
            return f"Gate Count: {estimated_str}"
        actual_str = _gate_count_dict_to_str(actual_count)
        return f"Estimated Gate Count: {estimated_str}\nActual Gate Count: {actual_str}"

    def _get_gate_count_markdown(self, estimated_count, actual_count) -> str:
        """Get the section of the string that specifies the gate count."""
        estimated_count = {k: v for k, v in estimated_count.items() if v > 0}
        if estimated_count == actual_count:
            entries = list(estimated_count.items())
            return self._make_table(entries, ("Gate", "Count"))
        all_ops = set(estimated_count.keys()) | set(actual_count.keys())
        entries = [(op, estimated_count.get(op, 0), actual_count.get(op, 0)) for op in all_ops]
        return self._make_table(entries, ("Gate", "Estimated", "Actual"))

    def _make_table(self, entries: Sequence[tuple], columns: Sequence[str]) -> str:
        column_str = " | ".join(columns)
        header_line = " | ".join((":---",) * len(columns))
        header = f"| {column_str} |\n| {header_line} |\n"
        lines = []
        entries = sorted(tuple(str(x) for x in entry) for entry in entries)
        for entry in entries:
            line_str = " | ".join(str(s) for s in entry)
            lines.append(f"| {line_str} |")
        return header + "\n".join(lines)

    @property
    def _is_applicable(self) -> bool:
        """Whether the decomposition rule is applicable."""
        return not self._rule.resource_only and self._conditions_met and self._enough_work_wires


class _DecompInfoCollection:
    """A collection of _DecompInfo."""

    def __init__(
        self,
        rule_infos: Sequence[_DecompInfo],
        show_not_applicable: bool = True,
    ) -> None:
        self._n_rules_original = len(rule_infos)
        indexed_rule_infos = enumerate(rule_infos)
        self._show_not_applicable = show_not_applicable
        if not show_not_applicable:
            # pylint: disable-next=protected-access
            indexed_rule_infos = filter(lambda p: p[1]._is_applicable, indexed_rule_infos)
        self._rules = list(indexed_rule_infos)

    def _title(self, index, rule) -> str:
        return f"Decomposition {index} (name: {rule._name})"  # pylint: disable=protected-access

    def _title_md(self, index, rule) -> str:
        # pylint: disable-next=protected-access
        return f"#### Decomposition {index} (name: {rule._name})"

    def __str__(self) -> str:
        if not self._n_rules_original:
            return "No available decomposition rules."
        if not self._rules:
            return "No applicable decomposition rules (non-applicable rules are excluded)."
        return "\n\n".join(f"{self._title(i, rule)}\n{rule}" for i, rule in self._rules)

    def _repr_markdown_(self) -> str:
        if not self._n_rules_original:
            return "No available decomposition rules."
        if not self._rules:
            return "No applicable decomposition rules (non-applicable rules are excluded)."
        # pylint: disable-next=protected-access
        lines = (f"{self._title_md(i, d)}\n\n{d._repr_markdown_()}" for i, d in self._rules)
        return "\n\n---\n\n".join(lines).rstrip("\n")

    def __repr__(self) -> str:
        return self.__str__()


def inspect_decomps(
    op: Operator,
    *rules: str | DecompositionRule,
    show_not_applicable: bool = True,
    num_work_wires: int | None = None,
) -> _DecompInfoCollection:
    """Inspect the decomposition rules of an operator.

    Takes an operator instance and displays how the operator is decomposed
    using different decomposition rules.

    Args:
        op (Operator): the operator instance whose decomposition rules will be inspected.
        *rules (str or DecompositionRule): the decomposition rules to inspect. Accepts instances
            of the ``DecompositionRule`` class or rule names (str) that represent the decomposition
            rules registered with the type of ``op``. If none are provided, all available rules
            will be displayed.
        show_not_applicable (bool): if True (the default), all decomposition rules, including
            those that are not applicable to the specific operator instance (e.g., due to constraints
            on the number of wires), are displayed.
            Resource-only rules display their declared gate counts without a circuit and are
            excluded when this is False because they have no executable decomposition.
        num_work_wires (int or None): the maximum number of available work wires for dynamic allocation.
            Decomposition rules that allocate more wires than are available will be marked as
            "Not applicable" (and excluded if ``show_not_applicable=False``). Defaults to ``None``,
            which puts no constraint on the maximum number of work wires.

    Returns:
        a displayable object with information about decomposition rules.

    **Example**

    By default, this function displays all available decomposition rules for an operator.

    >>> qp.inspect_decomps(qp.CRX(0.5, wires=[0, 1]))
    Decomposition 0 (name: to_rx_cz)
    0: ───────────╭●────────────╭●─┤
    1: ──RX(0.25)─╰Z──RX(-0.25)─╰Z─┤
    Gate Count: {CZ: 2, RX: 2}
    <BLANKLINE>
    Decomposition 1 (name: to_rz_ry)
    0: ─────────────────────╭●────────────╭●────────────┤
    1: ──RZ(1.57)──RY(0.25)─╰X──RY(-0.25)─╰X──RZ(-1.57)─┤
    Gate Count: {CNOT: 2, RY: 2, RZ: 2}
    <BLANKLINE>
    Decomposition 2 (name: to_h_crz)
    0: ────╭●───────────┤
    1: ──H─╰RZ(0.50)──H─┤
    Gate Count: {CRZ: 1, Hadamard: 2}
    <BLANKLINE>
    Decomposition 3 (name: to_paulirot)
    0: ───────────╭RZX(-0.25)─┤
    1: ──RX(0.25)─╰RZX(-0.25)─┤
    Gate Count: {PauliRot(theta=AbstractArray((), float64, weak_type=True), pauli_word=X, wires=AbstractWires(1)): 1, PauliRot(theta=AbstractArray((), float64, weak_type=True), pauli_word=ZX, wires=AbstractWires(2)): 1}

    For each decomposition rule, the output includes its name, circuit diagram, gate
    count, and wire allocation (if any). Alternatively, you can inspect a single
    decomposition rule by passing its name.

    >>> qp.inspect_decomps(qp.CRX(0.5, wires=[0, 1]), "to_h_crz")
    Decomposition 0 (name: to_h_crz)
    0: ────╭●───────────┤
    1: ──H─╰RZ(0.50)──H─┤
    Gate Count: {CRZ: 1, Hadamard: 2}

    Or use this tool to inspect a custom decomposition rule:

    .. code-block:: python

        @qp.register_resources({qp.CNOT: 1, qp.H: 2}, name="my_cz")
        def my_cz(wires, **_):
            qp.H(wires[1])
            qp.CNOT(wires)
            qp.H(wires[1])

    >>> qp.inspect_decomps(qp.CZ([0, 1]), my_cz)
    Decomposition 0 (name: my_cz)
    0: ────╭●────┤
    1: ──H─╰X──H─┤
    Gate Count: {CNOT: 1, Hadamard: 2}

    """

    if isinstance(op, type) and issubclass(op, Operator):
        raise TypeError(
            "The inspect_decomps function takes a concrete operator instance as its "
            "first argument, not an operator type."
        )

    display_rules = list_decomps(op)

    if rules:
        display_rules = [display_rules[rule] if isinstance(rule, str) else rule for rule in rules]

    rule_infos = [_DecompInfo(op, rule, num_work_wires) for rule in display_rules]
    return _DecompInfoCollection(rule_infos, show_not_applicable)


def _count_gates(op: Operator, rule: DecompositionRule) -> tuple[dict, dict]:
    """Count the gates that a decomposition rule produced."""

    _, args, kwargs = _get_decomp_args(op)
    with queuing.AnnotatedQueue() as q:
        rule(*args, **kwargs)

    actual_gate_counts = defaultdict(int)
    allocations = defaultdict(int)
    for _op in q.queue:
        if isinstance(_op, qp.ops.Conditional):
            _op = _op.base
        if isinstance(_op, qp.allocation.Allocate):
            allocations[str(_op.state)] += len(_op.wires)
            continue
        if isinstance(_op, qp.allocation.Deallocate):
            continue
        op_rep = abstractify(_op)
        actual_gate_counts[op_rep] += 1

    return dict(actual_gate_counts), dict(allocations)


def _is_measurement(resource_op) -> bool:
    """Whether a resource key represents a mid-circuit or Pauli-product measurement."""
    op_type = (
        resource_op.op_type if isinstance(resource_op, CompressedResourceOp) else type(resource_op)
    )
    return issubclass(op_type, (qp.ops.MidMeasure, qp.ops.PauliMeasure))


def _decomp_contains_mcm(rule, params):
    if not rule.is_applicable(**params):
        return False
    resources = rule.compute_resources(**params).gate_counts
    return any(_is_measurement(resource_op) for resource_op in resources)
