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

"""Register, select, and locally manage global decomposition rules."""

from __future__ import annotations

import re
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import singledispatch

from pennylane2.core.operator import Operator, Operator1, Operator2

from .decomposition_rule import DecompCollection, DecompositionRule
from .utils import to_name

_decompositions_private = defaultdict(DecompCollection)
"""dict[str, DecompCollection]: A dictionary mapping operator names to decomposition rules."""

_decompositions_var = ContextVar("_decompositions", default=_decompositions_private)

_fixed_decomps_private = {}
"""dict[str, DecompositionRule]: A dictionary mapping operators a unique decomposition rule."""

_fixed_decomps_var = ContextVar("_fixed_decomps", default=_fixed_decomps_private)

_excluded_decomps_private = {}
"""dict[str, frozenset[str]]: A dictionary mapping operator names to excluded rule names."""

_excluded_decomps_var = ContextVar("_excluded_decomps", default=_excluded_decomps_private)


def add_decomps(op_type: type[Operator | Operator2] | str, *decomps: DecompositionRule) -> None:
    """Globally registers new decomposition rules with an operator class.

    Multiple decomposition rules can be registered for the same operator class.
    The specified decomposition rules in ``add_decomps`` serve as alternative
    decomposition rules that may be chosen if they lead to a more resource-efficient decomposition.

    Args:
        op_type (type or str): the operator type for which new decomposition rules are specified.
            For symbolic operators, use strings such as ``"Adjoint(RY)"``, ``"Pow(H)"``, ``"C(RX)"``, etc.
        decomps (DecompositionRule): new decomposition rules to add to the given ``op_type``.
            A decomposition is a quantum function registered with a resource estimate using
            ``qp.register_resources``.

    .. seealso:: :func:`~pennylane2.register_resources` and :func:`~pennylane2.list_decomps`

    **Example**

    This example demonstrates adding two new decomposition rules to the ``qp.Hadamard`` operator.

    .. code-block:: python

        import pennylane2 as qp
        import numpy as np

        @qp.register_resources({qp.RZ: 2, qp.RX: 1, qp.GlobalPhase: 1}, name="my_hadamard1")
        def my_hadamard1(wires):
            qp.RZ(np.pi / 2, wires=wires)
            qp.RX(np.pi / 2, wires=wires)
            qp.RZ(np.pi / 2, wires=wires)
            qp.GlobalPhase(-np.pi / 2)

        @qp.register_resources({qp.RZ: 1, qp.RY: 1, qp.GlobalPhase: 1}, name="my_hadamard2")
        def my_hadamard2(wires):
            qp.RZ(np.pi, wires=wires)
            qp.RY(np.pi / 2, wires=wires)
            qp.GlobalPhase(-np.pi / 2)

        qp.add_decomps(qp.Hadamard, my_hadamard1, my_hadamard2)

    These two new decomposition rules for ``qp.Hadamard`` will be subsequently stored within the
    scope of this program, and they will be taken into account for all circuit decompositions
    for the duration of the session. To keep alternative decompositions local to a workflow,
    register the rules and compile the circuit within a :func:`~.local_decomps` context.
    Use ``fixed_decomps`` or ``exclude_decomps`` with :func:`~pennylane2.transforms.decompose`
    to select or exclude rules for an individual compilation pass.

    Custom decomposition rules can also be specified for symbolic operators. In this case, the
    operator type can be specified as a string. For example,

    .. code-block:: python

        @qp.register_resources({qp.RY: 1}, name="adjoint_ry")
        def adjoint_ry(base):
            qp.RY(-base.phi, wires=base.wires)

        qp.add_decomps("Adjoint(RY)", adjoint_ry)

    .. seealso:: :func:`~pennylane2.transforms.decompose`

    """
    if not all(isinstance(d, DecompositionRule) for d in decomps):
        raise TypeError(
            "A decomposition rule must be a qfunc with a resource estimate "
            "registered using qp.register_resources"
        )
    _decompositions_var.get()[to_name(op_type)].extend(decomps)


def _get_registered_decomps(op_name: str) -> DecompCollection:
    """Retrieves a copy of the decomposition rules directly registered for an operator name.

    Args:
        op_name (str): operator name, including symbolic names such as ``"C(RX)"``
    """
    return _decompositions_var.get()[op_name].copy()


GENERIC_NAMES = {"C": "ControlledOp", "Adjoint": "Adjoint", "Pow": "Pow"}


@singledispatch
def _list_decomps(op: type[Operator] | Operator | str) -> DecompCollection:
    """Retrieves decomposition rules before exclusion filtering."""
    if fixed_rule := get_fixed_decomp(op):
        return DecompCollection([fixed_rule])
    op_name = to_name(op)
    registered_rules = _get_registered_decomps(op_name)
    if isinstance(op, str) and (match := re.fullmatch(r"(C|Adjoint|Pow)\(.*\)", op_name)):
        modifier = match.group(1)
        return registered_rules + list_decomps(GENERIC_NAMES[modifier])
    return registered_rules


def list_decomps(op: type[Operator] | Operator | str) -> DecompCollection:
    """Lists decomposition rules for an operator.

    Symbolic names such as ``"Pow(RX)"`` include rules registered for that specific name
    followed by candidates registered under ``"Pow"``. The corresponding generic names
    for adjoints and controls are ``"Adjoint"`` and ``"ControlledOp"``. Pass an operator
    instance to filter generic candidates by its arguments.

    Args:
        op (type or Operator or str): the operator or operator type to retrieve decomposition
            rules for. For symbolic operators, use strings like ``"Adjoint(RY)"``, ``"Pow(H)"``,
            ``"C(RX)"``, etc.

    Returns:
        DecompCollection: a collection of decomposition rules for the given operator.

    .. important::

        The returned :class:`~.DecompCollection` is a **copy** of the registered
        rules.  Mutating it does not update the global decomposition registry; use
        :func:`~pennylane2.decomposition.add_decomps` to register rules globally.

    **Example**

    >>> import pennylane2 as qp
    >>> qp.list_decomps(qp.CRX)
    DecompCollection([
        DecompositionRule(name=to_rx_cz),
        DecompositionRule(name=to_rz_ry),
        DecompositionRule(name=to_h_crz),
        DecompositionRule(name=to_paulirot)
    ])
    >>> print(qp.list_decomps(qp.CRX))
    Available Decomposition Rules:
    0: to_rx_cz
    1: to_rz_ry
    2: to_h_crz
    3: to_paulirot

    Each decomposition rule can be accessed by name or by index.

    >>> qp.list_decomps(qp.CRX)['to_paulirot']
    DecompositionRule(name=to_paulirot)
    >>> print(qp.list_decomps(qp.CRX)[0])
    @register_resources({ops.RX: 2, CZ: 2}, name="to_rx_cz")
    def crx_to_rx_cz(phi: TensorLike, wires: WiresLike):
        \"\"\"Decompose ``CRX`` using the ``to_rx_cz`` strategy.\"\"\"
        ops.RX(phi / 2, wires=wires[1])
        CZ(wires=wires)
        ops.RX(-phi / 2, wires=wires[1])
        CZ(wires=wires)
    >>> print(qp.draw(qp.list_decomps(qp.CRX)[0])(0.5, wires=[0, 1]))
    0: ───────────╭●────────────╭●─┤
    1: ──RX(0.25)─╰Z──RX(-0.25)─╰Z─┤

    """
    decomps = _list_decomps(op)
    excluded_rules = _excluded_decomps_var.get()
    if excluded := excluded_rules.get(to_name(op)):
        return decomps - excluded
    return decomps


class _DecompExclusion:
    """The exclusion of decomposition rules, which is undone when used as a context manager."""

    def __init__(self, op_name: str, names: frozenset[str]) -> None:
        self._op_name = op_name
        self._names = names

    def __enter__(self) -> None:
        pass

    def __exit__(self, *_) -> None:
        all_excluded = _excluded_decomps_var.get()
        remaining = all_excluded.get(self._op_name, frozenset()) - self._names
        _excluded_decomps_var.set(all_excluded | {self._op_name: remaining})


def exclude_decomps(op: type[Operator] | Operator | str, *names: str) -> _DecompExclusion:
    """Excludes decomposition rules of an operator by name.

    Excluded rules remain registered and are hidden from :func:`~pennylane2.list_decomps`
    and the Python decomposition graph. When used as a context manager, the restriction applies
    only within the context. This function is thread-safe.

    For compiled passes, use the ``exclude_decomps`` mapping of
    :func:`~pennylane2.transforms.decompose` to restrict precompiled built-in rules.

    Args:
        op (type or Operator or str): the operator type to exclude decomposition rules for.
            For symbolic operators, use strings like ``"Adjoint(RY)"``, ``"C(RX)"``, etc.
        *names (str): the names of the decomposition rules to exclude. Each name must be one of
            the rules listed by :func:`~pennylane2.list_decomps` for ``op``. To exclude rules that
            are generated for specific operator instances, pass an instance as ``op``.

    Raises:
        TypeError: if a name is not a string, e.g., a ``DecompositionRule`` instance.
        ValueError: if no decomposition rule with a given name exists for ``op``.

    .. seealso:: :func:`~pennylane2.list_decomps` and :func:`~pennylane2.decomposition.local_decomps`

    **Example**

    When used as a context manager, the rules are excluded only within the context:

    >>> with qp.exclude_decomps(qp.CRX, "to_paulirot", "to_h_crz"):
    ...     print(qp.list_decomps(qp.CRX))
    Available Decomposition Rules:
    0: to_rx_cz
    1: to_rz_ry
    >>> print(qp.list_decomps(qp.CRX))
    Available Decomposition Rules:
    0: to_rx_cz
    1: to_rz_ry
    2: to_h_crz
    3: to_paulirot

    Otherwise, the rules remain excluded for the rest of the session, or until the enclosing
    :func:`~pennylane2.decomposition.local_decomps` context exits:

    .. code-block:: python

        with qp.decomposition.local_decomps():
            qp.exclude_decomps(qp.CRX, "to_paulirot")
            assert "to_paulirot" not in qp.list_decomps(qp.CRX)

        assert "to_paulirot" in qp.list_decomps(qp.CRX)

    """
    op_name = to_name(op)

    if invalid := [name for name in names if not isinstance(name, str)]:
        raise TypeError(
            "Decomposition rules must be excluded by name, e.g. rule.name for a "
            f"DecompositionRule, got {invalid[0]!r}."
        )
    available = [rule.name for rule in _list_decomps(op)]
    if missing := [name for name in names if name not in available]:
        raise ValueError(
            f"Cannot find a decomposition rule named '{missing[0]}' for {op_name}. "
            f"Available decomposition rules: {available}."
        )

    all_excluded = _excluded_decomps_var.get()
    already_excluded = all_excluded.get(op_name, frozenset())
    _excluded_decomps_var.set(all_excluded | {op_name: already_excluded | frozenset(names)})
    return _DecompExclusion(op_name, frozenset(names) - already_excluded)


def has_decomp(op: type[Operator] | Operator | str) -> bool:
    """Checks whether an operator has decomposition rules defined.

    Args:
        op (type or Operator or str): the operator or operator type to check for
            decomposition rules. For symbolic operators, use strings like ``"Adjoint(RY)"``,
            ``"Pow(H)"``, ``"C(RX)"``, etc.

    Returns:
        bool: whether decomposition rules are defined for the given operator.

    """
    return len(list_decomps(op)) > 0


def has_applicable_decomp(op: Operator) -> bool:
    """Check whether an operator instance has a legacy decomposition or an applicable rule."""
    if isinstance(op, Operator1):
        return op.has_decomposition
    return bool(list_decomps(op).applicable_to(op))


@contextmanager
def local_decomps():
    """Start a new context in which additions to decomposition rules are localized.

    This context manager is thread-safe because it uses ``ContextVar`` under the hood.

    """

    # Handle the global decomposition library.
    current_decomps = {k: v.copy() for k, v in _decompositions_var.get().items()}
    _new_decomps = defaultdict(DecompCollection, current_decomps)
    token_all_decomps = _decompositions_var.set(_new_decomps)

    # Handle the registry of fixed decomposition rules.
    _new_fixed_decomps = _fixed_decomps_var.get().copy()
    token_fixed_decomps = _fixed_decomps_var.set(_new_fixed_decomps)

    # Handle the registry of excluded decomposition rules.
    token_excluded_decomps = _excluded_decomps_var.set(_excluded_decomps_var.get().copy())

    try:
        yield
    finally:
        _decompositions_var.reset(token_all_decomps)
        _fixed_decomps_var.reset(token_fixed_decomps)
        _excluded_decomps_var.reset(token_excluded_decomps)


def _fix_decomp(op: type[Operator] | Operator | str, rule: DecompositionRule):
    """Fix a unique decomposition rule for an operator.

    This is a developer-facing function meant to be used within a local decomps context.

    """
    _fixed_decomps_var.get()[to_name(op)] = rule


def get_fixed_decomp(op: type[Operator] | Operator | str) -> DecompositionRule | None:
    """Get the decomposition rule fixed to an operator if there is one.

    This is a developer-facing function meant to be used within a local decomps context.

    """
    return _fixed_decomps_var.get().get(to_name(op), None)
