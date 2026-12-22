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

"""Defines the ``DecompositionRule`` class to represent a decomposition rule."""

from __future__ import annotations

import ast
import inspect
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import update_wrapper
from textwrap import dedent, indent
from typing import overload

from pennylane2.core import QueuingManager
from pennylane2.core.operator import Operator, Operator2, abstractify
from pennylane2.pytrees import flatten
from pennylane2.typing import AbstractArray, AbstractWires
from pennylane2.wires import Wires

from .resources import (
    AbstractOperatorLike,
    CompressedResourceOp,
    Resources,
)
from .utils import _get_decomp_args, to_name


@dataclass(frozen=True)
class WorkWireSpec:
    """The number of each type of work wires that a decomposition rule requires."""

    zeroed: int = 0
    r"""Zeroed wires are guaranteed to be in the :math:`|0\rangle` state initially, and they
    must be restored to the :math:`|0\rangle>` state before deallocation."""

    borrowed: int = 0
    """Borrowed wires could be allocated in any state, and they must be restored to their
    initial state before deallocation."""

    burnable: int = 0
    r"""Burnable wires are guaranteed to be in the :math:`|0\rangle` state initially, and they
    could be deallocated in any arbitrary state."""

    garbage: int = 0
    """Garbage wires could be allocated in any state, and can be deallocated in any state."""

    @property
    def total(self) -> int:
        """The total number of work wires."""
        return self.zeroed + self.borrowed + self.burnable + self.garbage


@overload
def register_condition(condition: Callable) -> Callable[[Callable], DecompositionRule]: ...
@overload
def register_condition(condition: Callable, qfunc: Callable) -> DecompositionRule: ...
def register_condition(
    condition: Callable[..., bool], qfunc: Callable | None = None
) -> Callable[[Callable], DecompositionRule] | DecompositionRule:
    """Binds a condition to a decomposition rule for when it is applicable.

    Args:
        condition (Callable): a function which takes the resource parameters of an operator as
            arguments and returns ``True`` or ``False`` based on whether the decomposition rule
            is applicable to an operator with the given resource parameters.
        qfunc (Callable): the quantum function that implements the decomposition. If ``None``,
            returns a decorator for acting on a function.

    Returns:
        DecompositionRule:
            a data structure that represents a decomposition rule, which contains a PennyLane
            quantum function representing the decomposition, and its resource function.

    **Example**

    This function can be used as a decorator to bind a condition function to a quantum function
    that implements a decomposition rule.

    .. code-block:: python

        import pennylane2 as qp
        from pennylane2.math.decomposition import zyz_rotation_angles

        # Conditions receive the operator's abstract constructor arguments.
        def _zyz_condition(wires, **_):
            return len(wires) == 1

        @qp.register_condition(_zyz_condition)
        @qp.register_resources({qp.RZ: 2, qp.RY: 1, qp.GlobalPhase: 1}, name="zyz_decomposition")
        def zyz_decomposition(U, wires, **__):
            # Assumes that U is a 2x2 unitary matrix
            phi, theta, omega, phase = zyz_rotation_angles(U)
            qp.RZ(phi, wires=wires[0])
            qp.RY(theta, wires=wires[0])
            qp.RZ(omega, wires=wires[0])
            qp.GlobalPhase(-phase)

        # This decomposition will be ignored for `QubitUnitary` on more than one wire.
        qp.add_decomps(qp.QubitUnitary, zyz_decomposition)

    """

    def _decorator(_qfunc) -> DecompositionRule:
        if not isinstance(_qfunc, DecompositionRule):
            _qfunc = DecompositionRule(_qfunc)
        _qfunc.add_condition(condition)
        return _qfunc

    return _decorator(qfunc) if qfunc else _decorator


@overload
def register_resources(
    ops: Callable | dict,
    *,
    name: str | None = None,
    work_wires: Callable | dict | None = None,
    exact: bool = True,
) -> Callable[[Callable], DecompositionRule]: ...
@overload
def register_resources(
    ops: Callable | dict,
    qfunc: Callable,
    *,
    name: str | None = None,
    work_wires: Callable | dict | None = None,
    exact: bool = True,
) -> DecompositionRule: ...
def register_resources(
    ops: Callable | dict,
    qfunc: Callable | None = None,
    *,
    name: str | None = None,
    work_wires: Callable | dict | None = None,
    exact: bool = True,
) -> Callable[[Callable], DecompositionRule] | DecompositionRule:
    r"""Binds a quantum function to its required resources.

    Args:
        ops (dict or Callable): a dictionary mapping operator types or abstract operator instances
            to their number of occurrences within the given ``qfunc``. If a function is provided
            instead of a static dictionary, a dictionary must be returned from the function. For more
            information, consult the "Quantum Functions as Decomposition Rules" section below.
        qfunc (Callable): the quantum function that implements the decomposition. If ``None``,
            returns a decorator for acting on a function.

    Keyword Args:
        name (Optional(str)): Optional public rule name, if ``None``, use the function name with leading
            underscores removed. Names must be non-blank and must not start with an underscore.
        work_wires (dict or Callable): a dictionary declaring the number of work wires of each type
            required to perform this decomposition. Accepted work wire types include ``"zeroed"``,
            ``"borrowed"``, ``"burnable"``, and ``"garbage"``. For more information, consult the
            "Dynamic Allocation of Work Wires" section below.
        exact (bool): whether the resources are computed exactly (``True``, default) or
            estimated heuristically (``False``). This information is only relevant for testing
            and validation purposes.

    Returns:
        DecompositionRule:
            a data structure that represents a decomposition rule, which contains a PennyLane
            quantum function representing the decomposition, and its resource function.

    Raises:
        TypeError: If an explicit name is not a string.
        ValueError: If the name is blank or starts with an underscore, or a registered rule
            is renamed.

    **Example**

    This function can be used as a decorator to bind a quantum function to its required resources
    so that it can be used as a decomposition rule within the graph-based decomposition system.

    .. code-block:: python

        import pennylane2 as qp

        @qp.register_resources({qp.H: 2, qp.CZ: 1}, name="my_cnot")
        def my_cnot(wires, **_):
            qp.H(wires=wires[1])
            qp.CZ(wires=wires)
            qp.H(wires=wires[1])

        qp.add_decomps(qp.CNOT, my_cnot)

        @qp.qjit
        @qp.decompose(gate_set={qp.CZ, qp.H}, fixed_decomps={qp.CNOT: my_cnot})
        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def circuit():
            qp.CNOT(wires=[0, 1])
            return qp.state()

    >>> qp.estimate(circuit, target="user")().resources.quantum_operations
    {'CZ': 1, 'Hadamard': 2}

    Alternatively, the decomposition rule can be created in-line:

    >>> my_cnot = qp.register_resources({qp.H: 2, qp.CZ: 1}, my_cnot)

    The public name is set by :func:`~pennylane2.register_resources`, independently of the function name.

    >>> my_cnot.name
    'my_cnot'

    For example, use a short strategy name:

    .. code-block:: python

        @qp.register_resources({qp.H: 2, qp.CZ: 1}, name="to_cz")
        def my_cnot(wires, **_):
            qp.H(wires=wires[1])
            qp.CZ(wires=wires)
            qp.H(wires=wires[1])

    >>> my_cnot.name
    'to_cz'

    .. details::
        :title: Quantum Functions as Decomposition Rules

        Quantum functions representing decomposition rules are expected to take the same
        arguments as the operator's constructor. Resource functions take the same arguments,
        with dynamic data and wire registers represented by abstract inputs.

    .. details::
        :title: Operators with Dynamic Resource Requirements

        In many cases, the resource requirement of an operator's decomposition is not static; some
        operators have properties that directly affect the resource estimate of its decompositions,
        i.e., the types of gates that exist in the decomposition and their number of occurrences.

        Pass a function returning a resource dictionary when the gate counts depend on the
        operator's arguments. Operator types can be used as keys when their signatures are fixed.
        For operators with static or compilable arguments, or data shapes and wire sizes not fixed
        by the operator type, use abstract operator instances instead. Supply concrete values for
        static and compilable arguments, and fixed abstract types for dynamic data and wires.

        .. code-block:: python

            from pennylane2.typing import Complex, Float, Wire

            resources = {
                qp.QubitUnitary(Complex[4, 4], wires=Wire[2]): 1,
                qp.PauliRot(Float, "XYZ", wires=Wire[3]): 1,
            }

        These instances fix the unitary's matrix shape and wire size, and the Pauli rotation's
        compilable Pauli word and wire size, without supplying a matrix or rotation angle.
        See the :doc:`typing module </code/qp_typing>` for the abstract input types.

    .. details::
       :title: Dynamically Allocated Wires as a Resource

       Some decomposition rules make use of work wires, which can be dynamically requested within
       the quantum function using :func:`~pennylane2.allocation.allocate`. Such decomposition rules
       should register the number of work wires they require so that the decomposition algorithm
       is able to budget the use of work wires across decomposition rules.

       There are four types of work wires:

       - "zeroed" wires are guaranteed to be in the :math:`|0\rangle` state initially, and they
         must be restored to the :math:`|0\rangle` state before deallocation.

       - "borrowed" wires are allocated in an arbitrary state, but they must be restored to the same initial state before deallocation.

       - "burnable" wires are guaranteed to be in the :math:`|0\rangle` state initially, but they
         can be deallocated in any arbitrary state.

       - "garbage" wires can be allocated in any state, and can be deallocated in any state.

       Here's a decomposition for a multi-controlled ``Rot`` that uses a zeroed work wire:

       .. code-block:: python

          import pennylane2 as qp
          from pennylane2.allocation import allocate
          from pennylane2.typing import Wire

          def _condition_fn(control_wires, **_):
              return len(control_wires) > 1

          def _ops_fn(control_wires, **_):
              return {
                  qp.MultiControlledX(Wire[len(control_wires) + 1]): 2,
                  qp.CRot: 1
              }

          @qp.register_condition(_condition_fn)
          @qp.register_resources(ops=_ops_fn, work_wires={"zeroed": 1}, name="aux_controlled_rot")
          def _controlled_rot_standard(base, control_wires, **_):
              wires = control_wires + base.wires
              with allocate(1, state="zero", restored=True) as work_wires:
                  qp.MultiControlledX([*wires[:-1], work_wires[0]])
                  qp.CRot(**base.dynamic_args, wires=[work_wires[0], wires[-1]])
                  qp.MultiControlledX([*wires[:-1], work_wires[0]])

          decomps = {"C(Rot)": _controlled_rot_standard}

          @qp.transforms._tape_decompose(
              gate_set={qp.MultiControlledX, qp.CRot},
              fixed_decomps=decomps,
              num_work_wires=1,
          )
          @qp.qnode(qp.device("default.qubit"))
          def circuit():
              qp.ctrl(qp.Rot(0.1, 0.2, 0.3, wires=3), control=[0, 1, 2])
              return qp.probs(wires=[0, 1, 2, 3])

       >>> print(qp.draw(circuit)())
        0: ───────╭●──────────────────────╭●────┤ ╭Probs
        1: ───────├●──────────────────────├●────┤ ├Probs
        2: ───────├●──────────────────────├●────┤ ├Probs
        3: ───────│──╭Rot(0.10,0.20,0.30)─│─────┤ ╰Probs
             |0>├─╰X─╰●───────────────────╰X──┤

    """

    if name is not None:
        if not isinstance(name, str):
            raise TypeError("Decomposition rule names must be strings.")
        if not name.strip():
            raise ValueError("Decomposition rule names must not be blank.")
        if name.startswith("_"):
            raise ValueError("Decomposition rule names must not start with an underscore.")

    def _decorator(_qfunc) -> DecompositionRule:
        if isinstance(_qfunc, DecompositionRule):
            if name is not None:
                # pylint: disable=import-outside-toplevel
                from .global_registry import _decompositions_var

                if any(_qfunc in decomps for decomps in _decompositions_var.get().values()):
                    raise ValueError(
                        "Cannot rename a decomposition rule already registered with an operator."
                    )
                _qfunc.name = name
            _qfunc.set_resources(ops, exact_resources=exact)
            if work_wires:
                _qfunc.set_work_wire_spec(work_wires)
            return _qfunc
        return DecompositionRule(
            _qfunc,
            resources=ops,
            work_wires=work_wires,
            exact_resources=exact,
            name=name,
        )

    return _decorator(qfunc) if qfunc else _decorator


def _determine_name(name, func, resources):
    if name:
        return name
    if func:
        return func.__name__.lstrip("_")
    if resources and callable(resources):
        return resources.__name__.lstrip("_")
    return "no-name"


def _get_callable_source(func: Callable) -> str | None:
    """Retrieve callable source, omitting decorators and surrounding lambda assignments."""
    try:
        source = dedent(inspect.getsource(func)).strip()
        parsed = ast.parse(source)
    except (OSError, TypeError, SyntaxError):
        return None
    if getattr(func, "__name__", None) == "<lambda>":
        lambdas = [node for node in ast.walk(parsed) if isinstance(node, ast.Lambda)]
        return ast.get_source_segment(source, lambdas[0]) if len(lambdas) == 1 else None
    if isinstance(parsed.body[0], (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return "\n".join(source.splitlines()[parsed.body[0].lineno - 1 :])
    return source


def _format_callable(func: Callable, label: str | None = None) -> str:
    """Format source or a callable name and signature without calling the function."""
    if (source := _get_callable_source(func)) is not None:
        return f"{label}:\n{indent(source, '    ')}" if label is not None else source
    name = getattr(func, "__name__", type(func).__name__)
    try:
        signature = str(inspect.signature(func))
    except (TypeError, ValueError):
        signature = "(...)"
    description = f"{name}{signature} [source unavailable]"
    return f"{label}: {description}" if label is not None else description


class DecompositionRule:  # pylint: disable=too-many-arguments
    """Represents a decomposition rule, optionally containing only a resource declaration.

    Args:
        func (Callable | None): the implementation of the decomposition rule
        resources (Callable | dict | None): the resources used by the decomposition rule.
            Either a dictionary mapping operator types to their counts, or a function
            that produces said dictionary.
        work_wires (Callable | dict | None ): the number of work wires needed by
            the decomposition, if any.
        conditions (Callable, Sequence[Callable], None): Any functions returning
            booleans determining whether or not the rule is applicable based on the
            abstract arguments
        exact_resources (bool): whether or not the resources exactly match those
            produced by the implementation. Used for validation and testing.
        name (str | None): A label for the rule.

    """

    def __init__(
        self,
        func: Callable | None = None,
        resources: Callable | dict | None = None,
        work_wires: Callable | dict | None = None,
        conditions: Callable | Sequence[Callable] | None = None,
        exact_resources: bool = True,
        name: str | None = None,
    ):

        if func:
            update_wrapper(self, func)
        elif resources and callable(resources):
            update_wrapper(self, resources)
        self._impl = func

        self.name = _determine_name(name, func, resources)

        self._compute_resources: dict | Callable | None = resources

        if isinstance(conditions, Callable):
            self._conditions = [conditions]
        elif isinstance(conditions, Sequence):
            self._conditions = list(conditions)
        elif conditions is None:
            self._conditions = []
        else:
            raise ValueError(
                f"Accepted inputs types for conditions are Callable, Sequence[Callable], or None. Got {conditions}"
            )
        self._work_wire_spec = work_wires or {}
        self.exact_resources = exact_resources

    @property
    def resource_only(self) -> bool:
        """Whether the rule has no decomposition implementation."""
        return self._impl is None

    def __call__(self, *args, **kwargs):
        if self._impl is None:
            raise NotImplementedError(f"Decomposition rule {self.name} has no implementation.")
        return self._impl(*args, **kwargs)

    def __str__(self) -> str:
        """Describe the current declarations and implementation without evaluating them."""
        sections = [repr(self), self.format_resources()]
        if self._conditions:
            conditions = "\n\n".join(_format_callable(condition) for condition in self._conditions)
            sections.append(f"Conditions:\n{indent(conditions, '    ')}")
        if callable(self._work_wire_spec):
            sections.append(_format_callable(self._work_wire_spec, "Work wires"))
        elif self._work_wire_spec:
            sections.append(f"Work wires: {self._work_wire_spec}")
        if self._impl is None:
            sections.append("Implementation: not provided")
        else:
            sections.append(_format_callable(self._impl, "Implementation"))
        return "\n".join(sections)

    def format_resources(self, label: str = "Resources") -> str:
        """Describe the current resource declaration without evaluating it."""
        if self._compute_resources is None:
            return f"{label}: not declared"
        accuracy = "exact" if self.exact_resources else "estimated"
        label = f"{label} ({accuracy})"
        if isinstance(self._compute_resources, dict):
            counts = ", ".join(
                f"{to_name(op) if isinstance(op, type) else repr(op)}: {count}"
                for op, count in self._compute_resources.items()
            )
            return f"{label}: {{{counts}}}"
        return _format_callable(self._compute_resources, label)

    def __repr__(self):
        return f"<DecompositionRule(name={self.name})>"

    @property
    def name(self) -> str:
        """The public name used to select this decomposition rule."""
        return self._name

    @name.setter
    def name(self, name: str):
        if name.startswith("_"):
            raise ValueError("Decomposition rule names must not start with an underscore.")
        self._name = name

    @QueuingManager.stop_recording()
    def compute_resources(self, *args, **kwargs) -> Resources:
        """Computes the resources required to implement this decomposition rule."""
        if self._compute_resources is None:
            raise NotImplementedError("No resource estimation found for this decomposition rule.")

        if isinstance(self._compute_resources, dict):
            raw_gate_counts = self._compute_resources
        else:
            raw_gate_counts = self._compute_resources(*args, **kwargs)
        assert isinstance(raw_gate_counts, dict), "Resource function must return a dictionary."
        gate_counter = Counter()
        for op, count in raw_gate_counts.items():
            if not (
                isinstance(op, (CompressedResourceOp, Operator2))
                or (isinstance(op, type) and issubclass(op, Operator))
            ):
                raise TypeError(
                    "The keys of the dictionary returned by the resource function must be a "
                    "subclass of Operator or a CompressedResourceOp constructed with "
                    "qp.resource_rep, or an Operator2 constructed with abstract inputs."
                )
            op = abstractify(op)
            _verify_is_abstract_and_fixed(op)
            if count > 0:
                gate_counter.update({op: count})

        return Resources(dict(gate_counter))

    def is_applicable(self, *args, **kwargs) -> bool:
        """Check the rule's conditions, independently of implementation availability."""
        return all(condition(*args, **kwargs) for condition in self._conditions)

    def get_work_wire_spec(self, *args, **kwargs) -> WorkWireSpec:
        """Gets the work wire requirements of this decomposition rule"""
        if isinstance(self._work_wire_spec, dict):
            return WorkWireSpec(**self._work_wire_spec)
        return WorkWireSpec(**self._work_wire_spec(*args, **kwargs))

    def add_condition(self, condition: Callable[..., bool]) -> None:
        """Adds a condition for this decomposition rule."""
        self._conditions.append(condition)

    def set_resources(self, resources: Callable | dict, exact_resources: bool = True) -> None:
        """Sets the resources for this decomposition rule."""
        self._compute_resources = resources
        self.exact_resources = exact_resources

    def set_work_wire_spec(self, work_wires: Callable | dict) -> None:
        """Sets the work wire usage of this decomposition rule."""
        self._work_wire_spec = work_wires

    def set_implementation(self, func: Callable) -> None:
        """Set an implementation for a DecompositionRule."""
        update_wrapper(self, func)
        self._impl = func


class _WrappedDecompositionRule(DecompositionRule):
    """A generated rule that includes its current base rule and resource declarations."""

    def __init__(self, base_rule: DecompositionRule, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._base_rule = base_rule

    def __str__(self) -> str:
        return f"{super().__str__()}\nBase rule:\n{indent(str(self._base_rule), '    ')}"

    def format_resources(self, label: str = "Resources") -> str:
        base_resources = indent(self._base_rule.format_resources("Base resources"), "    ")
        return f"{super().format_resources(label)}\n{base_resources}"


class DecompCollection:
    """An ordered, name-addressable collection of :class:`~.DecompositionRule` objects.

    A ``DecompCollection`` is exclusively returned by :func:`~pennylane2.list_decomps`, which
    retrieves all registered decomposition rules for a given operator. Each rule in the collection
    has a unique name, optionally set using the ``name`` argument of
    :func:`~pennylane2.register_resources`.

    Individual rules can be accessed by integer index or by string name. The collection supports
    :func:`len`, iteration, membership checks (by name or by :class:`~.DecompositionRule`
    instance), :meth:`copy`, :meth:`append`, :meth:`extend`, ``+``, and ``+=``.  Duplicate names
    within a collection are rejected with a ``ValueError``, except for ``"no-name"``. An incoming
    rule with that name is renamed to ``"no-name-{i}"``, using the first available integer starting
    at one.

    ``rules - names`` returns a copy of ``rules`` without the named rules. The remaining rules
    keep their order. Unknown names have no effect.

    .. important::

        A ``DecompCollection`` returned by :func:`~pennylane2.list_decomps` is a **copy** of the
        internally registered rules.  Mutating it (e.g. with :meth:`append` or :meth:`extend`)
        does **not** update the global decomposition registry.  Use :func:`~pennylane2.decomposition.add_decomps`
        to register new decomposition rules globally.

    .. seealso::

        :class:`~.DecompositionRule`,
        :func:`~pennylane2.register_resources`,
        :func:`~pennylane2.list_decomps`,
        :func:`~pennylane2.decomposition.add_decomps`,
        :func:`~pennylane2.inspect_decomps`

    **Examples**

    Retrieve and explore decomposition rules for an operator:

    >>> decomps = qp.list_decomps(qp.CRX)
    >>> len(decomps)
    4
    >>> print(decomps)
    Available Decomposition Rules:
    0: to_rx_cz
    1: to_rz_ry
    2: to_h_crz
    3: to_paulirot

    Access rules by index or by name:

    >>> decomps[0]
    <DecompositionRule(name=to_rx_cz)>
    >>> decomps["to_paulirot"]
    <DecompositionRule(name=to_paulirot)>

    Check membership:

    >>> "to_paulirot" in decomps
    True

    Iterate through rule names:

    >>> [rule.name for rule in decomps]
    ['to_rx_cz', 'to_rz_ry', 'to_h_crz', 'to_paulirot']

    Rules without explicit names receive distinct names when added to the same collection:

    >>> first = DecompositionRule(resources={qp.X: 1})
    >>> second = DecompositionRule(resources={qp.H: 1})
    >>> estimates = DecompCollection([first, second])
    >>> [rule.name for rule in estimates]
    ['no-name', 'no-name-1']

    """

    _decomps: dict[str, DecompositionRule]

    def __init__(
        self, decomps: dict[str, DecompositionRule] | Sequence[DecompositionRule] | None = None
    ) -> None:
        self._no_name_index = 1
        if isinstance(decomps, dict):
            self._decomps = decomps.copy()
        else:
            self._decomps = {}
            if decomps is not None:
                self.extend(decomps)

    def __getitem__(self, arg: int | str) -> DecompositionRule:
        if isinstance(arg, int):
            return list(self._decomps.values())[arg]
        if arg not in self._decomps:
            raise KeyError(
                f"Cannot find a decomposition with the given name: {arg}. "
                f"Available names: {list(self._decomps)}."
            )
        return self._decomps[arg]

    def __repr__(self) -> str:
        rules = ["    " + repr(rule) for rule in self]
        inner_str = "" if not rules else "\n" + ",\n".join(rules) + "\n"
        return f"DecompCollection([{inner_str}])"

    def __str__(self) -> str:
        rules = [f"{i}: {rule.name}" for i, rule in enumerate(self)]
        return "Available Decomposition Rules:\n" + "\n".join(rules)

    def __iter__(self):
        return iter(self._decomps.values())

    def __len__(self) -> int:
        return len(self._decomps)

    def copy(self) -> DecompCollection:
        """Return a copy of the DecompCollection."""
        return DecompCollection(self._decomps)

    def applicable_to(self, op: Operator) -> DecompCollection:
        """Return the applicable rules in a new collection, preserving their original order.

        Args:
            op (Operator): operator instance to check against each rule's conditions

        **Example**

        >>> rules = qp.list_decomps("Pow")
        >>> [rule.name for rule in rules.applicable_to(qp.pow(qp.RX(0.5, 0), 2))]
        ['repeat_base']

        """
        params, _, _ = _get_decomp_args(op)
        new_rules = {k: rule for k, rule in self._decomps.items() if rule.is_applicable(**params)}
        return DecompCollection(new_rules)

    def __contains__(self, other) -> bool:
        if isinstance(other, str):
            return other in self._decomps
        if isinstance(other, DecompositionRule):
            return other in self._decomps.values()
        return False

    def append(self, rule: DecompositionRule):
        """Add a decomposition rule to the collection."""
        if rule.name in self and rule is not self[rule.name]:
            if rule.name != "no-name":
                raise ValueError(f"A decomposition of the name: {rule.name} already exists!")
            while f"no-name-{self._no_name_index}" in self:
                self._no_name_index += 1
            rule.name = f"no-name-{self._no_name_index}"
            self._no_name_index += 1
        self._decomps[rule.name] = rule

    def extend(self, rules: DecompCollection | Sequence[DecompositionRule]):
        """Add a sequence of decomposition rules to the collection."""
        for rule in rules:
            self.append(rule)

    def __add__(self, other: DecompCollection | Sequence[DecompositionRule]) -> DecompCollection:
        return DecompCollection(list(self) + list(other))

    def __sub__(self, names: Iterable[str]) -> DecompCollection:
        excluded = set(names)
        new_rules = {name: rule for name, rule in self._decomps.items() if name not in excluded}
        return DecompCollection(new_rules)

    def __radd__(self, other: DecompCollection | Sequence[DecompositionRule]) -> DecompCollection:
        return DecompCollection(list(other) + list(self))

    def __iadd__(self, other) -> DecompCollection:
        self.extend(other)
        return self


def _is_abstract_and_fixed(val, is_leaf=False):
    """Checks whether `val` is (or only contains) abstract data of fixed shapes."""
    if isinstance(val, (AbstractArray, AbstractWires)):
        return val.shape_fixed
    if isinstance(val, CompressedResourceOp):
        # Legacy resource representations are valid, fully-abstract resource leaves.
        return True
    if is_leaf:
        # This branch is added as a precaution to avoid infinite recursion, but this should
        # never actually happen, because we always call `abstractify` first to fully abstractify
        # an operator, which should ensure that all pytree leaves are abstract.
        return False  # return False if val is a non-abstract pytree leaf
    leaves, _ = flatten(val, is_leaf=lambda l: isinstance(l, Wires))
    return all(_is_abstract_and_fixed(leaf, is_leaf=True) for leaf in leaves)


def _verify_is_abstract_and_fixed(op: AbstractOperatorLike):
    """Checks if an operator is fully abstract and contains only abstract data of fixed shapes."""
    if isinstance(op, CompressedResourceOp):
        return
    target_argnames = op.dynamic_argnames + op.wire_argnames + op.hybrid_argnames
    target_args = [val for name, val in op.arguments.items() if name in target_argnames]
    if any(not _is_abstract_and_fixed(val) for val in target_args):
        raise TypeError(
            "The resources of a decomposition rule cannot contain operators with "
            f"abstract data of undetermined dimensions, got {op}."
        )
