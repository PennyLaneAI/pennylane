# Copyright 2018-2021 Xanadu Quantum Technologies Inc.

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
This module contains some useful utility functions for circuit drawing.
"""

from functools import singledispatch
from itertools import chain

import numpy as np

from pennylane2 import ops
from pennylane2.allocation import Allocate, Deallocate, DynamicWire
from pennylane2.core.measurements import MeasurementProcess
from pennylane2.ops import (
    Adjoint,
    Conditional,
    Controlled,
    MeasurementValue,
    MidMeasure,
    PauliMeasure,
)
from pennylane2.pytrees import flatten
from pennylane2.templates import SubroutineOp
from pennylane2.templates.subroutines import TemporaryAND
from pennylane2.wires import Wires


def dynamic_wire_connections(layers: list[list], wire_map: dict) -> tuple[dict, dict]:
    """Determine the start and end points of quantum wires and reuse lines
    for dynamic wires when possible.

    Args:
        layers (List[List[.Operator, .MeasurementProcess]]): the operations and measurements sorted
            into layers via ``drawable_layers``. Measurement layers may be appended to operation layers.
        wire_map (dict): map from the wires to the horizontal line

    Returns:
        dict, dict: The first dictionary is an updated wire_map that may have collapsed
            dynamic wires into one line. The second is a map from horizontal line to
            a list of wire extents.

    >>> from pennylane2.drawer.utils import dynamic_wire_connections
    >>> from pennylane2.drawer.drawable_layers import drawable_layers
    >>> wire_map = {0:0}
    >>> with qp.queuing.AnnotatedQueue() as q:
    ...     with qp.allocate(1) as wires:
    ...         wire_map[wires[0]] = 1
    ...         qp.CNOT((0, wires[0]))
    ...     qp.Barrier()
    ...     with qp.allocate(1) as wires:
    ...         wire_map[wires[0]] = 2
    ...         qp.CZ((0, wires[0]))
    CNOT(wires=[0, <DynamicWire>])
    Barrier(wires=[])
    CZ(wires=[0, <DynamicWire>])
    >>> layers = drawable_layers(q.queue, wire_map)
    >>> layers
    [[Allocate(wires=[<DynamicWire>])],
    [CNOT(wires=[0, <DynamicWire>])],
    [Deallocate(wires=[<DynamicWire>])],
    [Barrier(wires=[]), Allocate(wires=[<DynamicWire>])],
    [CZ(wires=[0, <DynamicWire>])],
    [Deallocate(wires=[<DynamicWire>])]]
    >>> wire_map, wire_layers = dynamic_wire_connections(layers, wire_map)
    >>> wire_map
    {<DynamicWire>: 1, <DynamicWire>: 1, 0: 0}
    >>> wire_layers
    {1: [[0, 2], [3, 5]], 0: [[-1, 6]]}

    Both ``<DynamicWire>``'s now occur in the same line.  The first one goes from layer
    ``0`` to layer ``2``, and the second one goes from ``3`` to layer ``5``.

    """
    dynamic_wire_extent = {}
    dynamic_wire_map = {}
    num_encountered = 0
    for layer_idx, layer in enumerate(layers):
        for op in layer:
            if isinstance(op, Allocate):
                for w in op.wires:
                    dynamic_wire_map[w] = num_encountered
                    num_encountered += 1
                    dynamic_wire_extent[dynamic_wire_map[w]] = [layer_idx]
            if isinstance(op, Deallocate):
                for w in op.wires:
                    dynamic_wire_extent[dynamic_wire_map[w]].append(layer_idx)

    new_wire_map, connected_layers, _ = _try_line_reuse(dynamic_wire_map, dynamic_wire_extent, None)

    # shift to occur after all the normal wires
    num_normal_wires = sum(1 for w in wire_map if not isinstance(w, DynamicWire))
    new_wire_map = {w: l + num_normal_wires for w, l in new_wire_map.items()}
    new_connected_layers = {l + num_normal_wires: val for l, val in connected_layers.items()}
    # add normal wires into connected_layers
    for w in wire_map:
        if not isinstance(w, DynamicWire):
            new_wire_map[w] = wire_map[w]
            new_connected_layers[wire_map[w]] = [[-1, len(layers)]]

    return new_wire_map, new_connected_layers


def _get_subroutine_mvs(op: SubroutineOp) -> list[MeasurementValue]:
    leaves = flatten(op.output)[0]
    return [mv for mv in leaves if isinstance(mv, MeasurementValue)]


def default_wire_map(tape):
    """Create a dictionary mapping used wire labels to non-negative integers

    Args:
        tape [~.core.QuantumScript): the QuantumScript containing operations and measurements

    Returns:
        tuple[dict]: A tuple of maps from wires to sequential positive integers. The first map
        includes work wires whereas the second map excludes work wires.
    """

    # Use dictionary to preserve ordering, sets break order
    used_wires = {
        wire: None for op in tape for wire in op.wires if not isinstance(wire, DynamicWire)
    }
    dynamic_wires = {
        wire: None for op in tape for wire in op.wires if isinstance(wire, DynamicWire)
    }
    used_wire_map = {wire: ind for ind, wire in enumerate(chain(used_wires, dynamic_wires))}
    # Will only add wires that are not present in used_wires yet, and to the end of used_wires
    used_and_work_wires = (
        used_wires
        | dynamic_wires
        | {wire: None for op in tape for wire in getattr(op, "work_wires", [])}
    )
    full_wire_map = {wire: ind for ind, wire in enumerate(used_and_work_wires)}
    return full_wire_map, used_wire_map


def default_bit_map(tape):
    """Create a dictionary mapping ``MidMeasure``'s and ``PauliMeasure``'s to indices
    corresponding to classical wires. We only add mid-circuit measurements that are used
    for classical conditions and for collecting statistics to this dictionary.

    Args:
        tape [~.core.QuantumScript]: the QuantumScript containing operations and measurements

    Returns:
        dict: map from mid-circuit measurements to classical wires.

    """

    bit_map = {}
    mcms = {}

    mcm_idx = 0
    for op in tape:
        if isinstance(op, SubroutineOp):
            mvs = _get_subroutine_mvs(op)
            for mv in mvs:
                for mcm in mv.measurements:
                    mcms[mcm] = mcm_idx
                    mcm_idx += 1

        if isinstance(op, (MidMeasure, PauliMeasure)):
            mcms[op] = mcm_idx
            mcm_idx += 1

        if isinstance(op, Conditional):
            for m in op.meas_val.measurements:
                bit_map[m] = None

        if isinstance(op, MeasurementProcess) and op.mv is not None:
            if isinstance(op.mv, MeasurementValue):
                for m in op.mv.measurements:
                    bit_map[m] = None
            else:
                for m in op.mv:
                    bit_map[m.measurements[0]] = None
    bit_map = {mcm: i for i, mcm in enumerate(sorted(bit_map, key=mcms.get))}
    return bit_map


def convert_wire_order(tape, wire_order=None, show_all_wires=False):
    """Creates the mapping between wire labels and place in order.

    Args:
        tape (~.core.QuantumScript): the Quantum Tape containing operations and measurements
        wire_order Sequence[int]: the order (from top to bottom) to print the wires

    Keyword Args:
        show_all_wires=False (bool): whether to display all wires in ``wire_order``
            or only include ones used by operations in ``ops``

    Returns:
        tuple[dict]: Two maps from wire labels to sequential positive integers. The first map
        includes work wires, the second map excludes work wires.
    """
    full_wire_map, used_wire_map = default_wire_map(tape)

    if wire_order is None:
        # If no external wire order is dictated, the tape ordering is all we need to consider
        return full_wire_map, used_wire_map

    # Create wire order complemented by all wires in the tape mapping that are not in the order yet
    full_wire_order = list(wire_order) + [wire for wire in full_wire_map if wire not in wire_order]
    used_wire_order = list(wire_order) + [wire for wire in used_wire_map if wire not in wire_order]

    if not show_all_wires:
        # Filter out wires that are in wire_order but not in full_wire_map/used_wire_map
        full_wire_order = [wire for wire in full_wire_order if wire in full_wire_map]
        used_wire_order = [wire for wire in used_wire_order if wire in used_wire_map]

    # Create consecutive integer mapping from ordered list
    full_wire_map = {wire: ind for ind, wire in enumerate(full_wire_order)}
    used_wire_map = {wire: ind for ind, wire in enumerate(used_wire_order)}

    return full_wire_map, used_wire_map


def swap_adjoint_control(op: Adjoint) -> Controlled:
    """Rewrite Adjoint(Controlled(U)) as Controlled(Adjoint(U)) for drawing."""
    controlled = op.base
    return ops.ctrl(
        ops.adjoint(controlled.base),
        control=controlled.control_wires,
        control_values=controlled.control_values,
        work_wires=controlled.work_wires,
        work_wire_type=controlled.work_wire_type,
    )


def unwrap_temporary_and(op):
    """Return the controls, target, values, and direction of a possibly wrapped elbow.

    Return ``None`` for other operations, whose usual drawing is preserved.
    """
    control_wires, control_values, adjoint = [], [], False
    while isinstance(op, (Controlled, Adjoint)):
        if isinstance(op, Controlled):
            control_wires.extend(op.control_wires)
            control_values.extend(op.control_values)
        else:
            adjoint = not adjoint
        op = op.base
    if not isinstance(op, TemporaryAND):
        return None
    return (
        control_wires + list(op.wires[:-1]),
        op.wires[-1],
        control_values + list(op.control_values),
        adjoint,
    )


def unwrap_controls(op):
    """Unwraps nested controlled operations for drawing.

    Controlled operations may themselves contain controlled operations; check
    for any nesting of operators when drawing so that we correctly identify
    and label _all_ control and target qubits.

    Args:
        op (.Operation): A PennyLane operation.

    Returns:
        Wires, List: The control wires of the operation, along with any associated
        control values.

    """

    control_wires = Wires([])
    control_values = []

    if not isinstance(op, Controlled):
        return control_wires, control_values, op

    control_wires = op.control_wires
    control_values = list(op.control_values)
    base = op.base

    base_ctrl_wires, base_ctrl_values, base_base = unwrap_controls(base)
    return control_wires + base_ctrl_wires, control_values + base_ctrl_values, base_base


@singledispatch
def _get_meas(op, bit_map, wire_map):  # pylint: disable=unused-argument
    return [], None


@_get_meas.register
def _get_subroutine_mcms(op: SubroutineOp, bit_map, wire_map):
    _meas = []
    for mcm in (mcm for mv in _get_subroutine_mvs(op) for mcm in mv.measurements):
        if mcm in bit_map:
            _meas.append(mcm)
    return _meas, max({wire_map[w] for w in op.wires})


@_get_meas.register(MidMeasure)
@_get_meas.register(PauliMeasure)
def _get_mm(op: MidMeasure | PauliMeasure, bit_map, wire_map):
    if op not in bit_map:
        return [], None
    return [op], max({wire_map[w] for w in op.wires})


@_get_meas.register
def _get_c(op: Conditional, bit_map, wire_map):
    if len(op.wires) == 0:
        return op.meas_val.measurements, max(wire_map.values())
    return op.meas_val.measurements, max({wire_map[w] for w in op.wires})


@_get_meas.register
def _get_mp(op: MeasurementProcess, bit_map, wire_map):
    if op.mv is None:
        return [], None
    if isinstance(op.mv, MeasurementValue):
        return op.mv.measurements, None
    return [m.measurements[0] for m in op.mv], None


def cwire_connections(layers, bit_map, wire_map):
    """Extract the information required for classical control wires.

    Args:
        layers (List[List[.Operator, .MeasurementProcess]]): the operations and measurements sorted
            into layers via ``drawable_layers``. Measurement layers may be appended to operation layers.
        bit_map (Dict): Dictionary containing mid-circuit measurements that are used for
            classical conditions or measurement statistics as keys.
        wire_map (Dict): Dictionary mapping wire labels to their vertical drawing indices.

    Returns:
        dict, dict, dict: The first dictionary is the updated ``bit_map``, potentially with
        some mid-circuit measurements mapped to new (smaller) classical wires. The second and third
        dictionaries have the classical wires as keys and lists of lists as values, with the outer
        list running over different (re)usages of the classical wire. For the second dictionary,
        the inner lists contain the indices of the accessed layers, for the third dictionary,
        they contain the measured quantum wires and the largest quantum wire of conditionally
        applied operations (no entries for terminal statistics of mid-circuit measurements).

    >>> from pennylane2.drawer.utils import cwire_connections
    >>> from pennylane2.drawer.drawable_layers import drawable_layers
    >>> with qp.queuing.AnnotatedQueue() as q:
    ...     m0 = qp.measure(0)
    ...     m1 = qp.measure(1)
    ...     qp.cond(m0 & m1, qp.Y)(0)
    ...     qp.cond(m0, qp.S)(3)
    >>> tape = qp.tape.QuantumScript.from_queue(q)
    >>> bit_map = {m0.measurements[0]: 0, m1.measurements[0]: 1}
    >>> wire_map = {wire: wire for wire in tape.wires}
    >>> layers = drawable_layers(tape, wire_map=wire_map, bit_map=bit_map)
    >>> new_bit_map, cwire_layers, cwire_wires = cwire_connections(layers, bit_map, wire_map)
    >>> new_bit_map == bit_map # No reusage happening
    True
    >>> cwire_layers
    {0: [[0, 2, 3]], 1: [[1, 2]]}
    >>> cwire_wires
    {0: [[0, 0, 3]], 1: [[1, 0]]}

    From this information, we can see that classical wire ``0`` is active in layers
    0, 2, and 3 while classical wire ``1`` is active in layers 1 and 2, with both classical
    wires being used only once (the outer lists all have length 1). The first "active"
    layer will always be the one with the mid circuit measurement.
    """
    if len(bit_map) == 0:
        return bit_map, {}, {}

    old_cwires = list(bit_map.values())
    connected_layers = {cwire: [] for cwire in old_cwires}
    connected_wires = {cwire: [] for cwire in old_cwires}

    for layer_idx, layer in enumerate(layers):
        for op in layer:
            _meas, con_wire = _get_meas(op, bit_map, wire_map)

            for m in _meas:
                cwire = bit_map[m]
                connected_layers[cwire].append(layer_idx)
                if con_wire is not None:
                    connected_wires[cwire].append(con_wire)

    bit_map, connected_layers, connected_wires = _try_line_reuse(
        bit_map, connected_layers, connected_wires
    )

    return bit_map, connected_layers, connected_wires


def _try_line_reuse(order_map, connected_layers, connected_wires: None | dict):
    # Extract (start, end) tuples (incl end) where each cwire is occupied with old bit map
    occupation = {
        line: (min(con_layer), max(con_layer)) for line, con_layer in connected_layers.items()
    }
    # Mark until where each line is currently occupied during the following loop.
    # Start with -1 for each line
    occ_ends = -np.ones(len(order_map))
    # Write a map from old lines to new lines
    squash_map = {}
    for line, occ in occupation.items():
        # Find the first line that is currently not occupied, i.e. that has its occupation end
        # before the current occ starts (first entry of occ)
        new_line = int(np.where(occ_ends < occ[0])[0][0])
        # allocate a new (or the old) line based on the first one that was free above
        squash_map[line] = new_line
        # Update the occupation end of the newly allocated cwire
        occ_ends[new_line] = occ[1]
    # Create an inverted map that maps new lines to all old lines that are mapped to it
    inv_squash_map = {new_line: [] for new_line in squash_map.values()}
    for old_line in order_map.values():
        inv_squash_map[squash_map[old_line]].append(old_line)

    # Collect the connected layers from all old lines that are being mapped to the same new line
    connected_layers = {
        new_line: [connected_layers[w] for w in old_line]
        for new_line, old_line in inv_squash_map.items()
    }
    # Collect the connected wires from all old lines that are being mapped to the same new cwire
    if connected_wires:
        connected_wires = {
            new_line: [connected_wires[w] for w in old_lines]
            for new_line, old_lines in inv_squash_map.items()
        }
    # Update order map according to the condensed/reused cwires
    new_order_map = {op: squash_map[line] for op, line in order_map.items()}
    return new_order_map, connected_layers, connected_wires


def transform_deferred_measurements_tape(tape):
    """Helper function to replace MeasurementValues with wires for tapes using
    deferred measurements."""
    if not any(isinstance(op, (MidMeasure, PauliMeasure)) for op in tape.operations) and any(
        m.mv is not None for m in tape.measurements
    ):
        new_measurements = []
        for m in tape.measurements:
            if m.mv is not None:
                new_m = type(m)(wires=m.wires)
                new_measurements.append(new_m)
            else:
                new_measurements.append(m)
        new_tape = tape.copy(measurements=new_measurements)
        return new_tape

    return tape
