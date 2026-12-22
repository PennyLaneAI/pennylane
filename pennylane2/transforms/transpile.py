"""
Contains the transpiler transform.
"""

from __future__ import annotations

from functools import partial

import pennylane2 as qp
from pennylane2.capture import get_tracing_device
from pennylane2.core.qscript import QuantumScript, QuantumScriptBatch
from pennylane2.core.queuing import QueuingManager
from pennylane2.decomposition import gate_sets
from pennylane2.measurements import StateMP
from pennylane2.ops import LinearCombination
from pennylane2.ops import __all__ as all_ops
from pennylane2.ops.qubit import SWAP
from pennylane2.transforms import transform
from pennylane2.typing import PostprocessingFn
from pennylane2.wires import Wires


class _WireReorderedStateMP(StateMP):
    """State measurement that restores the original device wire order after transpile SWAPs.

    The generic callable transform path re-queues measurements and drops the transform
    ``processing_fn``. When a device is available through ``get_tracing_device`` during
    QNode construction, transpile embeds the transposition in this measurement instead,
    so the callable path stays correct without changing the tape / QNode-transform path.
    """

    def __init__(self, new_wire_order, original_wire_order):
        super().__init__(wires=None)
        self._new_wire_order = list(new_wire_order)
        self._original_wire_order = Wires(original_wire_order)

    def process_state(self, state, wire_order):
        res = super().process_state(state, wire_order)
        return StateMP(wires=self._original_wire_order).process_state(
            res, wire_order=Wires(self._new_wire_order)
        )

    def _flatten(self):
        metadata = (
            ("wires", self.raw_wires),
            ("new_wire_order", tuple(self._new_wire_order)),
            ("original_wire_order", self._original_wire_order),
        )
        return (None, None), metadata

    @classmethod
    def _unflatten(cls, data, metadata):
        meta = dict(metadata)
        return cls(meta["new_wire_order"], meta["original_wire_order"])


def state_transposition(results, mps, new_wire_order, original_wire_order):
    """Transpose the order of any state return.

    Args:
        results (ResultBatch): the result of executing a batch of length 1

    Keyword Args:
        mps (List[MeasurementProcess]): A list of measurements processes. At least one is a ``StateMP``
        new_wire_order (Sequence[int]): the wire order after transpile has been called
        original_wire_order (.Wires): the devices wire order

    Returns:
        Result: The result object with state dimensions transposed.

    """
    if len(mps) == 1:
        temp_mp = qp.measurements.StateMP(wires=original_wire_order)
        return temp_mp.process_state(results[0], wire_order=qp.wires.Wires(new_wire_order))
    new_results = list(results[0])
    for i, mp in enumerate(mps):
        if isinstance(mp, qp.measurements.StateMP):
            temp_mp = qp.measurements.StateMP(wires=original_wire_order)
            new_res = temp_mp.process_state(
                new_results[i], wire_order=qp.wires.Wires(new_wire_order)
            )
            new_results[i] = new_res
    return tuple(new_results)


def _process_measurements(expanded_tape, device_wires):
    measurements = expanded_tape.measurements.copy()
    if device_wires:
        for i, m in enumerate(measurements):
            if not isinstance(m, qp.measurements.StateMP) and not m.wires:
                measurements[i] = type(m)(wires=device_wires)

    return measurements


@transform
def transpile(
    tape: QuantumScript, coupling_map, device=None
) -> tuple[QuantumScriptBatch, PostprocessingFn]:
    """Transpile a circuit according to a desired coupling map

    .. warning::

        This transform does not yet support measurements of Hamiltonians or tensor products of observables. If a circuit
        is passed which contains these types of measurements, a ``NotImplementedError`` will be raised.

    Args:
        tape (QNode or QuantumScript or Callable): A quantum circuit (QNode or quantum function).
        coupling_map: Data specifying the couplings between different qubits. This data can be any format accepted by ``nx.to_networkx_graph()``,
            currently including edge list, dict of dicts, dict of lists, NetworkX graph, 2D NumPy array, SciPy sparse matrix, or PyGraphviz graph.

    Returns:
        qnode (QNode) or quantum function (Callable) or tuple[List[.QuantumScript], function]: The transformed circuit as described in :func:`qp.transform <pennylane2.transform>`.

    **Example**

    Consider the following example circuit

    .. code-block:: python

        def circuit():
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[2, 3])
            qp.CNOT(wires=[1, 3])
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[2, 3])
            qp.CNOT(wires=[0, 3])
            return qp.probs(wires=[0, 1, 2, 3])

    which, before transpiling it looks like this:

    .. code-block:: text

        0: ──╭●──────────────╭●──╭┤ Probs
        1: ──╰X──╭●──╭●──────│───├┤ Probs
        2: ──╭●──│───╰X──╭●──│───├┤ Probs
        3: ──╰X──╰X──────╰X──╰X──╰┤ Probs

    Suppose we have a device which has connectivity constraints according to the graph:

    .. code-block:: text

        0 --- 1
        |     |
        2 --- 3

    We encode this in a coupling map as a list of the edges which are present in the graph, and then pass this, together
    with the circuit, to the transpile function to get a circuit which can be executed for the specified coupling map:

    >>> dev = qp.device('default.qubit', wires=[0, 1, 2, 3])
    >>> transpiled_circuit = qp.transforms.transpile(circuit, coupling_map=[(0, 1), (1, 3), (3, 2), (2, 0)])
    >>> transpiled_qnode = qp.QNode(transpiled_circuit, dev)
    >>> print(qp.draw(transpiled_qnode)())
    0: ─╭●────────────────╭●─┤ ╭Probs
    1: ─╰X─╭●───────╭●────│──┤ ├Probs
    2: ─╭●─│──╭SWAP─│──╭X─╰X─┤ ├Probs
    3: ─╰X─╰X─╰SWAP─╰X─╰●────┤ ╰Probs

    A swap gate has been applied to wires 2 and 3, and the remaining gates have been adapted accordingly

    """
    if device is None:
        device = get_tracing_device()
    if device:
        device_wires = device.wires
    else:
        device_wires = None
    # init connectivity graph
    import networkx as nx  # pylint: disable=import-outside-toplevel

    coupling_graph = coupling_map if isinstance(coupling_map, nx.Graph) else nx.Graph(coupling_map)

    # make sure every wire is present in coupling map
    if any(wire not in coupling_graph.nodes for wire in tape.wires):
        raise ValueError(
            f"Not all wires present in coupling map! wires: {tape.wires}, coupling map: {coupling_graph.nodes}"
        )

    if any(isinstance(m.obs, (LinearCombination, qp.ops.Prod)) for m in tape.measurements):
        raise NotImplementedError(
            "Measuring expectation values of tensor products or Hamiltonians is not yet supported"
        )

    if any(len(op.wires) > 2 for op in tape.operations):
        raise NotImplementedError(
            "The transpile transform only supports gates acting on 1 or 2 qubits."
        )

    # we wrap all manipulations inside stop_recording() so that we don't queue anything due to unrolling of templates
    # or newly applied swap gates
    with QueuingManager.stop_recording():
        # this unrolls everything in the current tape (in particular templates)
        def stop_at(obj):
            if not isinstance(obj, qp.operation.Operator):
                return True
            if not obj.has_decomposition:
                return True
            return obj.name in all_ops

        [expanded_tape], _ = qp.devices.preprocess.decompose(
            tape,
            target_gates=gate_sets.ROTATIONS_PLUS_CNOT,
            stopping_condition=stop_at,
            name="transpile",
            error=qp.operation.DecompositionUndefinedError,
        )
        # make copy of ops
        list_op_copy = expanded_tape.operations.copy()
        wire_order = device_wires or tape.wires
        measurements = _process_measurements(expanded_tape, device_wires)

        gates = []

        while len(list_op_copy) > 0:
            op = list_op_copy[0]

            # gates which act on no wires (GlobalPhase) or one wire
            if len(op.wires) <= 1:
                gates.append(op)
                list_op_copy.pop(0)
                continue

            # two-qubit gates which can be handled by the coupling map
            if (
                op.wires in coupling_graph.edges
                or tuple(reversed(op.wires)) in coupling_graph.edges
            ):
                gates.append(op)
                list_op_copy.pop(0)
                continue

            # since in each iteration, we adjust indices of each op, we reset logical -> phyiscal mapping
            wire_map = {w: w for w in wire_order}

            # to make sure two qubit gates which act on non-neighbouring qubits q1, q2 can be applied, we first look
            # for the shortest path between the two qubits in the connectivity graph. We then move the q2 into the
            # neighbourhood of q1 via swap operations.
            source_wire, dest_wire = op.wires

            shortest_path = nx.algorithms.shortest_path(coupling_graph, source_wire, dest_wire)
            path_length = len(shortest_path) - 1
            wires_to_swap = [shortest_path[(i - 1) : (i + 1)] for i in range(path_length, 1, -1)]

            for w0, w1 in wires_to_swap:
                # swap wires
                gates.append(SWAP(wires=[w0, w1]))
                # update logical -> phyiscal mapping
                wire_map = {
                    k: (w0 if v == w1 else (w1 if v == w0 else v)) for k, v in wire_map.items()
                }

            # append op to gates with adjusted indices and remove from list
            gates.append(op.map_wires(wire_map))
            list_op_copy.pop(0)

            list_op_copy = [op.map_wires(wire_map) for op in list_op_copy]
            wire_order = [wire_map[w] for w in wire_order]
            measurements = [m.map_wires(wire_map) for m in measurements]
    new_tape = tape.copy(operations=gates, measurements=measurements)

    # note: no need for transposition with density matrix, so type must be StateMP but not DensityMatrixMP
    # pylint: disable-next=unidiomatic-typecheck
    any_state_mp = any(type(m) is qp.measurements.StateMP for m in measurements)

    def null_postprocessing(results):
        """A postprocessing function returned by a transform that only converts the batch of results
        into a result for a single ``QuantumScript``.
        """
        return results[0]

    if not any_state_mp or device_wires is None:
        return (new_tape,), null_postprocessing

    # While a QNode is constructing its tape, get_tracing_device() is set. The generic
    # callable path drops processing_fn, so embed the transposition into the measurement.
    # The QNode-transform / tape path runs after construct exits and keeps state_transposition.
    if get_tracing_device() is not None:
        measurements = [
            (
                _WireReorderedStateMP(wire_order, device_wires)
                # pylint: disable-next=unidiomatic-typecheck
                if type(m) is StateMP
                else m
            )
            for m in measurements
        ]
        new_tape = tape.copy(operations=gates, measurements=measurements)
        return (new_tape,), null_postprocessing

    return (new_tape,), partial(
        state_transposition,
        mps=measurements,
        new_wire_order=wire_order,
        original_wire_order=device_wires,
    )


@transpile.custom_qnode_transform
def _transpile_qnode(self, qnode, targs, tkwargs):
    """Custom qnode transform for ``transpile``."""
    if tkwargs.get("device", None):
        raise ValueError(
            "Cannot provide a 'device' value directly to the transpile decorator "
            "when transforming a QNode."
        )

    tkwargs.setdefault("device", qnode.device)
    return self.default_qnode_transform(qnode, targs, tkwargs)
