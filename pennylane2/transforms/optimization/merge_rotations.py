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
"""Transform for merging adjacent rotations of the same type in a quantum circuit."""

from functools import partial

import pennylane2 as qp
from pennylane2.core.qscript import QuantumScript, QuantumScriptBatch
from pennylane2.core.queuing import QueuingManager
from pennylane2.decomposition import gate_sets
from pennylane2.ops.op_math import Adjoint
from pennylane2.ops.qubit.attributes import composable_rotations
from pennylane2.transforms import transform
from pennylane2.typing import PostprocessingFn

from .optimization_utils import find_next_gate, fuse_rot_angles, stack_angles


@partial(transform, pass_name="merge-rotations")
def merge_rotations(
    tape: QuantumScript, atol=1e-8, include_gates=None
) -> tuple[QuantumScriptBatch, PostprocessingFn]:
    r"""Quantum transform to combine rotation gates of the same type that act sequentially.

    If the combination of two rotations produces an angle that is close to 0,
    neither gate will be applied.

    Args:
        tape (QNode or QuantumScript or Callable): A quantum circuit (QNode or quantum function).
        atol (float):
            After fusion of gates, if the fused angle :math:`\theta` is such that
            :math:`|\theta|\leq \text{atol}`, no rotation gate will be applied.
        include_gates (None or list[str]): A list of specific operations to merge. If
            set to ``None`` (default), all operations in the
            :attr:`~pennylane2.ops.qubit.attributes.composable_rotations` attribute will be merged.
            Otherwise, only the operations whose names match those in the list will undergo merging.

    .. note::
        The ``atol`` and ``include_gates`` arguments are not supported within a :func:`~.qjit`
        workflow.

    Returns:
        qnode (QNode) or quantum function (Callable) or tuple[List[QuantumScript], function]: The transformed circuit as described in :func:`qp.transform <pennylane2.transform>`.

    **Example**

    You can apply ``merge_rotations`` to a quantum function.

    .. code-block:: python

        def qfunc(x, y, z):
            qp.RX(x, wires=0)
            qp.RX(y, wires=0)
            qp.CNOT(wires=[1, 2])
            qp.RY(y, wires=1)
            qp.Hadamard(wires=2)
            qp.CRZ(z, wires=[2, 0])
            qp.RY(-y, wires=1)
            return qp.expval(qp.Z(0))

    The circuit before optimization:

    >>> dev = qp.device("default.qubit")
    >>> qnode = qp.QNode(qfunc, dev)
    >>> print(qp.draw(qnode)(1, 2, 3))
    0: ──RX(1.00)──RX(2.00)─╭RZ(3.00)────────────┤  <Z>
    1: ─╭●─────────RY(2.00)─│──────────RY(-2.00)─┤
    2: ─╰X─────────H────────╰●───────────────────┤

    By inspection, we can combine the two ``RX`` rotations on the first qubit.
    On the second qubit, we have a cumulative angle of 0, and the gates will cancel.

    >>> optimized_qnode = merge_rotations(qnode)
    >>> print(qp.draw(optimized_qnode)(1, 2, 3))
    0: ──RX(3.00)────╭RZ(3.00)─┤  <Z>
    1: ─╭●───────────│─────────┤
    2: ─╰X─────────H─╰●────────┤

    It is also possible to explicitly specify which rotations ``merge_rotations`` should
    merge using the ``include_gates`` argument. For example, if in the above
    circuit we wanted only to merge the "RX" gates, we could do so as follows:

    >>> optimized_qfunc = merge_rotations(qfunc, include_gates=["RX"])
    >>> optimized_qnode = qp.QNode(optimized_qfunc, dev)
    >>> print(qp.draw(optimized_qnode)(1, 2, 3))
    0: ──RX(3.00)───────────╭RZ(3.00)────────────┤  <Z>
    1: ─╭●─────────RY(2.00)─│──────────RY(-2.00)─┤
    2: ─╰X─────────H────────╰●───────────────────┤


    .. details::
        :title: Usage Details

        When merging two :class:`~.pennylane2.Rot` gates, there are a number of details to consider:

        First, the output angles are not always defined uniquely, because Euler angles are not
        unique for some rotations. ``merge_rotations`` makes a particular choice in
        this case.

        Second, ``merge_rotations`` is not differentiable everywhere when used on ``Rot``.
        It has singularities for specific rotation angles where the derivative will be NaN.

        Finally, this function can be numerically unstable near singular points.
        It is therefore recommended to use it with 64-bit floating point precision angles.

        For a mathematical derivation of the fusion of two ``Rot`` gates, see the documentation
        of :func:`~.pennylane2.transforms.single_qubit_fusion`.

    .. details::
        :title: Usage with qjit

        There are three key differences to note when using ``merge_rotations`` with ``qjit``:

        * ``merge_rotations`` must be applied to a QNode. Quantum functions are not supported as input.

        * The ``atol`` and ``include_gates`` arguments are not available with ``merge_rotations``
          when used with ``qjit``, and an error will be raised if either arguments are specified.

        * Only the following gates can be optimized by ``merge_rotations`` with ``qjit``:

          - :class:`qp.RX <pennylane2.RX>`,
          - :class:`qp.CRX <pennylane2.CRX>`,
          - :class:`qp.RY <pennylane2.RY>`,
          - :class:`qp.CRY <pennylane2.CRY>`,
          - :class:`qp.RZ <pennylane2.RZ>`,
          - :class:`qp.CRZ <pennylane2.CRZ>`,
          - :class:`qp.PhaseShift <pennylane2.PhaseShift>`,
          - :class:`qp.ControlledPhaseShift <pennylane2.ControlledPhaseShift>`,
          - :class:`qp.Rot <pennylane2.Rot>`,
          - :class:`qp.CRot <pennylane2.CRot>`,
          - :class:`qp.MultiRZ <pennylane2.MultiRZ>`.

        .. code-block:: python

            dev = qp.device("lightning.qubit", wires=1)

            @qp.qjit
            @qp.transforms.merge_rotations
            @qp.qnode(dev)
            def circuit():
                qp.RX(0.1, wires=0)
                qp.RX(0.2, wires=0)
                return qp.expval(qp.PauliZ(0))

        >>> print(qp.analyze(circuit, level=1)()) # doctest: +SKIP
        Device: lightning.qubit
        Device wires: 1
        Shots: Shots(total=None)
        Level: After merge-rotations
        <BLANKLINE>
        Quantum operations:
        - Total: 1
          - RX: 1
        Measurement processes:
        - expval(PauliZ): 1
        Circuit Depth: Not computed

        Additionally, the ``merge_rotations`` transform supports
        `loop-boundary optimization <https://pennylane.ai/compilation/loop-boundary-optimization>`_.

        For more technical information on how this transform behaves, consult the Catalyst
        documentation for :func:`catalyst.passes.merge_rotations`.

    """

    # Expand away adjoint ops
    def stop_at(obj):
        return not isinstance(obj, Adjoint)

    [expanded_tape], _ = qp.devices.preprocess.decompose(
        tape,
        target_gates=gate_sets.ALL_OPS,
        stopping_condition=stop_at,
        name="merge_rotations",
        error=qp.operation.DecompositionUndefinedError,
        strict=False,
    )
    list_copy = expanded_tape.operations
    new_operations = []
    while len(list_copy) > 0:
        current_gate = list_copy[0]

        # If a specific list of operations is specified, check and see if our
        # op is in it, then try to merge. If not, queue and move on.
        if include_gates is not None:
            if current_gate.name not in include_gates:
                new_operations.append(current_gate)
                list_copy.pop(0)
                continue

        # Check if the rotation is composable; if it is not, move on.
        if current_gate not in composable_rotations:
            new_operations.append(current_gate)
            list_copy.pop(0)
            continue

        # Find the next gate that acts on the same wires
        next_gate_idx = find_next_gate(current_gate.wires, list_copy[1:])

        # If no such gate is found (either there simply is none, or there are other gates
        # "in the way", queue the operation and move on
        if next_gate_idx is None:
            new_operations.append(current_gate)
            list_copy.pop(0)
            continue

        # We need to use stack to get this to work and be differentiable in all interfaces
        cumulative_angles = stack_angles(current_gate.parameters)
        angles_cancel = False
        interface = qp.math.get_interface(cumulative_angles)
        # As long as there is a valid next gate, check if we can merge the angles
        while next_gate_idx is not None:
            # Get the next gate
            next_gate = list_copy[next_gate_idx + 1]

            # If next gate is of the same type, we can merge the angles
            if isinstance(current_gate, type(next_gate)) and current_gate.wires == next_gate.wires:
                list_copy.pop(next_gate_idx + 1)
                next_params = stack_angles(next_gate.parameters, like=interface)
                # jax-jit does not support cast_like
                if not qp.math.is_tracer(cumulative_angles):
                    next_params = qp.math.cast_like(next_params, cumulative_angles)

                # The Rot gate must be treated separately
                if isinstance(current_gate, qp.Rot):
                    # The angles are in the first axis here, but fuse_rot_angles has them in the
                    # last one
                    cumulative_angles = qp.math.moveaxis(
                        fuse_rot_angles(
                            qp.math.moveaxis(cumulative_angles, 0, -1),
                            qp.math.moveaxis(next_params, 0, -1),
                        ),
                        -1,
                        0,
                    )
                    # For the Rot gate, the angles can cancel in a non-trivial way
                    # e.g. Rot(φ,0,-φ) = RZ(φ) RY(0) RZ(-φ) = RZ(0) = I.
                    test_angles = qp.math.stack(
                        [cumulative_angles[0] + cumulative_angles[2], cumulative_angles[1]]
                    )
                # Other, single-parameter rotation gates just have the angle summed
                else:
                    cumulative_angles = cumulative_angles + next_params
                    test_angles = cumulative_angles
                angles_cancel = qp.math.allclose(test_angles, 0.0, atol=atol, rtol=0)
            # If it is not, we need to stop
            else:
                break

            # If we did merge, look now at the next gate
            next_gate_idx = find_next_gate(current_gate.wires, list_copy[1:])

        # If we are tracing/jitting or differentiating, don't perform any conditional checks and
        # apply the operation regardless of the angles. Otherwise, only apply if
        # the rotation angle is non-trivial.
        if (
            qp.math.is_tracer(cumulative_angles)
            or qp.math.requires_grad(cumulative_angles)
            or not angles_cancel
        ):
            with QueuingManager.stop_recording():
                new_operations.append(
                    current_gate.__class__(*cumulative_angles, wires=current_gate.wires)
                )

        # Remove the first gate from the working list
        list_copy.pop(0)

    new_tape = tape.copy(operations=new_operations)

    def null_postprocessing(results):
        """A postprocessing function returned by a transform that only converts the batch of results
        into a result for a single ``QuantumScript``.
        """
        return results[0]

    return [new_tape], null_postprocessing
