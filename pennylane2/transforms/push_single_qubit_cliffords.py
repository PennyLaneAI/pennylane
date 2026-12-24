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
"""Frontend for Catalyst's ``push-single-qubit-cliffords`` compilation pass."""

from pennylane2.transforms.core import transform


def push_single_qubit_cliffords_setup_inputs():
    r"""Move single-qubit Clifford Pauli product rotations (PPRs),
    :math:`\exp(-iP\tfrac{\pi}{4})` and :math:`\exp(-iP\tfrac{\pi}{2})` with
    :math:`P \in \{X, Y, Z\}`, towards the end of the circuit.

    .. warning::

        This transform must be applied within a workflow compiled with :func:`pennylane2.qjit`,
        as it is a frontend for Catalyst's ``push-single-qubit-cliffords`` compilation pass.
        Consult the Catalyst documentation for more information.

    .. note::

        This transform is intended to be used after converting the circuit to Pauli-based
        computation, e.g., with :func:`~.transforms.to_ppr`.

    A single-qubit Clifford :math:`C` is moved past an operation :math:`G` using
    :math:`G C = C (C^\dagger G C)`. Conjugation only changes the Pauli letter of :math:`G` on the
    Clifford's qubit, and possibly its sign, so the passed operation keeps its support and its
    rotation angle magnitude. Cliffords are moved past

    - Clifford, non-Clifford and arbitrary-angle PPRs (of any weight),
    - Pauli product measurements (PPMs), including multiplexed ones, whose outcome sign is flipped
      when needed,
    - ``for`` loops, ``while`` loops, ``if`` statements and ``switch`` statements, whose bodies
      are conjugated, provided the qubit is carried through the region as the same loop argument
      or result.

    Cliffords :math:`D` left at the end of the body :math:`V` of a ``for`` loop with a fixed number
    of iterations :math:`n` are moved out of the loop as :math:`D^n` if they commute with the body,
    since then :math:`(DV)^n = D^n V^n`.

    Adjacent single-qubit Cliffords on the same qubit are fused into a shortest equivalent sequence
    of at most two PPRs, with a global phase correction. A run of three or more Cliffords is always
    fused, and a pair only if both act about the same axis or both are Paulis.

    The pass stops at operations that are not PBC operations and at the end of a block. If the
    qubit is then only measured by terminal measurements or discarded, the Clifford is removed:
    Pauli observables of expectation values and variances are conjugated, negating expectation
    values if needed, and computational basis samples, counts and probabilities absorb Cliffords
    about the :math:`Z` axis. Conditional Cliffords are not moved but are conjugated when another
    Clifford is moved past them.

    For more information on PPRs, check out the
    `Compilation Hub <https://pennylane.ai/compilation/pauli-product-rotations>`_.

    Args:
        tape (QNode): A quantum circuit.

    Returns:
        :class:`QNode <pennylane2.QNode>`

    .. seealso::
        :func:`~.transforms.to_ppr`, :func:`~.transforms.commute_ppr`,
        :func:`~.transforms.merge_ppr_ppm`

    **Example**

    .. code-block:: python

        @qp.qjit
        @qp.transforms.push_single_qubit_cliffords
        @qp.transforms.to_ppr
        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def circuit():
            qp.H(0)
            qp.T(0)
            qp.CNOT([0, 1])
            return qp.expval(qp.Z(0))

    The Hadamard gate is moved past the ``T`` gate, turning it into a :math:`\pi/8` rotation about
    :math:`X`, and past the :math:`ZX` part of the ``CNOT`` gate, turning it into an :math:`XX`
    rotation. The single-qubit Cliffords that end up on qubit 0 are absorbed into the measured
    observable, which becomes :math:`X`, and the one on qubit 1 is removed because qubit 1 is not
    measured. We can see this by comparing the circuit before and after the pass:

    >>> print(qp.analyze(circuit, level=1)())
    Device: lightning.qubit
    Device wires: 2
    Shots: Shots(total=None)
    Level: After to-ppr
    <BLANKLINE>
    Quantum operations:
    - Total: 10
      - GlobalPhase: 3
      - PPR-pi/4-w1: 5
      - PPR-pi/4-w2: 1
      - PPR-pi/8-w1: 1
    Measurement processes:
    - expval(PauliZ): 1
    PBC Depths:
    - Any commuting depth: 3
    - Qubit disjoint depth: 6
    >>> print(qp.analyze(circuit, level=2)())
    Device: lightning.qubit
    Device wires: 2
    Shots: Shots(total=None)
    Level: After push-single-qubit-cliffords
    <BLANKLINE>
    Quantum operations:
    - Total: 5
      - GlobalPhase: 3
      - PPR-pi/4-w2: 1
      - PPR-pi/8-w1: 1
    Measurement processes:
    - expval(PauliX): 1
    PBC Depths:
    - Any commuting depth: 1
    - Qubit disjoint depth: 2

    All five single-qubit Clifford PPRs are gone, and the measured observable changed from
    :math:`Z` to :math:`X`.
    """
    return (), {}


push_single_qubit_cliffords = transform(
    pass_name="push-single-qubit-cliffords", setup_inputs=push_single_qubit_cliffords_setup_inputs
)
