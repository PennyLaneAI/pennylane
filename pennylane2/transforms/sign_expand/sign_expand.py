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
Contains the sign (and xi) decomposition tape transform, implementation of ideas from arXiv:2207.09479
"""

import json
from collections.abc import Sequence
from os import path

import numpy as np

import pennylane2 as qp
from pennylane2.core.qscript import QuantumScript, QuantumScriptBatch
from pennylane2.transforms import transform
from pennylane2.typing import PostprocessingFn


def controlled_pauli_evolution(theta, wires, pauli_word, controls):
    r"""Controlled Evolution under generic Pauli words, adapted from the decomposition of
    qp.PauliRot to suit our needs


    Args:
        theta (float): rotation angle :math:`\theta`
        pauli_word (string): the Pauli word defining the rotation
        wires (Iterable, Wires): the wires the operation acts on
        controls (List[control1, control2]): The two additional controls to implement the
          Hadamard test and the quantum signal processing part on

    Returns:
        list[LegacyOperator]: decomposition that make up the controlled evolution
    """
    active_wires, active_gates = zip(
        *[(wire, gate) for wire, gate in zip(wires, pauli_word, strict=True) if gate != "I"],
        strict=True,
    )

    ops = []
    for wire, gate in zip(active_wires, active_gates, strict=True):
        if gate in ("X", "Y"):
            ops.append(
                qp.Hadamard(wires=[wire]) if gate == "X" else qp.RX(-np.pi / 2, wires=[wire])
            )

    ops.append(qp.CNOT(wires=[controls[1], wires[0]]))
    ops.append(qp.ctrl(op=qp.MultiRZ(theta, wires=list(active_wires)), control=controls[0]))
    ops.append(qp.CNOT(wires=[controls[1], wires[0]]))

    for wire, gate in zip(active_wires, active_gates, strict=True):
        if gate in ("X", "Y"):
            ops.append(
                qp.Hadamard(wires=[wire]) if gate == "X" else qp.RX(-np.pi / 2, wires=[wire])
            )

    return ops


def evolve_under(ops, coeffs, time, controls):
    """
    Evolves under the given Hamiltonian deconstructed into its Pauli words

    Args:
        ops (List[LegacyOperator): List of Pauli words that comprise the Hamiltonian
        coeffs (List[int]): List of the respective coefficients of the Pauliwords of the Hamiltonian
        time (float): At what time to evaluate these Pauliwords
    """
    ops_temp = []
    for op, coeff in zip(ops, coeffs, strict=True):
        pauli_word = qp.pauli.pauli_word_to_string(op)
        ops_temp.append(
            controlled_pauli_evolution(
                coeff * time,
                wires=op.wires,
                pauli_word=pauli_word,
                controls=controls,
            )
        )
    return ops_temp


def calculate_xi_decomposition(hamiltonian):
    r"""
    Calculates the Xi-decomposition from the given Hamiltonian by constructing the sparse matrix
    representing the Hamiltonian, finding its spectrum and then construct projectors and
    eigenvalue spacings

    Definition of the Xi decomposition of operator O:

    .. math::
        \frac{\lambda_0 +\lambda_J}{2} \mathbb{1} + \sum_{x=1}^{J-1} \frac{\delta \lambda_x}{2}\Xi_x ,

    where the lambdas are the sorted eigenvalues of O and

    ..math::
       \Xi_x = \mathbb{1} - \sum_(j<x) 2 \Pi_j \,, \quad \delta \lambda_x = \lambda_x - \lambda_{x-1}


    Args:
      hamiltonian (qp.Hamiltonian): The pennylane2 Hamiltonian to be decomposed

    Returns:
      dEs (List[float]): The energy (E_1-E-2)/2 separating the two eigenvalues of the spectrum
      mus (List[float]): The average between the two eigenvalues (E_1+E-2)/2
      times (List[float]): The time for this term group to be evaluated/evolved at
      projs (List[np.array]): The analytical observables associated with these groups,
       to be measured by qp.Hermitian
    """
    mat = hamiltonian.sparse_matrix().toarray()
    size = len(mat)
    eigs, eigvecs = np.linalg.eigh(mat)
    norm = eigs[-1]
    proj = np.identity(size, dtype="complex64")

    def Pi(j):
        """Projector on eigenspace of eigenvalue E_i"""
        return np.outer(np.conjugate(eigvecs[:, j]), eigvecs[:, j])

    proj += -2 * Pi(0)
    last_i = 1

    dEs, mus, projs, times = [], [], [], []

    for index in range(len(eigs) - 1):
        dE = (eigs[index + 1] - eigs[index]) / 2
        if np.isclose(dE, 0):
            continue
        dEs.append(dE)
        mu = (eigs[index + 1] + eigs[index]) / 2
        mus.append(mu)
        time = np.pi / (2 * (norm + abs(mu)))
        times.append(time)

        for j in range(last_i, index + 1):
            proj += -2 * Pi(j)
            last_i = index + 1

        projs.append(proj.copy() * dE)

    return dEs, mus, times, projs


# pylint: disable-next=too-many-arguments
def construct_sgn_circuit(hamiltonian, tape, mus, times, phis, controls):
    """
    Takes a tape with state prep and ansatz and constructs the individual tapes
    approximating/estimating the individual terms of your decomposition

    Args:
      hamiltonian (qp.Hamiltonian): The pennylane Hamiltonian to be decomposed
      tape (qp.core.QuantumScript: Tape containing the circuit to be expanded into the new circuits
      mus (List[float]): The average between the two eigenvalues (E_1+E-2)/2
      times (List[float]): The time for this term group to be evaluated/evolved at
      phis (List[float]): Optimal phi values for the QSP part associated with the respective
        delta and J
      controls (List[control1, control2]): The two additional controls to implement the
          Hadamard test and the quantum signal processing part on

    Returns:
      tapes (List[qp.tape]): Expanded tapes from the original tape that measures the terms
        via the approximate sgn decomposition
    """
    coeffs = hamiltonian.terms()[0]
    tapes = []
    for mu, time in zip(mus, times, strict=True):
        added_operations = []
        # Put QSP and Hadamard test on the two auxiliarys Target and Control
        added_operations.append(qp.Hadamard(controls[0]))
        for i, phi in enumerate(phis):
            added_operations.append(qp.CRX(phi, wires=controls))
            if i == len(phis) - 1:
                added_operations.append(qp.CRY(np.pi, wires=controls))
            else:
                for ops in evolve_under(hamiltonian.terms()[1], coeffs, 2 * time, controls):
                    added_operations.extend(ops)
                added_operations.append(qp.CRZ(-2 * mu * time, wires=controls))
        added_operations.append(qp.Hadamard(controls[0]))

        operations = tape.operations + added_operations

        if isinstance(tape.measurements[0], qp.measurements.ExpectationMP):
            measurements = [qp.expval(-1 * qp.Z(controls[0]))]
        else:
            measurements = [qp.var(qp.Z(controls[0]))]

        new_tape = qp.tape.QuantumScript(operations, measurements, shots=tape.shots)

        tapes.append(new_tape)
    return tapes


@transform
def sign_expand(
    tape: QuantumScript, circuit=False, J=10, delta=0.0, controls: None | Sequence[int] = None
) -> tuple[QuantumScriptBatch, PostprocessingFn]:
    r"""
    Splits a tape measuring a (fast-forwardable) Hamiltonian expectation into mutliple tapes of
    the Xi or sgn decomposition, and provides a function to recombine the results.

    Implementation of ideas from arXiv:2207.09479

    For the calculation of variances, one assumes an even distribution of shots among the groups.

    Args:
        tape (QNode or QuantumScript): the quantum circuit used when calculating the expectation value of the Hamiltonian
        circuit (bool): Toggle the calculation of the analytical Xi decomposition or if True
          constructs the circuits of the approximate sign decomposition to measure the expectation
          value
        J (int): The times the time evolution of the hamiltonian is repeated in the quantum signal
          processing approximation of the sgn-decomposition
        delta (float): The minimal
        controls (Sequence[int]): The two additional controls to implement the
          Hadamard test and the quantum signal processing part on, have to be wires on the device

    Returns:
        qnode (pennylane2.QNode) or tuple[List[.core.QuantumScript], function]: The transformed circuit as described in :func:`qp.transform <pennylane2.transform>`.

    **Example**

    Given a Hamiltonian,

    .. code-block:: python

        H = qp.Z(0) + 0.5 * qp.Z(2) + qp.Z(1)

    a device with auxiliary qubits,

    .. code-block:: python

        dev = qp.device("default.qubit", wires=5)

    and a circuit of the form, with the transform as decorator.

    .. code-block:: python

        @qp.transforms.sign_expand(controls=(3,4))
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            qp.X(2)
            return qp.expval(H)

    >>> circuit()
    np.float64(-0.499...)

    You can also work directly on tapes:

    .. code-block:: python

        operations = [qp.Hadamard(wires=0), qp.CNOT(wires=[0, 1]), qp.X(2)]
        measurements = [qp.expval(H)]
        tape = qp.core.QuantumScript(operations, measurements)

    We can use the ``sign_expand`` transform to generate new tapes and a classical
    post-processing function for computing the expectation value of the Hamiltonian in these new decompositions

    >>> tapes, fn = qp.transforms.sign_expand(tape, controls=(3,4))

    To evaluate the circuit approximation of the decomposition one can construct the sgn-decomposition by changing the
    kwarg circuit to True:

    >>> tapes, fn = qp.transforms.sign_expand(tape, circuit=True, J=20, delta=0, controls=(3,4))
    >>> dev = qp.device("default.qubit", wires=5)
    >>> res = dev.execute(tapes)
    >>> res
    (np.float64(0.017...), np.float64(0.006...), np.float64(-0.0009...), np.float64(0.0023...), np.float64(-0.977...))
    >>> fn(res)
    np.float64(-0.476...)


    Lastly, as the paper is about minimizing variance, one can also calculate the variance of the estimator by
    changing the tape:


    .. code-block:: python

        operations = [qp.Hadamard(wires=0), qp.CNOT(wires=[0, 1]), qp.X(2)]
        measurements = [qp.var(H)]
        tape = qp.core.QuantumScript(operations, measurements)

    >>> tapes, fn = qp.transforms.sign_expand(tape, circuit=True, J=20, delta=0, controls=(3,4))
    >>> dev = qp.device("default.qubit", wires=5)
    >>> res = dev.execute(tapes)
    >>> fn(res)
    np.float64(10.108...)

    """
    if controls is None:
        raise ValueError("controls is now a required argument to sign_expand.")
    if not len(controls) == 2:
        raise ValueError("sign_expand requires two wires to be specified in sign_expand.")
    if circuit and any(wire in tape.wires for wire in controls):
        raise ValueError("Control wires must not overlap with the input tape wires.")

    path_str = path.dirname(__file__)
    with open(path_str + "/sign_expand_data.json", encoding="utf-8") as f:
        data = json.load(f)
    phis = list(filter(lambda data: data["delta"] == delta and data["order"] == J, data))[0][
        "opt_params"
    ]

    hamiltonian = tape.measurements[0].obs
    wires = hamiltonian.wires

    if (
        not isinstance(hamiltonian, qp.ops.Sum)
        or len(tape.measurements) > 1
        or not isinstance(
            tape.measurements[0], (qp.measurements.ExpectationMP, qp.measurements.VarianceMP)
        )
    ):
        raise ValueError(
            "Passed tape must end in `qp.expval(H)` or 'qp.var(H)', where H is of type `qp.ops.Sum`"
        )

    hamiltonian.compute_grouping()
    if len(hamiltonian.grouping_indices) != 1:
        raise ValueError("Passed hamiltonian must be jointly measurable")

    dEs, mus, times, projs = calculate_xi_decomposition(hamiltonian)

    if circuit:
        tapes = construct_sgn_circuit(hamiltonian, tape, mus, times, phis, controls)
        if isinstance(tape.measurements[0], qp.measurements.ExpectationMP):

            def processing_fn(res):
                products = [a * b for a, b in zip(res, dEs, strict=True)]
                return qp.math.sum(products)

        else:

            def processing_fn(res):
                products = [a * b for a, b in zip(res, dEs, strict=True)]
                return qp.math.sum(products) * len(products)

        return tapes, processing_fn

    # make one tape per observable
    tapes = []
    for proj in projs:
        if isinstance(tape.measurements[0], qp.measurements.ExpectationMP):
            measurements = [qp.expval(qp.Hermitian(proj, wires=wires))]
        else:
            measurements = [qp.var(qp.Hermitian(proj, wires=wires))]

        new_tape = qp.tape.QuantumScript(tape.operations, measurements, shots=tape.shots)

        tapes.append(new_tape)

    def processing_fn(res):  # pylint: disable=function-redefined
        return (
            qp.math.sum(res)
            if isinstance(tape.measurements[0], qp.measurements.ExpectationMP)
            else qp.math.sum(res) * len(res)
        )

    return tapes, processing_fn
