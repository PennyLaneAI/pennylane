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


"""Built-in decomposition rules for templates.subroutines.arithmetic.temporary_and."""

from collections.abc import Sequence

from pennylane2 import capture, compiler, math, ops
from pennylane2.decomposition import add_decomps, register_resources
from pennylane2.decomposition_rules.common import _normalize_control_values
from pennylane2.ops.op_math.change_op_basis2 import _change_op_basis_abstract
from pennylane2.ops.subcircuit import subcircuit
from pennylane2.templates.subroutines.arithmetic.temporary_and import TemporaryAND
from pennylane2.typing import Wire
from pennylane2.wires import WiresLike

# The number of X gates we put into resource estimates for flipping control qubits.
# We choose 2 here because it is the average over the four possible scenarios.
_number_xs = 2


@subcircuit(arg_specs={"wires": Wire[2]})
@register_resources({ops.Hadamard: 1, ops.T: 1, ops.CNOT: 1, ops.adjoint(ops.T(Wire[1])): 1})
def _TemporaryANDBasis(wires: WiresLike):
    """Change basis for the Clifford+T implementation of TemporaryAND."""
    ops.H(wires[1])
    ops.T(wires[1])
    ops.CNOT(wires)
    ops.adjoint(ops.T(wires[1]))


@register_resources(
    {
        ops.X: _number_xs,
        _change_op_basis_abstract(
            _TemporaryANDBasis(Wire[2]),
            ops.CNOT,
            ops.adjoint(_TemporaryANDBasis(Wire[2])),
        ): 1,
        ops.adjoint(ops.S(Wire[1])): 1,
    },
    exact=False,
    name="to_clifford_t",
)
def temporary_and_to_clifford_t(wires: WiresLike, control_values: Sequence[bool]):
    """Decompose ``TemporaryAND`` using the ``to_clifford_t`` strategy."""
    control_wires = wires[:2]
    if capture.enabled() or compiler.active():
        control_wires = math.asarray(control_wires, like="jax")
        control_values = math.asarray(control_values, like="jax")

    with _normalize_control_values(control_wires, control_values):
        ops.change_op_basis(
            _TemporaryANDBasis([wires[1], wires[2]]),
            ops.CNOT(wires=[wires[0], wires[2]]),
        )
        ops.adjoint(ops.S(wires=wires[2]))


@register_resources({ops.Toffoli: 1, ops.X: _number_xs}, exact=False, name="to_toffoli")
def temporary_and_to_toffoli(wires: WiresLike, control_values: Sequence[bool]):
    """Decompose ``TemporaryAND`` using the ``to_toffoli`` strategy."""
    control_wires = wires[:2]
    if capture.enabled() or compiler.active():
        control_wires = math.asarray(control_wires, like="jax")
        control_values = math.asarray(control_values, like="jax")

    with _normalize_control_values(control_wires, control_values):
        ops.Toffoli(wires)


@register_resources(
    {
        ops.X: _number_xs,
        ops.PPR_8(1, "ZZY", Wire[3]): 1,
        ops.PPR_8(-1, "ZY", Wire[2]): 2,
        ops.PPR_8(1, "Y", Wire[1]): 1,
    },
    exact=False,
    name="to_ppr",
)
def temporary_and_to_ppr(wires: WiresLike, control_values: Sequence[bool]):
    """Decompose ``TemporaryAND`` using the ``to_ppr`` strategy."""
    control_wires = wires[:2]
    if capture.enabled() or compiler.active():
        control_wires = math.asarray(control_wires, like="jax")
        control_values = math.asarray(control_values, like="jax")

    with _normalize_control_values(control_wires, control_values):
        ops.PPR_8(1, "ZZY", wires)
        ops.PPR_8(-1, "ZY", wires[1:])
        ops.PPR_8(-1, "ZY", wires[::2])
        ops.PPR_8(1, "Y", wires[2:])


add_decomps(
    TemporaryAND,
    temporary_and_to_clifford_t,
    temporary_and_to_toffoli,
    temporary_and_to_ppr,
)


@register_resources(
    {ops.Hadamard: 1, ops.MidMeasure(Wire[1], reset=True): 1, ops.CZ: 1, ops.X: _number_xs},
    exact=False,
    name="measurement",
)
def adjoint_temporary_and_measurement(base):
    r"""The implementation of adjoint TemporaryAND by mid-circuit measurements
    as found in https://arxiv.org/abs/1805.03662."""
    control_wires, control_values = base.wires[:2], base.control_values
    if capture.enabled() or compiler.active():
        control_wires = math.asarray(control_wires, like="jax")
        control_values = math.asarray(control_values, like="jax")

    with _normalize_control_values(control_wires, control_values):
        ops.Hadamard(wires=base.wires[2])
        m_0 = ops.measure(base.wires[2], reset=True)
        ops.cond(m_0, ops.CZ)(wires=base.wires[:2])


@register_resources(
    {
        ops.PauliMeasure("X", Wire[1]): 1,
        ops.PauliMeasure("Z", Wire[1]): 1,
        ops.CZ: 1,
        ops.X: _number_xs + 1,
    },
    exact=False,
    name="to_ppm",
)
def adjoint_temporary_and_to_ppm(base):
    r"""The implementation of adjoint TemporaryAND by Pauli product measurements + Pauli/Clifford
    corrections, similar to adjoint_temporary_and_measurement above from https://arxiv.org/abs/1805.03662.
    """
    control_wires, control_values = base.wires[:2], base.control_values
    if capture.enabled() or compiler.active():
        control_wires = math.asarray(control_wires, like="jax")
        control_values = math.asarray(control_values, like="jax")

    with _normalize_control_values(control_wires, control_values):
        m_0 = ops.pauli_measure("X", base.wires[2])
        ops.cond(m_0, ops.CZ)(wires=base.wires[:2])

        # Reset aux qubit to |0>
        m_1 = ops.pauli_measure("Z", base.wires[2])
        ops.cond(m_1, ops.X)(base.wires[2])


@register_resources({ops.Toffoli: 1, ops.X: _number_xs}, exact=False, name="to_toffoli")
def adjoint_temporary_and_to_toffoli(base):
    """Decompose ``Adjoint(TemporaryAND)`` using the ``to_toffoli`` strategy."""
    control_wires, control_values = base.wires[:2], base.control_values
    if capture.enabled() or compiler.active():
        control_wires = math.asarray(control_wires, like="jax")
        control_values = math.asarray(control_values, like="jax")

    with _normalize_control_values(control_wires, control_values):
        ops.Toffoli(base.wires)


add_decomps(
    "Adjoint(TemporaryAND)",
    adjoint_temporary_and_to_toffoli,
    adjoint_temporary_and_to_ppm,
    adjoint_temporary_and_measurement,
)
