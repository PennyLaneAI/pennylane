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


"""Built-in decomposition rules for templates.subroutines.select_thc."""

from collections import Counter
from math import pi

import numpy as np

from pennylane2 import capture, math
from pennylane2.core.operator import abstractify
from pennylane2.decomposition import add_decomps, register_resources
from pennylane2.ops import (
    CNOT,
    PPR_4,
    SWAP,
    Hadamard,
    S,
    X,
    Z,
    adjoint,
    change_op_basis,
    ctrl,
)
from pennylane2.ops.op_math.change_op_basis2 import _change_op_basis_abstract
from pennylane2.ops.subcircuit import subcircuit
from pennylane2.templates.subroutines.arithmetic.semi_adder import SemiAdder
from pennylane2.templates.subroutines.multix import MultiX
from pennylane2.templates.subroutines.qrom import QROM
from pennylane2.templates.subroutines.qrom_load import QROMLoad
from pennylane2.templates.subroutines.select_thc import SelectTHC, _angle_batches, select_thc_wires
from pennylane2.typing import Wire
from pennylane2.wires import Wires, WiresLike


def _cascade_angles(leaf):
    r"""Givens angles :math:`\theta_p` mapping ``leaf`` onto :math:`\lvert e_0 \rangle`.

    Zeroes the vector from its last coordinate inwards, so row ``0`` of the resulting
    :math:`U` is the normalized ``leaf`` and :math:`U^\dagger Z_1 U` is the reflection about
    it. Only :math:`N/2 - 1` angles are needed rather than a full :math:`\mathcal{O}(N^2)`
    Givens network, because that sandwich depends on :math:`U` only through row ``0``.

    Args:
        leaf (tuple[float]): the vector to rotate, shape ``(N/2,)``. Its norm is irrelevant;
            the angles are scale invariant.

    Returns:
        the ``N/2 - 1`` angles, where entry ``p`` belongs to the pair
        ``(p, p + 1)``. Empty for a single orbital.

    Raises:
        ValueError: if ``leaf`` is the zero vector.
    """
    vec = math.reshape(math.asarray(leaf, dtype=float), -1)
    if math.shape(vec)[0] <= 1:
        return math.zeros(0)
    if math.norm(vec) < 1e-15:
        raise ValueError("Cannot build a rotation from a zero vector.")

    # Each step of the cascade replaces vec[p] by the norm of the suffix it has just
    # zeroed, so the angles have a closed form. Only the last coordinate keeps its sign,
    # which is what puts the final angle in (-pi, 0] when leaf[-1] is negative.
    suffix = math.sqrt(math.cumsum(vec[::-1] ** 2)[::-1])
    suffix = math.concatenate([suffix[:-1], vec[-1:]])
    return math.arctan2(suffix[1:], vec[:-1])


def _build_qrom_givens_data(chi, t_eigenvectors, beth, one_body_table, batches):
    r"""Build the incremental ``QROM`` tables of quantized Givens angles.

    Each row holds the ``beth``-bit angles that rotate one leaf onto
    :math:`\lvert e_0 \rangle`, one field per pair in the batch. Since ``QROM`` writes with an
    XOR, table :math:`b` is stored as its difference with table :math:`b - 1`, which carries
    the angle register from one batch to the next instead of erasing and reloading it. The
    first table is absolute, so it loads into the zeroed angle register.

    Args:
        chi (tuple[tuple[float]]): the THC leaf matrix, shape ``(M, N/2)``, addressed by the index
            register.
        t_eigenvectors (tuple[tuple[float]]): the one-body eigenvectors as columns, shape
            ``(N/2, N/2)``. Ignored when ``one_body_table=False``.
        beth (int): bits of precision per Givens angle.
        one_body_table (bool): if ``True``, the ``N/2`` rows of the eigenvectors follow the
            ``M`` rows of ``chi``. ``_SelectTHCBasis`` loads the two parts with separate
            ``QROM`` calls.
        batches (Sequence[Sequence[int]]): the Givens pairs of each batch, in application
            order, as returned by ``_angle_batches``.

    Returns:
        list[list[list[int]]]: one ``QROM`` table per batch, empty when there are no pairs
        to rotate.
    """
    if not batches:
        return []

    leaves = list(math.asarray(chi, dtype=float))
    if one_body_table:
        t_eig = math.asarray(t_eigenvectors, dtype=float)
        leaves += list(math.transpose(t_eig))

    # The quantized angles are the last point where this is array math: ``QROM`` takes
    # classical bitstrings, so the grid indices are pulled out as Python ints here and the
    # tables below are built with plain integer arithmetic.
    levels = 1 << beth
    thetas = math.stack([_cascade_angles(leaf) for leaf in leaves])
    grid = math.floor(-math.mod(2.0 * thetas, 4.0 * pi) / (4.0 * pi) * levels)
    # ``_LoadedGivens`` realises each angle shifted by 2 pi, which is half the grid. Index
    # values without a row leave the register at zero, which then realises
    # (Z x Z) SE(-2 pi / 2^beth). PREPARE gives those values no amplitude, except nu = M in the
    # second sandwich, where the reflection is off and the frame cancels.
    half_grid = levels // 2
    grid = [[(int(value) + half_grid) % levels for value in row] for row in grid]

    # Only the last batch can be short, so the first sets the width of the angle register
    # and the rest fill a prefix.
    width = len(batches[0]) * beth

    def _row(angles, batch):
        bits = [(angles[p] >> (beth - 1 - j)) & 1 for p in batch for j in range(beth)]
        return bits + [0] * (width - len(bits))

    tables = [[_row(angles, batch) for angles in grid] for batch in batches]
    return [tables[0]] + [
        [[cur ^ prev for cur, prev in zip(row, previous)] for row, previous in zip(table, before)]
        for table, before in zip(tables[1:], tables[:-1])
    ]


def _loaded_rz_rotations_resources(angle_wires, gradient_wires, work_wires, **_):
    flip = ctrl(MultiX([1] * len(angle_wires), Wire[len(angle_wires)]), control=Wire[1])
    adder = SemiAdder(Wire[len(angle_wires)], gradient_wires, work_wires)
    return {
        _change_op_basis_abstract(flip, adder, flip): 1,
        _change_op_basis_abstract(flip, adjoint(adder), flip): 1,
    }


@subcircuit(
    wire_argnames=("wires", "angle_wires", "gradient_wires", "work_wires"),
    arg_specs={"wires": Wire[2]},
)
@register_resources(_loaded_rz_rotations_resources)
def _LoadedRZRotations(
    wires: WiresLike, angle_wires: WiresLike, gradient_wires: WiresLike, work_wires: WiresLike
):
    r""":math:`R_z(\theta/2)_0 \otimes R_z(-\theta/2)_1`, with the angle held in ``angle_wires``.

    Each rotation is one addition of the loaded value onto the phase gradient register, with
    the control moved onto the loaded bits by a ``CNOT`` layer.
    """
    bits = [1] * len(angle_wires)
    change_op_basis(
        ctrl(MultiX(bits, wires=angle_wires), control=wires[0]),
        SemiAdder(angle_wires, gradient_wires, work_wires),
        ctrl(MultiX(bits, wires=angle_wires), control=wires[0]),
    )
    change_op_basis(
        ctrl(MultiX(bits, wires=angle_wires), control=wires[1]),
        adjoint(SemiAdder(angle_wires, gradient_wires, work_wires)),
        ctrl(MultiX(bits, wires=angle_wires), control=wires[1]),
    )


def _loaded_givens_resources(angle_wires, gradient_wires, work_wires, **_):
    rotations = _LoadedRZRotations(Wire[2], Wire[len(angle_wires)], gradient_wires, work_wires)
    frame = (PPR_4(1, "XX", wires=Wire[2]), PPR_4(-1, "XX", wires=Wire[2]))
    return {_change_op_basis_abstract(frame[0], rotations, frame[1]): 1}


@subcircuit(
    wire_argnames=("wires", "angle_wires", "gradient_wires", "work_wires"),
    arg_specs={"wires": Wire[2]},
)
@register_resources(_loaded_givens_resources)
def _LoadedGivens(
    wires: WiresLike, angle_wires: WiresLike, gradient_wires: WiresLike, work_wires: WiresLike
):
    r"""The Givens rotation of ``wires`` by the angle held in ``angle_wires``.

    This is the phase-gradient compilation of Section III.C of `Lee et al. (2021)
    <https://arxiv.org/abs/2011.03494>`_. Each rule realises the Givens rotation as
    ``_LoadedRZRotations`` in a Clifford frame. Here, the frame is

    .. math::

        \mathrm{SE}(\theta) = e^{i\pi X_0 X_1/4}
        \left[R_z(\theta/2)_0 \otimes R_z(-\theta/2)_1\right]
        e^{-i\pi X_0 X_1/4} ,

    so the only Cliffords are the two ``PPR_4`` rotations. ``basis_change_ry`` is the
    alternative frame.

    Loading the value :math:`k` into the ``beth`` wires of ``angle_wires`` realises
    ``SingleExcitation`` at :math:`\theta = 2\pi - 2\pi (2k + 1) / 2^{\mathrm{beth}}`. The
    :math:`2\pi` comes from leaving out a :math:`Z` correction on each wire, and
    ``_build_qrom_givens_data`` stores the angles with it undone. ``work_wires`` are the
    zeroed wires of the :class:`~.SemiAdder`, at least ``beth`` of them.
    """
    change_op_basis(
        PPR_4(1, "XX", wires=wires),
        _LoadedRZRotations(wires, angle_wires, gradient_wires, work_wires),
        PPR_4(-1, "XX", wires=wires),
    )


@subcircuit(arg_specs={"wires": Wire[2]})
@register_resources({Hadamard: 3, CNOT: 1, S: 1, adjoint(S(Wire[1])): 1})
def _LoadedGivensRYFrame(wires: WiresLike):
    Hadamard(wires[0])
    CNOT(wires=wires)
    S(wires[0])
    Hadamard(wires[0])
    adjoint(S(wires[1]))
    Hadamard(wires[1])


def _loaded_givens_ry_resources(angle_wires, gradient_wires, work_wires, **_):
    frame = _LoadedGivensRYFrame(Wire[2])
    rotations = _LoadedRZRotations(Wire[2], Wire[len(angle_wires)], gradient_wires, work_wires)
    return {_change_op_basis_abstract(frame, rotations, adjoint(frame)): 1}


@register_resources(_loaded_givens_ry_resources, name="basis_change_ry")
def loaded_givens_basis_change_ry(wires, angle_wires, gradient_wires, work_wires, **_):
    r"""Decompose ``_LoadedGivens`` using the ``basis_change_ry`` strategy.

    .. math::

        \mathrm{SE}(\theta) = \left(\mathrm{CNOT}_{01} H_0\right)^\dagger
        \left[R_y(-\theta/2)_0 \otimes R_y(-\theta/2)_1\right]
        \left(\mathrm{CNOT}_{01} H_0\right) ,
        \qquad R_y(\alpha) = S H R_z(\alpha) H S^\dagger = S^\dagger H R_z(-\alpha) H S ,

    using the second form of :math:`R_y` on wire 0 and the first on wire 1, which leaves
    ``_LoadedRZRotations`` in the frame of ``_LoadedGivensRYFrame``.
    """
    change_op_basis(
        _LoadedGivensRYFrame(wires),
        _LoadedRZRotations(wires, angle_wires, gradient_wires, work_wires),
    )


add_decomps(_LoadedGivens, loaded_givens_basis_change_ry)


# pylint: disable-next=too-many-arguments
def _apply_loaded_rotation(psi_down, angle_wires, beth, pairs, gradient_wires, work_wires):
    """Apply the Givens rotations of one batch, whose angles are held in ``angle_wires``.

    Args:
        psi_down (Sequence[int]): the ``N/2`` spatial orbitals :math:`U` acts on
        angle_wires (Sequence[int]): the loaded angle register, ``beth`` bits per pair
        beth (int): bits of precision per Givens angle
        pairs (Sequence[int]): the Givens pairs of this batch, in application order
        gradient_wires (Sequence[int]): the ``beth + 1`` wires of the phase gradient register
        work_wires (Sequence[int]): at least ``beth`` zeroed wires. Up to the first ``beth + 2``
            are the scratch of :class:`~.SemiAdder`, which its ``semi_adder_ppm`` rule needs.

    """
    for slot, p in enumerate(pairs):
        _LoadedGivens(
            [psi_down[p], psi_down[p + 1]],
            angle_wires[slot * beth : (slot + 1) * beth],
            gradient_wires,
            work_wires[: beth + 2],
        )


def _select_basis_resources(  # pylint: disable=too-many-arguments
    rotation_data,
    system_wires,
    control_wires,
    gradient_wires,
    angle_wires,
    work_wires,
    one_body_wires=(),
):
    """Return the routing, QROM and loaded-rotation resources of one basis change."""
    beth, batches, tables = rotation_data
    swap = ctrl(
        SWAP(Wire[2]),
        control=Wire[1],
        work_wires=Wire[len(angle_wires) + len(work_wires)],
        work_wire_type="zeroed",
    )
    resources = Counter({swap: len(system_wires) // 2})
    n_one_body = len(system_wires) // 2 if len(one_body_wires) > 0 else 0
    for i, table in enumerate(tables):
        qrom_class = QROMLoad if i == 0 else QROM
        resources[
            qrom_class(
                table[: len(table) - n_one_body],
                control_wires=Wire[len(control_wires) - 1],
                target_wires=angle_wires,
                work_wires=work_wires,
            )
        ] += 1
        if n_one_body:
            resources[
                QROM(
                    table[len(table) - n_one_body :],
                    control_wires=Wire[len(one_body_wires)],
                    target_wires=angle_wires,
                    work_wires=work_wires,
                )
            ] += 1
            resources[X] += 2
    num_pairs = sum(len(batch) for batch in batches)
    if num_pairs:
        adder_work = Wire[min(len(work_wires), beth + 2)]
        resources[_LoadedGivens(Wire[2], Wire[beth], gradient_wires, adder_work)] += num_pairs
    return resources


@subcircuit(
    compilable_argnames=("rotation_data",),
    wire_argnames=(
        "system_wires",
        "control_wires",
        "gradient_wires",
        "angle_wires",
        "work_wires",
        "one_body_wires",
    ),
)
@register_resources(_select_basis_resources)
def _SelectTHCBasis(  # pylint: disable=too-many-arguments
    rotation_data: tuple,
    system_wires: WiresLike,
    control_wires: WiresLike,
    gradient_wires: WiresLike,
    angle_wires: WiresLike,
    work_wires: WiresLike = (),
    one_body_wires: WiresLike = (),
):
    """Route the spin sector and load each batch of Givens rotations.

    Args:
        rotation_data (tuple): the precision, Givens-pair batches and QROM tables. If
            ``one_body_wires`` is given, the last ``N/2`` rows of each table are the one-body
            rows.
        system_wires (Sequence[int]): the spin-down and spin-up orbitals
        control_wires (Sequence[int]): the spin flag followed by the address of the two-body
            rows
        gradient_wires (Sequence[int]): the prepared phase-gradient register
        angle_wires (Sequence[int]): the angle register, left loaded until uncomputation
        work_wires (Sequence[int]): zeroed QROM and adder scratch, restored before returning
        one_body_wires (Sequence[int]): the one-body flag followed by the address of the
            one-body rows. Empty if there are none.
    """
    beth, batches, tables = rotation_data
    n_half = len(system_wires) // 2
    for down, up in zip(system_wires[:n_half], system_wires[n_half:], strict=True):
        ctrl(
            SWAP(wires=[down, up]),
            control=control_wires[0],
            work_wires=Wires(angle_wires) + Wires(work_wires),
            work_wire_type="zeroed",
        )
    n_one_body = n_half if len(one_body_wires) > 0 else 0
    for i, (table, batch) in enumerate(zip(tables, batches, strict=True)):
        # The first two-body table is absolute and the angle register is zeroed, so it is a
        # QROMLoad whose adjoint can unload it with measurements. That adjoint runs after the
        # one-body rows are unloaded, so the angle register is zeroed on the one-body branch,
        # where the QROMLoad loads nothing. Later tables XOR onto the register.
        qrom_class = QROMLoad if i == 0 else QROM
        qrom_class(
            table[: len(table) - n_one_body],
            control_wires=control_wires[1:],
            target_wires=angle_wires,
            work_wires=work_wires,
        )
        if n_one_body:
            # On the two-body branch the angle register is loaded, so this cannot be a QROMLoad.
            X(one_body_wires[0])
            QROM(
                table[len(table) - n_one_body :],
                control_wires=one_body_wires,
                target_wires=angle_wires,
                work_wires=work_wires,
            )
            X(one_body_wires[0])
        _apply_loaded_rotation(
            system_wires[:n_half], angle_wires, beth, batch, gradient_wires, work_wires
        )


def _select_half(  # pylint: disable=too-many-arguments
    chi,
    t_eigenvectors,
    beth,
    system_wires,
    index_wires,
    flag_wires,
    gradient_wires,
    work_wires,
    num_batches=1,
    one_body_table=False,
    skip_one_body=False,
):
    r"""Apply one :math:`V = U^\dagger Z_1 U` sandwich of the THC ``SELECT`` oracle.

    This is the kernel of Fig. 5 of `Lee et al. (2021)
    <https://arxiv.org/abs/2011.03494>`_. It is emitted as a single
    :func:`~.change_op_basis` so that a control placed on this sandwich falls only on the
    :math:`Z_1` reflection.

    Args:
        chi (tuple[tuple[float]]): the THC leaf matrix, shape ``(M, N/2)``
        t_eigenvectors (tuple[tuple[float]]): the one-body eigenvectors as columns, shape
            ``(N/2, N/2)``. Required when ``one_body_table=True``, ignored otherwise.
        beth (int): bits of precision per Givens angle
        system_wires (Sequence[int]): the ``N`` spin orbitals
        index_wires (Sequence[int]): the ``ceil(log2(M + 1))`` wires of the THC index
            addressing the rotation table
        flag_wires (Sequence[int]): three wires, the success flag, the one-body
            flag and the spin flag
        gradient_wires (Sequence[int]): the ``beth + 1`` wires holding the phase gradient state.
            This is assumed to be prepared on entry and left unchanged, as it is reused between
            ``PREPARE`` and ``SELECT`` oracles.
        work_wires (Sequence[int]): clean scratch, returned to :math:`\lvert 0 \rangle`
        num_batches (int): the number of batches the Givens angles are loaded in. The
            default of ``1`` loads all of them at once; larger values shrink
            ``work_wires`` at the cost of more ``QROM`` loads.
        one_body_table (bool): flag to check if the ``QROM`` address is extended by the
            one-body flag and the one-body rotations are loaded
        skip_one_body (bool): if ``False``, the :math:`Z_1` reflection is controlled on the
            success flag alone, as in the first sandwich of Fig. 5. If ``True``, it carries
            a second control, the open circle on the :math:`\lvert \nu = M \rangle`
            wire of the second sandwich in Fig. 5, so the reflection is switched off on the
            one-body block and this half acts as the identity there.

    Raises:
        ValueError: if a register has the wrong size, or if ``t_eigenvectors`` has the
            wrong shape when ``one_body_table=True``.
    """
    chi = math.asarray(chi, dtype=float)
    M, n_half = chi.shape
    n = math.ceil_log2(M + 1)
    req = select_thc_wires(M, 2 * n_half, beth, num_batches)
    batches, width = _angle_batches(n_half, num_batches)
    n_angle = width * beth if batches else 0

    if len(system_wires) != 2 * n_half:
        raise ValueError(f"system_wires must have {2 * n_half} entries; got {len(system_wires)}.")
    if len(index_wires) != n:
        raise ValueError(f"index_wires must have {n} entries for M={M}; got {len(index_wires)}.")
    if len(flag_wires) != 3:
        raise ValueError(f"flag_wires must have 3 entries; got {len(flag_wires)}.")
    if len(gradient_wires) != beth + 1:
        raise ValueError(
            f"gradient_wires must have beth + 1 = {beth + 1} entries; got {len(gradient_wires)}."
        )
    if len(work_wires) < req["work_wires"]:
        raise ValueError(
            f"work_wires must have at least {req['work_wires']} entries for M={M}, "
            f"N/2={n_half}, beth={beth}; got {len(work_wires)}."
        )
    if one_body_table and math.shape(t_eigenvectors) != (n_half, n_half):
        raise ValueError(
            f"t_eigenvectors must have shape ({n_half}, {n_half}); "
            f"got {math.shape(t_eigenvectors)}."
        )

    succ, edge, spin = flag_wires
    # The QROM restores its work wires before the adder runs, so the two share the pool.
    # ``angle_wires`` holds the loaded angles while the sandwich is open, so ``qrom_work`` is
    # the only part of the pool that is zeroed for the ops between the two QROM calls.
    qrom_work = list(work_wires[n_angle:])
    tables = _build_qrom_givens_data(chi, t_eigenvectors, beth, one_body_table, batches)
    # The index register is sized by PREPARE, which needs the ``nu = M`` sentinel, but each
    # QROM only addresses its own rows, so the top index wires may be always in |0> and are
    # left out of the address. A QROM loads nothing beyond its rows, so the one-body flag on
    # top of an address restricts the QROM to the flag being in |0>.
    if one_body_table:
        control_wires = [spin, edge] + list(index_wires)[n - math.ceil_log2(M) :]
        one_body_wires = [edge] + list(index_wires)[n - math.ceil_log2(n_half) :]
    else:
        control_wires = [spin] + list(index_wires)[n - math.ceil_log2(max(M, n_half)) :]
        one_body_wires = []
    rotation_data = (
        beth,
        tuple(tuple(batch) for batch in batches),
        tuple(tuple(tuple(row) for row in table) for table in tables),
    )
    z_control, z_values = ([succ, edge], [1, 0]) if skip_one_body else ([succ], [1])
    return change_op_basis(
        _SelectTHCBasis(
            rotation_data,
            system_wires,
            control_wires,
            gradient_wires,
            work_wires[:n_angle],
            qrom_work,
            one_body_wires,
        ),
        ctrl(
            Z(system_wires[0]),
            control=z_control,
            control_values=z_values,
            work_wires=qrom_work,
            work_wire_type="zeroed",
        ),
    )


def _index_swap_resources(mu_wires, work_wires, **_):
    """Return the controlled register and spin swaps."""
    swap = ctrl(SWAP(Wire[2]), control=Wire[1], work_wires=work_wires, work_wire_type="zeroed")
    return {swap: len(mu_wires) + 1}


@subcircuit(wire_argnames=("mu_wires", "nu_wires", "flag_wires", "work_wires"))
@register_resources(_index_swap_resources)
def _THCIndexSwaps(
    mu_wires: WiresLike, nu_wires: WiresLike, flag_wires: WiresLike, work_wires: WiresLike
):
    """Swap both index registers and the spin flags under the sentinel control."""
    edge, spin1, spin2 = flag_wires
    for first, second in zip(mu_wires, nu_wires, strict=True):
        ctrl(
            SWAP(wires=[first, second]),
            control=edge,
            work_wires=work_wires,
            work_wire_type="zeroed",
        )
    ctrl(SWAP(wires=[spin1, spin2]), control=edge, work_wires=work_wires, work_wire_type="zeroed")


# pylint: disable-next=too-many-arguments
def _index_swaps(mu_wires, nu_wires, edge, spin1, spin2, work_wires):
    r"""Exchange the two index registers and the two spin flags off the one-body block.

    The swaps are conditioned on :math:`\nu \neq M`, so they are emitted as a
    :func:`~.change_op_basis` around an ``X`` on ``edge``: a control placed on this block then
    falls only on the swaps, not on the two bit flips.

    Args:
        mu_wires (Sequence[int]): the wires of the first THC index
        nu_wires (Sequence[int]): the wires of the second THC index
        edge (int): the one-body sentinel flag
        spin1 (int): the spin flag of the first sandwich
        spin2 (int): the spin flag of the second sandwich
        work_wires (Sequence[int]): zeroed scratch for the controlled swaps
    """

    return change_op_basis(
        X(edge), _THCIndexSwaps(mu_wires, nu_wires, [edge, spin1, spin2], work_wires)
    )


def _select_thc_standard_resources(  # pylint: disable=too-many-arguments
    chi,
    t_eigenvectors,
    beth,
    system_wires,
    index_wires,
    flag_wires,
    gradient_wires,
    work_wires,
    num_batches=1,
):
    """Return the top-level resources of the SelectTHC decomposition."""
    sizes = [
        len(system_wires),
        len(index_wires),
        len(flag_wires),
        len(gradient_wires),
        len(work_wires),
    ]
    offsets = np.cumsum([0] + sizes)
    concrete_wires = [
        range(int(start), int(stop)) for start, stop in zip(offsets[:-1], offsets[1:])
    ]
    system, index, flags, gradient, work = concrete_wires
    n = math.ceil_log2(len(chi) + 1)
    mu_wires = list(index[:n])
    nu_wires = list(index[n:])
    succ, edge, _, spin1, spin2 = flags

    # Resource keys use placeholder wires and must not emit executable capture equations.
    with capture.pause():
        first_half = _select_half(
            chi,
            t_eigenvectors,
            beth,
            system,
            mu_wires,
            [succ, edge, spin1],
            gradient,
            work,
            num_batches=num_batches,
            one_body_table=True,
        )
        second_half = _select_half(
            chi,
            t_eigenvectors,
            beth,
            system,
            nu_wires,
            [succ, edge, spin2],
            gradient,
            work,
            num_batches=num_batches,
            skip_one_body=True,
        )
        swaps = _index_swaps(mu_wires, nu_wires, edge, spin1, spin2, work)

    resources = Counter(abstractify(op) for op in (first_half, second_half, swaps))
    resources[X] += 1
    return resources


@register_resources(_select_thc_standard_resources, name="selected_basis_rotations")
def select_thc_standard(  # pylint: disable=too-many-arguments
    chi,
    t_eigenvectors,
    beth,
    system_wires,
    index_wires,
    flag_wires,
    gradient_wires,
    work_wires,
    num_batches=1,
    **_,
):
    """Decompose ``SelectTHC`` using the ``selected_basis_rotations`` strategy."""
    M = len(chi)
    n = math.ceil_log2(M + 1)
    mu_wires = index_wires[:n]
    nu_wires = index_wires[n : 2 * n]
    succ, edge, swap, spin1, spin2 = flag_wires

    # 1. V on mu in the first spin sector, the only sandwich acting on the one-body block.
    _select_half(
        chi,
        t_eigenvectors,
        beth,
        system_wires,
        mu_wires,
        [succ, edge, spin1],
        gradient_wires,
        work_wires,
        num_batches=num_batches,
        one_body_table=True,
    )

    # 2. V on nu in the other spin sector, switched off on the one-body block.
    _select_half(
        chi,
        t_eigenvectors,
        beth,
        system_wires,
        nu_wires,
        [succ, edge, spin2],
        gradient_wires,
        work_wires,
        num_batches=num_batches,
        skip_one_body=True,
    )

    # 3. Exchange the two indices and the two spin flags, and flip the qubit that
    #    controls the mu <-> nu swap. This applies X to the auxiliary qubit and swaps the mu and nu
    #    registers, implementing the step between Eqs. (38) and (39) of arXiv:2011.03494
    #    that makes SELECT self-inverse.
    _index_swaps(mu_wires, nu_wires, edge, spin1, spin2, work_wires)
    X(swap)


add_decomps(SelectTHC, select_thc_standard)
