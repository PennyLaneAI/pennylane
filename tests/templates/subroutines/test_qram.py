# Copyright 2018-2025 Xanadu Quantum Technologies Inc.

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
Unit tests for the :func:`pennylane2.template.subroutines.qram` class.
"""

import re

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2 import apply, device, measure, qnode, registers, workflow
from pennylane2.core.operator import abstractify
from pennylane2.math import int_to_binary
from pennylane2.measurements import probs, state
from pennylane2.ops import CH, CSWAP, CZ, SWAP, Controlled, MultiControlledX, X
from pennylane2.templates import BasisEmbedding
from pennylane2.templates.subroutines.qram import BBQRAM, FFQRAM, HybridQRAM, SelectOnlyQRAM
from pennylane2.testing import (
    assert_decomposable,
    assert_valid,
    assert_valid_decomp_rule,
    decomp_rule_to_tape,
)
from pennylane2.typing import AbstractArray, AbstractWires, Float, Wire

has_jax = True
try:
    from jax import numpy as jnp
except ImportError:
    has_jax = False


dev = device("default.qubit")


@qnode(dev)
def bb_quantum(bitstrings, control_wires, target_wires, work_wires, address):
    BasisEmbedding(address, wires=control_wires)
    BBQRAM(
        bitstrings,
        control_wires=control_wires,
        target_wires=target_wires,
        work_wires=work_wires,
    )
    return probs(wires=target_wires)


@pytest.mark.jax
@pytest.mark.parametrize(
    (
        "bitstrings",
        "control_wires",
        "target_wires",
        "work_wires",
        "address",
        "probabilities",
    ),
    [
        (
            [
                "010",
                "111",
                "110",
                "000",
            ],
            [0, 1],
            [2, 3, 4],
            [5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
            [1, 0],  # addressed from the left
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # |110>
        ),
        (
            np.array(
                [
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                ]
            ),
            np.array([0, 1]),
            np.array([2, 3, 4]),
            np.array([5, 11, 10, 9, 6, 7, 8, 12, 13, 14]),
            [0, 1],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # |111>
        ),
        (
            [
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
            ],
            [0, 1],
            [2, 3, 4],
            [5, 6, 7, 8, 12, 13, 14, 9, 10, 11],
            [0, 0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # |010>
        ),
    ],
)
# pylint: disable-next=too-many-arguments
def test_bb_quantum(bitstrings, control_wires, target_wires, work_wires, address, probabilities):
    if has_jax and not isinstance(bitstrings[0], str) and not isinstance(bitstrings, np.ndarray):
        bitstrings, control_wires, target_wires, work_wires = (
            jnp.array(bitstrings),
            jnp.array(control_wires),
            jnp.array(target_wires),
            jnp.array(work_wires),
        )

    assert np.allclose(
        probabilities,
        bb_quantum(
            bitstrings,
            control_wires,
            target_wires,
            work_wires,
            address,
        ),
    )


@pytest.mark.parametrize(
    ("params", "error", "match"),
    [
        (
            (
                [],
                [0, 1],
                [2, 3, 4],
                [5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
            ),
            ValueError,
            "bitstrings' cannot be empty.",
        ),
        (
            (
                [[0, 0, 0], [1, 1, 1]],
                [0, 1],
                [2, 3, 4],
                [5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
            ),
            ValueError,
            "bitstrings.shape[0] must be 2^(len(control_wires)).",
        ),
        (
            (
                [
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                ],
                [0, 1],
                [2, 3],
                [4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
            ),
            ValueError,
            "len(target_wires) must equal bitstring length.",
        ),
        (
            (
                [
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                ],
                [0, 1],
                [2, 3, 4],
                [5, 6, 7, 8, 9, 10, 11, 12, 13],
            ),
            ValueError,
            "work_wires must have length 10.",
        ),
    ],
)
def test_raises(params, error, match):
    with pytest.raises(error, match=re.escape(match)):
        BBQRAM(*params)


@pytest.mark.parametrize(
    (
        "bitstrings",
        "control_wires",
        "target_wires",
        "bus",
        "dir_wires",
        "portL_wires",
        "portR_wires",
    ),
    [
        (
            [
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
            ],
            [0, 1],
            [2, 3, 4],
            5,
            [6, 7, 8],
            [9, 10, 11],
            [12, 13, 14],
        ),
        (
            [
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
            ],
            [0, 1],
            [2, 3, 4],
            5,
            [11, 10, 9],
            [6, 7, 8],
            [12, 13, 14],
        ),
        (
            [
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
            ],
            [0, 1],
            [2, 3, 4],
            5,
            [6, 7, 8],
            [12, 13, 14],
            [9, 10, 11],
        ),
    ],
)
@pytest.mark.xfail_if_capture(reason="Come back to this when we port BBQRAM [sc-129953]")
@pytest.mark.usefixtures("enable_and_disable_capture")
def test_bbqram_decomposition_new(  # pylint: disable=too-many-arguments
    bitstrings,
    control_wires,
    target_wires,
    bus,
    dir_wires,
    portL_wires,
    portR_wires,
):
    op = BBQRAM(
        bitstrings,
        control_wires,
        target_wires,
        [bus] + dir_wires + portL_wires + portR_wires,
    )

    assert_decomposable(op)


@qnode(dev)
# pylint: disable-next=too-many-arguments
def hybrid_quantum(bitstrings, control_wires, target_wires, work_wires, k, address):
    BasisEmbedding(int_to_binary(address, len(control_wires)), wires=control_wires)
    HybridQRAM(
        bitstrings,
        control_wires=control_wires,
        target_wires=target_wires,
        work_wires=work_wires,
        k=k,
    )
    return probs(wires=target_wires)


@pytest.mark.jax
@pytest.mark.parametrize(
    (
        "bitstrings",
        "control_wires",
        "target_wires",
        "work_wires",
        "k",
        "address",
        "probabilities",
        "expected_circuit",
    ),
    [
        (
            np.array(
                [
                    "010",
                    "111",
                    "110",
                    "000",
                ]
            ),
            np.array([0, 1]),
            np.array([2, 3, 4]),
            np.array([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]),
            0,
            2,  # addressed from the left
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # |110>
            [
                BasisEmbedding([1, 0], wires=[0, 1]),
                X(5),
                CSWAP(wires=[5, 0, 6]),
                CSWAP(wires=[5, 6, 7]),
                CSWAP(wires=[5, 1, 6]),
                Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7]),
                Controlled(SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]),
                CSWAP(wires=[5, 10, 8]),
                CSWAP(wires=[5, 13, 9]),
                CH(wires=[5, 2]),
                CSWAP(wires=[5, 2, 6]),
                Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7]),
                Controlled(SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]),
                Controlled(SWAP(wires=[10, 14]), control_wires=[5, 8]),
                Controlled(
                    SWAP(wires=[10, 11]), control_wires=[5, 8], control_values=[True, False]
                ),
                Controlled(SWAP(wires=[13, 15]), control_wires=[5, 9]),
                Controlled(
                    SWAP(wires=[13, 12]), control_wires=[5, 9], control_values=[True, False]
                ),
                CZ(wires=[5, 14]),
                CZ(wires=[5, 12]),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[13, 12]), control_wires=[5, 9], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[13, 15]), control_wires=[5, 9])),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[10, 11]), control_wires=[5, 8], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[10, 14]), control_wires=[5, 8])),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7])),
                CSWAP(wires=[5, 2, 6]),
                CH(wires=[5, 2]),
                CH(wires=[5, 3]),
                CSWAP(wires=[5, 3, 6]),
                Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7]),
                Controlled(SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]),
                Controlled(SWAP(wires=[10, 14]), control_wires=[5, 8]),
                Controlled(
                    SWAP(wires=[10, 11]), control_wires=[5, 8], control_values=[True, False]
                ),
                Controlled(SWAP(wires=[13, 15]), control_wires=[5, 9]),
                Controlled(
                    SWAP(wires=[13, 12]), control_wires=[5, 9], control_values=[True, False]
                ),
                CZ(wires=[5, 11]),
                CZ(wires=[5, 14]),
                CZ(wires=[5, 12]),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[13, 12]), control_wires=[5, 9], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[13, 15]), control_wires=[5, 9])),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[10, 11]), control_wires=[5, 8], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[10, 14]), control_wires=[5, 8])),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7])),
                CSWAP(wires=[5, 3, 6]),
                CH(wires=[5, 3]),
                CH(wires=[5, 4]),
                CSWAP(wires=[5, 4, 6]),
                Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7]),
                Controlled(SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]),
                Controlled(SWAP(wires=[10, 14]), control_wires=[5, 8]),
                Controlled(
                    SWAP(wires=[10, 11]), control_wires=[5, 8], control_values=[True, False]
                ),
                Controlled(SWAP(wires=[13, 15]), control_wires=[5, 9]),
                Controlled(
                    SWAP(wires=[13, 12]), control_wires=[5, 9], control_values=[True, False]
                ),
                CZ(wires=[5, 14]),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[13, 12]), control_wires=[5, 9], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[13, 15]), control_wires=[5, 9])),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[10, 11]), control_wires=[5, 8], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[10, 14]), control_wires=[5, 8])),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7])),
                CSWAP(wires=[5, 4, 6]),
                CH(wires=[5, 4]),
                qp.adjoint(CSWAP(wires=[5, 13, 9])),
                qp.adjoint(CSWAP(wires=[5, 10, 8])),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7])),
                qp.adjoint(CSWAP(wires=[5, 1, 6])),
                qp.adjoint(CSWAP(wires=[5, 6, 7])),
                qp.adjoint(CSWAP(wires=[5, 0, 6])),
                X(5),
            ],
        ),
        (
            [
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
            ],
            [0, 1],
            [2, 3, 4],
            [5, 6, 7, 10, 13],
            1,
            0,  # addressed from the left
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # |010>
            [
                BasisEmbedding([0, 0], wires=[0, 1]),
                MultiControlledX(wires=[0, 5], control_values=[False]),
                CSWAP(wires=[5, 1, 6]),
                CSWAP(wires=[5, 6, 7]),
                CH(wires=[5, 2]),
                CSWAP(wires=[5, 2, 6]),
                Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7]),
                Controlled(SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]),
                CZ(wires=[5, 13]),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7])),
                CSWAP(wires=[5, 2, 6]),
                CH(wires=[5, 2]),
                CH(wires=[5, 3]),
                CSWAP(wires=[5, 3, 6]),
                Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7]),
                Controlled(SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]),
                CZ(wires=[5, 10]),
                CZ(wires=[5, 13]),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7])),
                CSWAP(wires=[5, 3, 6]),
                CH(wires=[5, 3]),
                CH(wires=[5, 4]),
                CSWAP(wires=[5, 4, 6]),
                Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7]),
                Controlled(SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]),
                CZ(wires=[5, 13]),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7])),
                CSWAP(wires=[5, 4, 6]),
                CH(wires=[5, 4]),
                qp.adjoint(CSWAP(wires=[5, 6, 7])),
                qp.adjoint(CSWAP(wires=[5, 1, 6])),
                MultiControlledX(wires=[0, 5], control_values=[False]),
                MultiControlledX(wires=[0, 5]),
                CSWAP(wires=[5, 1, 6]),
                CSWAP(wires=[5, 6, 7]),
                CH(wires=[5, 2]),
                CSWAP(wires=[5, 2, 6]),
                Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7]),
                Controlled(SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]),
                CZ(wires=[5, 10]),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7])),
                CSWAP(wires=[5, 2, 6]),
                CH(wires=[5, 2]),
                CH(wires=[5, 3]),
                CSWAP(wires=[5, 3, 6]),
                Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7]),
                Controlled(SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]),
                CZ(wires=[5, 10]),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7])),
                CSWAP(wires=[5, 3, 6]),
                CH(wires=[5, 3]),
                CH(wires=[5, 4]),
                CSWAP(wires=[5, 4, 6]),
                Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7]),
                Controlled(SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]),
                qp.adjoint(
                    Controlled(
                        SWAP(wires=[6, 10]), control_wires=[5, 7], control_values=[True, False]
                    )
                ),
                qp.adjoint(Controlled(SWAP(wires=[6, 13]), control_wires=[5, 7])),
                CSWAP(wires=[5, 4, 6]),
                CH(wires=[5, 4]),
                qp.adjoint(CSWAP(wires=[5, 6, 7])),
                qp.adjoint(CSWAP(wires=[5, 1, 6])),
                MultiControlledX(wires=[0, 5]),
            ],
        ),
    ],
)
def test_hybrid_quantum(  # pylint: disable=too-many-arguments
    bitstrings,
    control_wires,
    target_wires,
    work_wires,
    k,
    address,
    probabilities,
    expected_circuit,
):
    if has_jax and not isinstance(bitstrings[0], str) and not isinstance(bitstrings, np.ndarray):
        bitstrings, control_wires, target_wires, work_wires = (
            jnp.array(bitstrings),
            jnp.array(control_wires),
            jnp.array(target_wires),
            jnp.array(work_wires),
        )

    real_probs = hybrid_quantum(
        bitstrings,
        control_wires,
        target_wires,
        work_wires,
        k,
        address,
    )
    assert np.allclose(probabilities, real_probs)
    tape = workflow.construct_tape(hybrid_quantum, level="device")(
        bitstrings,
        control_wires,
        target_wires,
        work_wires,
        k,
        address,
    )
    assert tape.operations == expected_circuit


@pytest.mark.parametrize(
    (
        "bitstrings",
        "control_wires",
        "target_wires",
        "signal",
        "bus",
        "dir_wires",
        "portL_wires",
        "portR_wires",
        "k",
    ),
    [
        (
            [
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
            ],
            [0, 1],
            [2, 3, 4],
            5,
            6,
            [7, 8, 9],
            [10, 11, 12],
            [13, 14, 15],
            0,
        ),
        (
            [
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
            ],
            [0, 1],
            [2, 3, 4],
            5,
            6,
            [7],
            [10],
            [13],
            1,
        ),
    ],
)
@pytest.mark.xfail_if_capture(reason="Come back to this when we port HybridQRAM [sc-129954]")
@pytest.mark.usefixtures("enable_and_disable_capture")
def test_hybrid_decomposition_new(  # pylint: disable=too-many-arguments
    bitstrings,
    control_wires,
    target_wires,
    signal,
    bus,
    dir_wires,
    portL_wires,
    portR_wires,
    k,
):
    op = HybridQRAM(
        bitstrings,
        control_wires=control_wires,
        target_wires=target_wires,
        work_wires=[signal] + [bus] + dir_wires + portL_wires + portR_wires,
        k=k,
    )
    assert_decomposable(op)


@pytest.mark.parametrize(
    ("params", "error", "match"),
    [
        (
            ([], [0, 1], [2, 3, 4], [5, 6, 7, 8, 9, 10, 11, 12, 13, 14], 0),
            ValueError,
            "bitstrings' cannot be empty.",
        ),
        (
            (
                [[0, 0, 0], [1, 1, 1]],
                [0, 1],
                [2, 3, 4],
                [5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
                0,
            ),
            ValueError,
            "bitstrings.shape[0] must be 2^(len(control_wires)).",
        ),
        (
            (
                [
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                ],
                [0, 1],
                [2, 3],
                [4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
                1,
            ),
            ValueError,
            "len(target_wires) must equal bitstring length.",
        ),
        (
            (
                [
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                ],
                [0, 1],
                [2, 3, 4],
                [5, 6, 7, 8, 9, 10, 11, 12, 13],
                0,
            ),
            ValueError,
            "work_wires must have length 11",
        ),
        (
            (
                [
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                ],
                [0, 1],
                [2, 3, 4],
                [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                3,
            ),
            ValueError,
            "k must satisfy 0 <= k < len(control_wires).",
        ),
        (
            (
                [
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                ],
                [],
                [2, 3, 4],
                [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                0,
            ),
            ValueError,
            "len(control_wires) must be > 0",
        ),
    ],
)
def test_hybrid_raises(params, error, match):
    with pytest.raises(error, match=re.escape(match)):
        HybridQRAM(*params)


@qnode(dev)
def select_only_quantum(  # pylint: disable=too-many-arguments
    bitstrings, control_wires, target_wires, select_wires, select_value, address
):
    BasisEmbedding(int_to_binary(address, len(control_wires)), wires=control_wires)
    SelectOnlyQRAM(
        bitstrings,
        control_wires=control_wires,
        target_wires=target_wires,
        select_wires=select_wires,
        select_value=select_value,
    )
    return probs(wires=target_wires)


@pytest.mark.jax
@pytest.mark.parametrize(
    (
        "bitstrings",
        "control_wires",
        "target_wires",
        "select_wires",
        "select_value",
        "address",
        "probabilities",
        "expected_circuit",
    ),
    [
        (
            [
                "010",
                "111",
                "110",
                "000",
                "010",
                "111",
                "110",
                "000",
                "010",
                "111",
                "110",
                "000",
                "010",
                "111",
                "110",
                "000",
            ],
            [0, 1],
            [2, 3, 4],
            [5, 6],
            0,
            3,  # addressed from the left
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # |000>
            [
                BasisEmbedding([1, 1], wires=[0, 1]),
                X(5),
                X(6),
                X(0),
                X(1),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                X(5),
                X(6),
                X(0),
                X(1),
                X(5),
                X(6),
                X(0),
                MultiControlledX(wires=[5, 6, 0, 1, 2], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 4], control_values=[True, True, True, True]),
                X(5),
                X(6),
                X(0),
                X(5),
                X(6),
                X(1),
                MultiControlledX(wires=[5, 6, 0, 1, 2], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                X(5),
                X(6),
                X(1),
                X(5),
                X(6),
                X(5),
                X(6),
            ],
        ),
        (
            np.array(
                [
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                ]
            ),
            np.array([0, 1]),
            np.array([2, 3, 4]),
            np.array([5, 6]),
            0,  # Note: if this were set to 1, the test would not pass... due to the select.
            2,
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # |110>
            [
                BasisEmbedding([1, 0], wires=[0, 1]),
                X(5),
                X(6),
                X(0),
                X(1),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                X(5),
                X(6),
                X(0),
                X(1),
                X(5),
                X(6),
                X(0),
                MultiControlledX(wires=[5, 6, 0, 1, 2], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 4], control_values=[True, True, True, True]),
                X(5),
                X(6),
                X(0),
                X(5),
                X(6),
                X(1),
                MultiControlledX(wires=[5, 6, 0, 1, 2], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                X(5),
                X(6),
                X(1),
                X(5),
                X(6),
                X(5),
                X(6),
            ],
        ),
        (
            np.array(
                [
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                ]
            ),
            np.array([0, 1]),
            np.array([2, 3, 4]),
            np.array([5, 6]),
            None,
            1,
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # |111>
            [
                BasisEmbedding([0, 1], wires=[0, 1]),
                X(5),
                X(6),
                X(0),
                X(1),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                X(5),
                X(6),
                X(0),
                X(1),
                X(5),
                X(6),
                X(0),
                MultiControlledX(wires=[5, 6, 0, 1, 2], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 4], control_values=[True, True, True, True]),
                X(5),
                X(6),
                X(0),
                X(5),
                X(6),
                X(1),
                MultiControlledX(wires=[5, 6, 0, 1, 2], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                X(5),
                X(6),
                X(1),
                X(5),
                X(6),
                X(5),
                X(6),
                X(5),
                X(0),
                X(1),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                X(5),
                X(0),
                X(1),
                X(5),
                X(0),
                MultiControlledX(wires=[5, 6, 0, 1, 2], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 4], control_values=[True, True, True, True]),
                X(5),
                X(0),
                X(5),
                X(1),
                MultiControlledX(wires=[5, 6, 0, 1, 2], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                X(5),
                X(1),
                X(5),
                X(5),
                X(6),
                X(0),
                X(1),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                X(6),
                X(0),
                X(1),
                X(6),
                X(0),
                MultiControlledX(wires=[5, 6, 0, 1, 2], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 4], control_values=[True, True, True, True]),
                X(6),
                X(0),
                X(6),
                X(1),
                MultiControlledX(wires=[5, 6, 0, 1, 2], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                X(6),
                X(1),
                X(6),
                X(6),
                X(0),
                X(1),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                X(0),
                X(1),
                X(0),
                MultiControlledX(wires=[5, 6, 0, 1, 2], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 4], control_values=[True, True, True, True]),
                X(0),
                X(1),
                MultiControlledX(wires=[5, 6, 0, 1, 2], control_values=[True, True, True, True]),
                MultiControlledX(wires=[5, 6, 0, 1, 3], control_values=[True, True, True, True]),
                X(1),
            ],
        ),
        (
            [
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
            ],
            [0, 1],
            [2, 3, 4],
            [],
            None,
            0,
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # |010>
            [
                BasisEmbedding([0, 0], wires=[0, 1]),
                X(0),
                X(1),
                MultiControlledX(wires=[0, 1, 3]),
                X(0),
                X(1),
                X(0),
                MultiControlledX(wires=[0, 1, 2]),
                MultiControlledX(wires=[0, 1, 3]),
                MultiControlledX(wires=[0, 1, 4]),
                X(0),
                X(1),
                MultiControlledX(wires=[0, 1, 2]),
                MultiControlledX(wires=[0, 1, 3]),
                X(1),
            ],
        ),
    ],
)
def test_select_only_quantum(  # pylint: disable=too-many-arguments
    bitstrings,
    control_wires,
    target_wires,
    select_wires,
    select_value,
    address,
    probabilities,
    expected_circuit,
):
    if has_jax and not isinstance(bitstrings[0], str) and not isinstance(bitstrings, np.ndarray):
        bitstrings, control_wires, target_wires, select_wires = (
            jnp.array(bitstrings),
            jnp.array(control_wires),
            jnp.array(target_wires),
            jnp.array(select_wires),
        )

    real_probs = select_only_quantum(
        bitstrings,
        control_wires,
        target_wires,
        select_wires,
        select_value,
        address,
    )
    assert np.allclose(probabilities, real_probs)
    tape = workflow.construct_tape(select_only_quantum, level="device")(
        bitstrings,
        control_wires,
        target_wires,
        select_wires,
        select_value,
        address,
    )
    assert tape.operations == expected_circuit


@pytest.mark.parametrize(
    ("params", "error", "match"),
    [
        (
            (
                [[0, 0, 0], [1, 1, 1]],
                [0, 1],
                [2, 3, 4],
                [5, 6],
                2,
            ),
            ValueError,
            "bitstrings.shape[0] must be 2^(len(select_wires)+len(control_wires)).",
        ),
        (
            (
                [
                    [0, 0, 0],
                    [1, 1, 1],
                    [0, 1, 0],
                    [1, 0, 1],
                ],
                [0, 1],
                [2, 3, 4],
                [],
                1,
            ),
            ValueError,
            "select_value cannot be used when len(select_wires) == 0.",
        ),
        (
            (
                [
                    [0, 0, 0],
                    [1, 1, 1],
                    [0, 1, 0],
                    [1, 0, 1],
                    [0, 0, 0],
                    [1, 1, 1],
                    [0, 1, 0],
                    [1, 0, 1],
                ],
                [0, 1],
                [2, 3, 4],
                [15],
                4,
            ),
            ValueError,
            "select_value must be an integer in [0, 1].",
        ),
        (
            (
                [],
                [0, 1],
                [2, 3, 4],
                [5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
            ),
            ValueError,
            "bitstrings' cannot be empty.",
        ),
        (
            (
                [
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 1, 0],
                    [0, 0, 0],
                ],
                [0, 1],
                [2, 3],
                [4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
            ),
            ValueError,
            "len(target_wires) must equal bitstring length.",
        ),
    ],
)
def test_select_only_raises(params, error, match):
    with pytest.raises(error, match=re.escape(match)):
        SelectOnlyQRAM(*params)


@pytest.mark.parametrize(
    (
        "bitstrings",
        "control_wires",
        "target_wires",
        "select_wires",
        "select_value",
    ),
    [
        (
            [
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
            ],
            [0, 1],
            [2, 3, 4],
            [5, 6],
            0,
        ),
        (
            [
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
            ],
            [0, 1],
            [2, 3, 4],
            [5, 6],
            1,
        ),
        (
            [
                [0, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 0],
            ],
            [0, 1],
            [2, 3, 4],
            [],
            None,
        ),
    ],
)
@pytest.mark.usefixtures("enable_and_disable_capture")
def test_select_decomposition_new(
    bitstrings, control_wires, target_wires, select_wires, select_value
):
    op = SelectOnlyQRAM(
        bitstrings,
        control_wires,
        target_wires,
        select_wires,
        select_value,
    )

    assert_decomposable(op)


@pytest.mark.usefixtures("enable_and_disable_capture")
@pytest.mark.parametrize(
    ("amplitudes", "wires", "address"),
    [
        ([np.sqrt(0.3), np.sqrt(0.7)], [0, 1, 2, 3], ["000", "001"]),
        (np.array([-0.5, 0.5, 0.1]), [5, 4, 2], np.array([[1, 0], [0, 1], [1, 1]])),
    ],
)
def test_ffqram_standard_validity(amplitudes, wires, address):
    """Check the operation using the assert_valid function."""
    op = FFQRAM(amplitudes, wires=wires, address=address)
    assert_valid(op)


@pytest.mark.parametrize(
    "address", [["10", "01"], [[1, 0], [0, 1]], np.array([[1, 0], [0, 1]]), ((1, 0), (0, 1))]
)
def test_ffqram_address_is_canonicalized(address):
    """Check that all supported address formats are stored as a hashable tuple of tuples."""
    op = FFQRAM([0.6, 0.8], wires=[0, 1, 2], address=address)
    assert op.address == ((1, 0), (0, 1))
    assert all(isinstance(bit, int) for addr_bits in op.address for bit in addr_bits)
    assert op.compilable_args == {"address": ((1, 0), (0, 1))}


@pytest.mark.parametrize("amplitudes", [Float[3], np.array([0.1, 0.2, 0.3])])
@pytest.mark.parametrize("wires", [Wire[4], [0, 1, 2, 3]])
def test_ffqram_abstract_init(amplitudes, wires):
    """Check that FFQRAM can be initialized with abstract amplitudes and wires."""
    address = ((0, 0, 0), (0, 1, 0), (1, 1, 1))
    op = FFQRAM(amplitudes, wires, address)
    assert len(op.wires) == 4
    assert op.address == address
    assert op.is_fully_abstract == (
        isinstance(amplitudes, AbstractArray) and isinstance(wires, AbstractWires)
    )


@pytest.mark.parametrize(
    ("address", "num_zero_bits"),
    [(((0, 0, 0), (0, 0, 1)), 5), (((1, 1, 1),), 0), (((0, 1, 0), (1, 0, 1), (0, 0, 0)), 6)],
)
def test_ffqram_resources(address, num_zero_bits):
    """Check the resources of the decomposition rule for an abstract FFQRAM."""
    op = FFQRAM(Float[len(address)], Wire[4], address)
    [rule] = qp.list_decomps(FFQRAM)
    expected = {
        qp.ops.Hadamard(Wire[1]): 3,
        abstractify(qp.ops.ctrl(qp.ops.RY(Float, Wire[1]), Wire[3])): len(address),
    }
    if num_zero_bits:
        expected[X(Wire[1])] = 2 * num_zero_bits
    assert rule.compute_resources(**op.arguments).gate_counts == expected


@pytest.mark.parametrize(
    ("amplitudes", "address", "wires"),
    [
        (
            [np.sqrt(0.3), np.sqrt(0.7)],
            ["1", "0"],  # single address wire
            registers({"address": 1, "register": 1}),
        ),
        (
            [np.sqrt(0.6), np.sqrt(1.4)],  # un-normalized amplitudes
            np.array([[0, 0, 0], [0, 0, 1]]),  # tensor-like address
            registers({"address": 3, "register": 1}),
        ),
        (
            [-np.sqrt(0.3), -np.sqrt(0.2), np.sqrt(0.5)],  # negative amplitudes
            ["1110", "0101", "0010"],
            registers({"address": 4, "register": 1}),
        ),
    ],
)
def test_ffqram_postselected_probabilities(amplitudes, address, wires):
    """Post-selected (conditional) distribution matches the encoded amplitudes."""

    @qnode(dev)
    def circuit():
        FFQRAM(
            amplitudes=amplitudes,
            wires=wires["address"] + wires["register"],
            address=address,
        )
        # Post-select the register qubit in |1>
        measure(wires["register"], postselect=1)
        return probs(wires=wires["address"])

    expected = np.zeros(2 ** len(wires["address"]))
    probabilities = np.abs(np.asarray(amplitudes)) ** 2
    probabilities = probabilities / np.sum(probabilities)

    for address_, probability in zip(address, probabilities, strict=True):
        address_string = address_ if isinstance(address_, str) else "".join(map(str, address_))
        expected[int(address_string, 2)] = probability

    assert np.allclose(circuit(), expected)


@pytest.mark.parametrize(
    ("amplitudes", "address", "wires"),
    [
        (
            [np.sqrt(0.3), np.sqrt(0.7)],
            ["1", "0"],
            registers({"address": 1, "register": 1}),
        ),
        (
            [np.sqrt(0.6), np.sqrt(1.4)],
            np.array([[0, 0, 0], [0, 0, 1]]),
            registers({"address": 3, "register": 1}),
        ),
        (
            [-np.sqrt(0.3), -np.sqrt(0.2), np.sqrt(0.5)],
            ["1110", "0101", "0010"],
            registers({"address": 4, "register": 1}),
        ),
    ],
)
def test_ffqram_success_probability(amplitudes, address, wires):
    """The post-selection succeeds with probability 1 / 2^m."""

    @qnode(dev)
    def circuit():
        FFQRAM(
            amplitudes=amplitudes,
            wires=wires["address"] + wires["register"],
            address=address,
        )
        # No post-selection here: read P(register = 0/1) directly.
        return probs(wires=wires["register"])

    success_prob = circuit()[1]  # P(register = 1)
    m = len(wires["address"])
    assert np.allclose(success_prob, 1 / 2**m)  # 1 / 2**m for m address wires


@pytest.mark.parametrize(
    ("amplitudes", "address", "error_msg"),
    [
        (
            [np.sqrt(0.3), np.sqrt(0.7)],
            ["000"],
            "The number of amplitudes must equal the number of addresses.",
        ),
        (
            [np.sqrt(0.3)] * 9,
            ["000"] * 9,
            "The number of entries cannot exceed 2 ** num_address_wires.",
        ),
        (
            [np.sqrt(0.3), np.sqrt(0.7)],
            ["00", "01"],
            "Address bitstring length must equal the number of address wires.",
        ),
        (
            [np.sqrt(0.3), np.sqrt(0.7)],
            ["000", "000"],
            "Addresses must be unique.",
        ),
    ],
)
def test_ffqram_init_validation_errors(amplitudes, address, error_msg):
    """Check that FFQRAM validates the amplitude and address inputs."""
    with pytest.raises(ValueError, match=re.escape(error_msg)):
        FFQRAM(amplitudes, wires=[0, 1, 2, 3], address=address)


@pytest.mark.parametrize(
    "amplitudes",
    [
        [0.0, 0.0],
        [[0.0, 0.0], [np.sqrt(0.3), np.sqrt(0.7)]],
    ],
)
def test_ffqram_decomposition_zero_norm_error(amplitudes):
    """Check that FFQRAM cannot normalize zero-norm amplitudes."""
    op = FFQRAM(amplitudes, wires=[0, 1, 2, 3], address=["000", "001"])

    with pytest.raises(ValueError, match="The amplitudes must have a non-zero norm."):
        op.decomposition()


def _ffqram_expected_state(amplitudes, address):
    """Expected state of the address and register wires after applying FFQRAM."""
    num_address_wires = len(address[0])
    amplitudes = np.asarray(amplitudes) / np.linalg.norm(amplitudes)
    expected_state = np.zeros((2**num_address_wires, 2))
    expected_state[:, 0] = 1
    for addr_bits, amplitude in zip(address, amplitudes, strict=True):
        address_int = int("".join(map(str, addr_bits)), 2)
        expected_state[address_int] = [np.sqrt(1 - amplitude**2), amplitude]
    return expected_state.flatten() / np.sqrt(2**num_address_wires)


class TestFFQRAMDecomposition:
    """Tests that FFQRAM defines the correct decomposition."""

    AMPLITUDES_AND_ADDRESSES = [
        ([-np.sqrt(0.3), np.sqrt(0.7)], ((0, 0, 0), (0, 0, 1))),
        ([0.5, -1.0, 2.0], ((1, 1, 0), (0, 1, 0), (0, 0, 1))),
        ([1.0], ((1, 0, 1),)),
    ]

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize(("amplitudes", "address"), AMPLITUDES_AND_ADDRESSES)
    def test_decomposition_rule(self, amplitudes, address):
        """Test all registered decomposition rules for their resources."""
        op = FFQRAM(amplitudes, wires=[0, 1, 2, 3], address=address)
        for rule in qp.list_decomps(FFQRAM):
            assert_valid_decomp_rule(op, rule)

    @pytest.mark.parametrize(("amplitudes", "address"), AMPLITUDES_AND_ADDRESSES)
    def test_decomposition_prepares_state(self, amplitudes, address):
        """Test that the decomposition rule prepares the expected (signed) state."""
        op = FFQRAM(amplitudes, wires=[0, 1, 2, 3], address=address)
        [rule] = qp.list_decomps(FFQRAM)
        tape = decomp_rule_to_tape(op, rule)

        @qnode(dev)
        def circuit():
            for gate in tape.operations:
                apply(gate)
            return state()

        assert np.allclose(circuit(), _ffqram_expected_state(amplitudes, address))

    @pytest.mark.catalyst
    @pytest.mark.parametrize(("amplitudes", "address"), AMPLITUDES_AND_ADDRESSES)
    def test_qjit(self, amplitudes, address):
        """Test that FFQRAM can be compiled with qjit, with the amplitudes as a dynamic input."""

        @qp.qjit
        @qnode(qp.device("lightning.qubit", wires=4))
        def circuit(amplitudes):
            FFQRAM(amplitudes, wires=range(4), address=address)
            return state()

        res = circuit(np.array(amplitudes))
        assert np.allclose(res, _ffqram_expected_state(amplitudes, address))

    @pytest.mark.pl2do(reason="we will come back to broadcasting later")
    def test_decomposition_broadcasted(self):
        """Checks the decomposition for broadcasted amplitudes."""
        amplitudes = np.array(
            [
                [np.sqrt(0.3), np.sqrt(0.7)],
                [np.sqrt(0.2), np.sqrt(0.8)],
            ]
        )

        op = FFQRAM(amplitudes, wires=[0, 1, 2, 3], address=["000", "001"])
        assert op.batch_size == 2

        operations = op.decomposition()
        gate_names = [gate.name for gate in operations]
        assert {name: gate_names.count(name) for name in set(gate_names)} == {
            "Hadamard": 3,
            "PauliX": 10,
            "C(RY)": 2,
        }

        cry_gates = [gate for gate in operations if gate.name == "C(RY)"]
        assert all(gate.batch_size == 2 for gate in cry_gates)

        expected_angles = 2 * np.arcsin(amplitudes)
        cry_angles = np.array([gate.parameters[0] for gate in cry_gates])
        sorted_cry_angles = cry_angles[np.argsort(cry_angles[:, 0])]
        sorted_expected_angles = expected_angles.T[np.argsort(expected_angles.T[:, 0])]

        assert np.allclose(sorted_cry_angles, sorted_expected_angles)
