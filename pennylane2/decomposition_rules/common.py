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


"""Decomposition rules and helpers shared by multiple operator families."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from pennylane2 import capture, compiler, control_flow, math, ops
from pennylane2.decomposition.decomposition_rule import register_resources
from pennylane2.ops import X


@contextmanager
def _normalize_control_values(control_wires, control_values, *, branch_prob: float = 0.5):
    """Flip zero-valued controls for the duration of the block and restore them on exit.

    ``branch_prob`` estimates the probability that a control value is zero.
    """
    if capture.enabled() or compiler.active():
        control_wires = math.asarray(control_wires, like="jax")
        control_values = math.asarray(control_values, like="jax")

    flip_x = capture.hint(X, {"branch-prob": branch_prob})

    def flip(i):
        ops.cond(math.logical_not(control_values[i]), flip_x)(control_wires[i])

    flip_controls = control_flow.for_loop(len(control_values))(flip)
    flip_controls()
    try:
        yield
    finally:
        flip_controls()


def is_integer(x):
    """Checks if x is an integer."""
    return isinstance(x, int) or np.issubdtype(getattr(x, "dtype", None), np.integer)


@register_resources({}, name="null_decomp")
def null_decomp(*_, **__):
    """A decomposition rule that can be assigned to an operator so that the operator decomposes to nothing.

    **Example**

    .. code-block:: python

        import pennylane2 as qp
        from pennylane2.decomposition_rules import null_decomp

        @qp.transforms._tape_decompose(
            gate_set={qp.RZ},
            fixed_decomps={qp.GlobalPhase: null_decomp}
        )
        @qp.qnode(qp.device("default.qubit"))
        def circuit():
            qp.Z(0)

    >>> print(qp.draw(circuit)())
    0: ──RZ(3.14)─┤

    """
    return
