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

import numpy as np

from pennylane2.decomposition.decomposition_rule import register_resources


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
