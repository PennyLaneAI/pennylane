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
This module contains the qp.is_unitary function.
"""

import pennylane2 as qp
from pennylane2.core.operator import LegacyOperator


def is_unitary(op: LegacyOperator):
    r"""Check if the operation is unitary.

    A matrix is unitary if its adjoint is also its inverse, that is, if

    .. math:: O^\dagger O = OO^\dagger = I

    Args:
        op (~.operation.LegacyOperator): the operator to check against

    Returns:
        bool: True if the operation is unitary, False otherwise

    .. note::
        This check might be expensive for large operators.

    **Example**

    >>> op = qp.RX(0.54, wires=0)
    >>> qp.is_unitary(op)
    True
    >>> op2 = op + op
    >>> qp.is_unitary(op2)
    False
    """
    identity_mat = qp.math.eye(2 ** len(op.wires))
    adj_op = qp.adjoint(op)
    op_prod_adjoint_matrix = qp.matrix(qp.prod(op, adj_op))
    return qp.math.allclose(op_prod_adjoint_matrix, identity_mat)
