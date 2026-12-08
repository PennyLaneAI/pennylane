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
"""Contains the LeftQuantumComparator template for performing inequality test of two quantum registers."""

from pennylane2.core.operator import Operator2
from pennylane2.typing import AbstractWires, Wire
from pennylane2.wires import Wires, WiresLike


class LeftQuantumComparator(Operator2):
    r"""Perform an inequality test :math:`\lvert x\rangle\lvert y\rangle\lvert 0\rangle \mapsto \lvert x\rangle \lvert y\rangle\lvert c(x, y)\rangle` between two quantum registers.

    This operator performs an inequality test between two quantum registers :math:`x` and
    :math:`y`, storing the result of the predicate :math:`c(x, y)` in a zeroed target qubit. The
    ``comparator`` argument can be one of four possible string values ``"<", "<=", ">", ">="`` to determine the type of inequality test. For example, choosing ``comparator="<"`` we have the following operation:

    .. math::

        \text{LeftQuantumComparator}_{<} \lvert x\rangle \lvert y\rangle \lvert 0\rangle = \lvert x\rangle \lvert y\rangle \lvert x < y\rangle

    The decomposition is defined as the left block in Figure 6 in Appendix E
    of `Su et al. (2021) <https://arxiv.org/abs/2105.12767>`_. The decomposition may leave auxiliary wires
    in a nonzero state. To clean them, apply the adjoint of this operator via ``Adjoint(LeftQuantumComparator)``
    after using the target qubit, as shown in the example below.

    Args:
        x_wires (WiresLike): The nonempty register that stores the integer :math:`x`,
            ordered from most-significant to least-significant bit.
        y_wires (WiresLike): The nonempty register that stores the integer :math:`y`,
            ordered from most-significant to least-significant bit. It must have the same
            number of wires as ``x_wires``.
        target_wire (WiresLike): The zeroed target wire that outputs the value of the inequality test.
        work_wires (WiresLike): The auxiliary wires to use for the comparison.
            At least ``len(y_wires) - 1`` zeroed work wires should be provided.
            They may be left in a nonzero state.
        comparator (str): The operator used in the inequality. The value could be '<', '<=', '>=' and '>'.

    **Example**

    In this example, we will use the ``LeftQuantumComparator``, generating the output on wire :math:`11`. After this,
    we will copy the result to wire :math:`12` using a ``CNOT`` gate, and then apply the ``adjoint(LeftQuantumComparator)``
    to clean up the auxiliary qubits used.

    .. code-block:: python

        import pennylane2 as qp

        @qp.qnode(qp.device("default.qubit"))
        def circuit():
            x_wires = [0, 3, 6, 9]
            y_wires = [1, 4, 7, 10]
            work_wires = [2, 5, 8]
            qp.BasisState(qp.math.int_to_binary(5, 4), wires=x_wires)
            qp.BasisState(qp.math.int_to_binary(2, 4), wires=y_wires)
            qp.LeftQuantumComparator(x_wires, y_wires, 11, work_wires, ">=")
            # Copy the comparator output onto wire 12.
            qp.CNOT(wires=[11, 12])
            # Uncompute the comparator so the work wires return to |0>.
            qp.adjoint(qp.LeftQuantumComparator(x_wires, y_wires, 11, work_wires, ">="))
            return qp.probs(wires=[12])

    >>> print(circuit())
    [0. 1.]

    .. details::
        :title: Available decompositions

        .. decomposition-table:: qp.LeftQuantumComparator
            :stacked:
            :symbols: :math:`n` ``x_wires``, :math:`n` ``y_wires`` and ``comparator`` :math:`c`
            :example: :math:`n=2`, :math:`c={\leq}`

            .. decomposition-rule:: elbow_ladder
                :image: /_static/decomposition_thumbnails/left_quantum_comparator_elbow_ladder.svg
                :where: :math:`[\cdot]` equal to 1 if the condition holds and 0 otherwise

                :class:`~.TemporaryAND` | :math:`n` | 2
                :class:`~.CNOT` | :math:`5n - 3` | 7
                :class:`~.X` | :math:`[c \in \{\leq, \geq\}]` | 1
    """

    wire_argnames = ("x_wires", "y_wires", "target_wire", "work_wires")
    compilable_argnames = ("comparator",)
    arg_specs = {
        "x_wires": Wire[-1],
        "y_wires": Wire[-1],
        "target_wire": Wire[1],
        "work_wires": Wire[-1],
    }

    def __init__(
        self,
        x_wires: WiresLike,
        y_wires: WiresLike,
        target_wire: WiresLike,
        work_wires: WiresLike,
        comparator: str,
    ):

        if comparator not in ["<", "<=", ">=", ">"]:
            raise ValueError("Allowed values for 'comparator' are: '<', '<=', '>=' and '>'.")

        x_wires = Wires(x_wires)
        y_wires = Wires(y_wires)
        target_wire = Wires(target_wire)
        work_wires = Wires(work_wires)

        num_x, num_y, num_work = (
            wires.shape[0] if isinstance(wires, AbstractWires) else len(wires)
            for wires in (x_wires, y_wires, work_wires)
        )
        if num_x == 0 or num_y == 0:
            raise ValueError("x_wires and y_wires must be non-empty.")
        if -1 not in (num_x, num_y) and num_x != num_y:
            raise ValueError("The number of y_wires should be equal to the number of x_wires")
        if -1 not in (num_y, num_work) and num_work < num_y - 1:
            raise ValueError(f"At least {num_y - 1} work_wires should be provided.")
        for first, second, message in (
            (
                work_wires,
                target_wire,
                "None of the wires in work_wires should be the target wire.",
            ),
            (
                work_wires,
                x_wires,
                "None of the wires in work_wires should be included in x_wires.",
            ),
            (
                work_wires,
                y_wires,
                "None of the wires in work_wires should be included in y_wires.",
            ),
            (x_wires, target_wire, "None of the wires in x_wires should be the target wire."),
            (x_wires, y_wires, "None of the wires in y_wires should be included in x_wires."),
            (y_wires, target_wire, "None of the wires in y_wires should be the target wire."),
        ):
            if (
                not isinstance(first, AbstractWires)
                and not isinstance(second, AbstractWires)
                and first.intersection(second)
            ):
                raise ValueError(message)

        super().__init__(x_wires, y_wires, target_wire, work_wires, comparator)
