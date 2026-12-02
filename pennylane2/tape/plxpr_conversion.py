# Copyright 2024 Xanadu Quantum Technologies Inc.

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
Defines an interpreter that collects the operations and measurements in a plxpr.
"""

from copy import copy

import jax
import jax.extend.core
import numpy as np

from pennylane2 import math, ops
from pennylane2.allocation import Allocate, Deallocate, allocate_prim, deallocate_prim
from pennylane2.capture import pause
from pennylane2.capture.base_interpreter import FlattenedInterpreter
from pennylane2.capture.primitives import (
    adjoint_transform_prim,
    cond_prim,
    ctrl_transform_prim,
    jacobian_prim,
    jvp_prim,
    measure_prim,
    pauli_measure_prim,
    qnode_prim,
    quantum_subroutine_prim,
    value_and_grad_prim,
    vjp_prim,
)
from pennylane2.core import queuing
from pennylane2.core.operator import LegacyOperator
from pennylane2.ops.mid_measure import (
    MeasurementValue,
    get_mcm_predicates,
    measure,
    pauli_measure,
)
from pennylane2.templates.core import CollectedSubroutine
from pennylane2.wires import DynamicWire


class CollectOpsandMeas(FlattenedInterpreter):
    """Collect the dropped operations and measurements in a plxpr.

    .. code-block:: python

        @qp.for_loop(3)
        def loop(i):
            qp.X(i)

        def f(x):
            loop()
            qp.adjoint(qp.S)(0)
            m0 = qp.measure(0)
            qp.RX(2*x, 0)
            return qp.probs(wires=0), qp.expval(qp.Z(1))

    >>> from pennylane2.tape.plxpr_conversion import CollectOpsandMeas
    >>> from jax import make_jaxpr
    >>> qp.capture.enable()
    >>> plxpr = make_jaxpr(f)(0.5)
    >>> collector = CollectOpsandMeas()
    >>> collector.eval(plxpr.jaxpr, plxpr.consts, 1.2)
    [probs(wires=[0]), expval(Z(1))]
    >>> collector.state
    {'ops': [X(0), X(1), X(2), Adjoint(S(0)), MidMeasure(wires=[0], postselect=None, reset=False), RX(2.4, wires=[0])], 'measurements': [probs(wires=[0]), expval(Z(1))], 'dynamic_wire_map': {}}

    After execution, the collected operations and measurements are available in the ``state``
    property.

    Note that if the same instance is used again, the new operations will be appended to the
    same state.

    >>> collector = CollectOpsandMeas()
    >>> collector(qp.T)(0)
    T(0)
    >>> collector.state['ops']
    [T(0)]
    >>> collector(qp.S)(0)
    S(0)
    >>> collector.state['ops']
    [T(0), S(0)]

    """

    def __init__(self, state=None):
        self.state = state
        super().__init__()

    def setup(self):
        if self.state is None:
            self.state = {"ops": [], "measurements": [], "dynamic_wire_map": {}}

    def interpret_operation(self, op: LegacyOperator):
        self.state["ops"].append(op)

    def interpret_measurement(self, measurement):
        self.state["measurements"].append(measurement)
        return measurement


@CollectOpsandMeas.register_primitive(adjoint_transform_prim)
def _adjoint_transform_prim(self, *invals, jaxpr, n_consts):
    """Handle an adjoint transform primitive by collecting the operations in the jaxpr, and
    then applying their adjoint in reverse order."""
    consts = invals[:n_consts]
    args = invals[n_consts:]
    child = CollectOpsandMeas()
    child.eval(jaxpr, consts, *args)
    assert child.state

    for op in reversed(child.state["ops"]):
        self.state["ops"].append(ops.adjoint(op))

    return []


@CollectOpsandMeas.register_primitive(ctrl_transform_prim)
def _ctrl_transform_prim(self, *invals, n_control, jaxpr, n_consts, n_work_wires, **params):
    """Handle a control transform primitive by collecting the operations in the jaxpr,
    and then applying their controlled versions.
    """
    work_start = len(invals) - n_work_wires
    values_start = work_start - n_control
    controls_start = values_start - n_control
    consts = invals[:n_consts]
    args = invals[n_consts:controls_start]
    control = math.array(invals[controls_start:values_start])
    control_values = invals[values_start:work_start]
    work_wires = math.array(invals[work_start:])

    child = CollectOpsandMeas()
    child.eval(jaxpr, consts, *args)
    assert child.state

    for op in child.state["ops"]:
        with pause():
            self.state["ops"].append(
                ops.ctrl(
                    op,
                    control=control,
                    control_values=control_values,
                    work_wires=work_wires,
                    **params,
                )
            )

    return []


@CollectOpsandMeas.register_primitive(cond_prim)
def _cond_primitive(  # pylint: disable=unused-argument
    self,
    *all_args,
    jaxpr_branches,
    consts_slices,
    args_slice,
    estimated_probabilities,
):
    n_branches = len(jaxpr_branches)
    conditions = all_args[: n_branches - 1]
    args = all_args[slice(*args_slice)]

    # Find predicates that use mid-circuit measurements
    mcm_conditions = tuple(pred for pred in conditions if isinstance(pred, MeasurementValue))
    if mcm_conditions:
        if len(mcm_conditions) != len(conditions):
            raise ValueError(
                "Cannot use qp.cond with a combination of mid-circuit measurements "
                "and other classical conditions as predicates."
            )
        conditions = get_mcm_predicates(mcm_conditions)
    else:
        conditions = (*conditions, True)

    for pred, jaxpr, const_slice in zip(conditions, jaxpr_branches, consts_slices, strict=True):
        consts = all_args[slice(*const_slice)]
        if isinstance(pred, MeasurementValue):
            if jaxpr.outvars:
                outvals = [v.aval for v in jaxpr.outvars]
                raise ValueError(
                    "Conditional branches of mid circuit measurements are not allowed to"
                    f" return anything with plxpr_to_tape and CollectOpsandMeas. Branch returns {outvals}"
                )
            child = CollectOpsandMeas()
            child.eval(jaxpr, consts, *args)
            assert child.state
            self.state["ops"].extend(ops.Conditional(pred, op) for op in child.state["ops"])
        elif pred:
            return copy(self).eval(jaxpr, consts, *args)
    return ()


@CollectOpsandMeas.register_primitive(measure_prim)
def _measure_primitive(self, wires, reset, postselect):
    m0 = measure(wires, reset=reset, postselect=postselect)
    self.state["ops"].extend(m0.measurements)
    return m0


@CollectOpsandMeas.register_primitive(pauli_measure_prim)
def _(self, *wires, pauli_word="", postselect=None):
    m0 = pauli_measure(pauli_word, wires, postselect)
    self.state["ops"].extend(m0.measurements)
    return m0


@CollectOpsandMeas.register_primitive(jacobian_prim)
def _jacobian_primitive(self, *invals, jaxpr, **params):
    raise NotImplementedError("CollectOpsandMeas cannot handle the jacobian primitive")


@CollectOpsandMeas.register_primitive(value_and_grad_prim)
def _value_and_grad_primitive(self, *invals, jaxpr, **params):
    raise NotImplementedError("CollectOpsandMeas cannot handle the value_and_grad primitive")


@CollectOpsandMeas.register_primitive(vjp_prim)
def _vjp_primitive(self, *invals, jaxpr, **params):
    raise NotImplementedError("CollectOpsandMeas cannot handle the vjp primitive")


@CollectOpsandMeas.register_primitive(jvp_prim)
def _jvp_primitive(self, *invals, jaxpr, **params):
    raise NotImplementedError("CollectOpsandMeas cannot handle the jvp primitive")


@CollectOpsandMeas.register_primitive(qnode_prim)
def _qnode_primitive(  # pylint: disable=too-many-arguments,unused-argument
    self,
    *invals,
    shots_len,
    qnode,
    device,
    execution_config,
    qfunc_jaxpr,
    n_consts,
):
    consts = invals[shots_len : shots_len + n_consts]
    args = invals[shots_len + n_consts :]

    child = CollectOpsandMeas()
    out = child.eval(qfunc_jaxpr, consts, *args)
    assert child.state
    self.state["ops"].extend(child.state["ops"])
    self.state["measurements"].extend(child.state["measurements"])
    return out


@CollectOpsandMeas.register_primitive(allocate_prim)
def _allocate_primitive(self, *, num_wires, state, restored):
    wires = [DynamicWire() for _ in range(num_wires)]
    num_dynamic_wires = len(self.state["dynamic_wire_map"])
    int_wires = [np.iinfo(np.int32).max - i - num_dynamic_wires for i in range(num_wires)]
    self.state["dynamic_wire_map"].update(dict(zip(int_wires, wires, strict=True)))
    self.state["ops"].append(Allocate(int_wires, state=state, restored=restored))
    return int_wires


@CollectOpsandMeas.register_primitive(deallocate_prim)
def _deallocate_primitive(self, *wires):
    self.state["ops"].append(Deallocate(wires))
    return []


@CollectOpsandMeas.register_primitive(quantum_subroutine_prim)
def _quantum_subroutine(self, *args, jaxpr, name, **kwargs):  # pylint: disable=unused-argument
    child = CollectOpsandMeas()
    with queuing.QueuingManager.stop_recording():
        out = child.eval(jaxpr.jaxpr, jaxpr.consts, *args)
    name = name.split("_")[0]
    with pause():
        self.state["ops"].append(CollectedSubroutine(name, child.state["ops"]))
    return out


@CollectOpsandMeas.register_primitive(jax.lax.convert_element_type_p)
def _convert_element_type(self, operand, **kwargs):  # pylint: disable=unused-argument
    if isinstance(operand, MeasurementValue):
        return operand
    return jax.lax.convert_element_type_p.bind(operand, **kwargs)


@CollectOpsandMeas.register_primitive(jax.lax.eq_p)
def _equal(self, lhs, rhs):  # pylint: disable=unused-argument
    if isinstance(lhs, MeasurementValue) or isinstance(rhs, MeasurementValue):
        return lhs == rhs
    return jax.lax.eq_p.bind(lhs, rhs)


@CollectOpsandMeas.register_primitive(jax.lax.ne_p)
def _not_equal(self, lhs, rhs):  # pylint: disable=unused-argument
    if isinstance(lhs, MeasurementValue) or isinstance(rhs, MeasurementValue):
        return lhs != rhs
    return jax.lax.ne_p.bind(lhs, rhs)


@CollectOpsandMeas.register_primitive(jax.lax.and_p)
def _and(self, lhs, rhs):  # pylint: disable=unused-argument
    if isinstance(lhs, MeasurementValue) or isinstance(rhs, MeasurementValue):
        return lhs & rhs
    return jax.lax.and_p.bind(lhs, rhs)
