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
Quantum gradient transforms are strategies for computing the gradient of a quantum
circuit that work by **transforming** the quantum circuit into one or more gradient circuits.
These gradient circuits, once executed and post-processed, return the gradient
of the original circuit.

Examples of quantum gradient transforms include finite-differences and parameter-shift
rules.

This module provides a selection of device-independent, differentiable quantum
gradient transforms. As such, these quantum gradient transforms can be used to
compute the gradients of quantum circuits on both simulators and hardware.

In addition, it also includes an API for writing your own quantum gradient
transforms.

These quantum gradient transforms can be used in two ways:

- Transforming quantum tapes directly
- Registering a quantum gradient strategy for use when performing autodifferentiation
  with a :class:`QNode <pennylane2.QNode>`.

Overview
--------

Gradient transforms
^^^^^^^^^^^^^^^^^^^

.. autosummary::
    :toctree: api

    finite_diff
    param_shift

Utility functions
^^^^^^^^^^^^^^^^^

.. autosummary::
    :toctree: api

    finite_diff_coeffs
    finite_diff_jvp
    generate_shifted_tapes
    generate_multishifted_tapes
    generate_shift_rule
    generate_multi_shift_rule
    parameter_frequencies
    eigvals_to_frequencies
    compute_vjp_single
    compute_vjp_multi
    batch_vjp
    vjp
    compute_jvp_single
    compute_jvp_multi
    batch_jvp
    jvp
    classical_jacobian


Registering autodifferentiation gradients
-----------------------------------------

All PennyLane QNodes are automatically differentiable, and can be included
seamlessly within an autodiff pipeline. When creating a :class:`QNode <pennylane2.QNode>`, the
strategy for determining the optimal differentiation strategy is *automated*,
and takes into account the circuit, device, autodiff framework, and metadata
(such as whether a finite number of shots are used).

.. code-block:: python

    dev = qp.device("default.qubit")

    @qp.set_shots(shots=1000)
    @qp.qnode(dev, interface="torch")
    def circuit(weights):
        ...

In particular:

- When using a simulator device with exact measurement statistics, backpropagation
  is preferred due to performance and memory improvements.

- When using a hardware device, or a simulator with a finite number of shots,
  a quantum gradient transform---such as the parameter-shift rule---is preferred.

To select a gradient transform, set ``diff_method`` on the QNode. Applying
:func:`~.gradients.param_shift` or :func:`~.gradients.finite_diff` directly to a QNode
raises a :class:`~.exceptions.TransformError`.

.. code-block:: python

    import jax

    @qp.qnode(dev, interface="jax", diff_method="parameter-shift")
    def circuit(x):
        qp.RX(2 * x, wires=0)
        return qp.expval(qp.Z(0))

>>> float(jax.grad(circuit)(jax.numpy.array(0.3)))
-1.12928...

JAX differentiates the classical preprocessing ``2 * x`` as well as the quantum
computation. Use ``diff_method="finite-diff"`` to select finite differences instead.

Transforming tapes
------------------

Gradient transforms can be applied to low-level :class:`~.core.QuantumScript` objects,
which represent quantum circuits:

.. code-block:: python

    import pennylane2.numpy as np

    weights = np.array([0.1, 0.2, 0.3], requires_grad=True)

    ops = [
        qp.RX(weights[0], wires=0),
        qp.RY(weights[1], wires=1),
        qp.CNOT(wires=[0, 1]),
        qp.RX(weights[2], wires=1)]
    measurements = [qp.expval(qp.Z(1))]
    tape = qp.core.QuantumScript(ops, measurements)

The transform returns the gradient tapes and a postprocessing function. It does
not execute the tapes.

>>> gradient_tapes, fn = qp.gradients.param_shift(tape)
>>> gradient_tapes
[<QuantumScript: wires=[0, 1], params=3>,
 <QuantumScript: wires=[0, 1], params=3>,
 <QuantumScript: wires=[0, 1], params=3>,
 <QuantumScript: wires=[0, 1], params=3>,
 <QuantumScript: wires=[0, 1], params=3>,
 <QuantumScript: wires=[0, 1], params=3>]

This can be useful if the underlying circuits representing the gradient
computation need to be analyzed.

The output tapes can then be evaluated and post-processed to retrieve
the gradient:

>>> dev = qp.device("default.qubit")
>>> fn(qp.execute(gradient_tapes, dev, None))
(array(-0.09347337), array(-0.18884787), array(-0.28818254))

Note that the post-processing function ``fn`` returned by the
gradient transform is applied to the flat list of results returned
from executing the gradient tapes.


Custom gradient transforms
--------------------------

Using the :func:`qp.transform <pennylane2.transform>` decorator, custom gradient transforms
can be created:

.. code-block:: python

    from pennylane2.core.qscript import QuantumScriptBatch
    from pennylane2.typing import PostprocessingFn

    @qp.transform
    def my_custom_gradient(tape: qp.tape.QuantumScript, **kwargs) -> tuple[QuantumScriptBatch, PostprocessingFn]:
        ...
        return gradient_tapes, processing_fn

Pass the custom gradient transform as ``diff_method=my_custom_gradient`` when creating
the QNode.

For more details, please see the :func:`qp.transform <pennylane2.transform>`
documentation.
"""

from . import finite_difference, parameter_shift
from .classical_jacobian import classical_jacobian
from .finite_difference import finite_diff, finite_diff_coeffs, finite_diff_jvp
from .general_shift_rules import (
    eigvals_to_frequencies,
    generate_multi_shift_rule,
    generate_multishifted_tapes,
    generate_shift_rule,
    generate_shifted_tapes,
)
from .gradient_transform import SUPPORTED_GRADIENT_KWARGS
from .jvp import batch_jvp, compute_jvp_multi, compute_jvp_single, jvp
from .parameter_shift import param_shift, parameter_frequencies
from .vjp import batch_vjp, compute_vjp_multi, compute_vjp_single, vjp
