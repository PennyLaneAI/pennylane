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
"""Code for tracking the resources of an executed circuit"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

from pennylane2.workflow._levels import (
    device_level,
    is_single_level,
    level_to_number,
    pipeline_at_slice,
    validate_level,
)
from pennylane2.workflow.get_compile_pipeline import unwrap_qjit_qnode

from ._utils import apply_partial_args, build_circuit_specs, unwrap_partial
from .resource import CircuitSpecs, SpecsResources

# Used for device-level qjit resource tracking
_RESOURCE_TRACKING_PREFIX = "pennylane_track_resources"


@contextmanager
def _temporary_tracking_file() -> Iterator[Path]:
    """Yield a path, in a temporary directory, for Catalyst to write tracked resources to."""
    with tempfile.TemporaryDirectory(
        prefix=f"{_RESOURCE_TRACKING_PREFIX}_{os.getpid()}_"
    ) as tmpdirname:
        yield Path(tmpdirname) / f"{_RESOURCE_TRACKING_PREFIX}_{time.time_ns()}.json"


def _load_tracked_resources(filepath: Path) -> SpecsResources:
    """Load the resources Catalyst wrote to ``filepath``."""
    with filepath.open("r", encoding="utf-8") as f:
        resource_data = json.load(f)

    return SpecsResources(
        counts=resource_data["gate_types"],
        measurement_processes=resource_data["measurements"],
        num_wires=resource_data["num_wires"],
        circuit_depth=resource_data["depth"],
    )


def _run_with_tracking_device(func, original_qnode, *args, **kwargs) -> tuple[Any, SpecsResources]:
    """Execute a qjit'd QNode on its own device with resource tracking enabled.

    Returns the result of the execution along with the resources counted while running it.
    """
    # Import locally to account for Catalyst not being installed
    # pylint: disable=import-outside-toplevel
    from catalyst import QJIT

    with _temporary_tracking_file() as filepath:
        # A shallow copy is enough: qjit executes through the Catalyst runtime, not the Python
        # device, so the copy only needs its own ``tracking_file``
        tracking_dev = copy.copy(original_qnode.device)
        tracking_dev.tracking_file = str(filepath)
        new_qnode = original_qnode.update(device=tracking_dev)
        new_qjit = QJIT(new_qnode, copy.deepcopy(func.compile_options))

        results = new_qjit(*args, **kwargs)

        return results, _load_tracked_resources(filepath)


def _track_qjit(func, level, *args, **kwargs) -> tuple[Any, CircuitSpecs]:
    """Execute a qjit'd QNode and return its result along with its specs."""
    original_qnode = unwrap_qjit_qnode(func, fn_name="qp.track")

    compile_pipeline = original_qnode.compile_pipeline
    validate_level(level, compile_pipeline)
    if isinstance(level, slice):
        # A slice that selects all the transforms, including the device preprocessing
        is_device = pipeline_at_slice(compile_pipeline, level) == pipeline_at_slice(
            compile_pipeline, slice(0, None)
        )
    else:
        is_device = is_single_level(level) and level_to_number(
            level, compile_pipeline
        ) == device_level(compile_pipeline)
    if not is_device:
        raise NotImplementedError(f"qp.track only supports level='device', instead got: {level!r}.")

    results, resources = _run_with_tracking_device(func, original_qnode, *args, **kwargs)

    # TODO: report the actual level once levels other than the device level are supported
    return results, build_circuit_specs(original_qnode, resources, "device")


def track(
    qnode,
    level: str | int | slice = "device",
) -> Callable[..., tuple[Any, CircuitSpecs]]:
    r"""Executes a quantum circuit and tracks the resources it uses.

    This transform converts a QNode into a callable that executes the circuit on the QNode's
    device and returns both the result of that execution and the resource information gathered
    while running it.

    Args:
        qnode (:class:`~catalyst.jit.QJIT`): the (qjit'd) QNode to execute and track.
            ``functools.partial`` wrappers around supported callables are also accepted.

    Keyword Args:
        level (str | int | slice): The portion of the
            :class:`~.CompilePipeline` to apply before executing the circuit and tracking its
            resources. See :func:`~.workflow.get_compile_pipeline` for accepted values.
            Currently, only ``"device"`` is supported. Defaults to ``"device"``.

    Returns:
        A function that has the same argument signature as ``qnode``. This function returns a
        tuple containing the result of executing the circuit and a
        :class:`~.resource.CircuitSpecs` object containing the ``qnode`` specifications,
        including gate and measurement data, total wires, device information, shots, and more.

    .. seealso:: :func:`~pennylane2.estimate`, :func:`~.analyze`

    .. note::

        If the circuit contains a conditional whose branch depends on a mid-circuit measurement
        outcome, the reported circuit depth and any branch-dependent gate counts correspond to the
        branch taken during this execution.

    **Example**

    .. code-block:: python

        n_wires = 2
        dev = qp.device("lightning.qubit", wires=n_wires)

        @qp.qjit
        @qp.qnode(dev)
        def circuit(theta):
            qp.RX(theta, wires=0)
            qp.CNOT(wires=(0,1))
            return qp.probs(wires=(0,1))

    >>> result, circuit_specs = qp.track(circuit)(1.23)
    >>> circuit_specs.resources.quantum_operations
    {'CNOT': 1, 'RX': 1}

    The result is the same as executing the circuit without tracking:

    >>> result
    Array([0.66711886, 0.        , 0.        , 0.33288114], dtype=float64)
    >>> circuit(1.23)
    Array([0.66711886, 0.        , 0.        , 0.33288114], dtype=float64)

    The specifications are the same as the ones returned by :func:`~.specs` at the device level:

    >>> circuit_specs == qp.specs(circuit, level="device")(1.23)
    True

    Because the circuit is executed, control flow is unrolled with the given arguments and
    the resources are concrete numbers:

    .. code-block:: python

        @qp.qjit(autograph=True)
        @qp.qnode(dev)
        def circuit(n):
            for i in range(n):
                qp.Hadamard(wires=i % n_wires)
            qp.CNOT(wires=(0, 1))
            return qp.probs(wires=(0, 1))

    >>> _, circuit_specs = qp.track(circuit)(3)
    >>> circuit_specs.resources.quantum_operations
    {'CNOT': 1, 'Hadamard': 3}

    In contrast, :func:`~.analyze` does not execute the circuit, so it reports the number of
    loop iterations symbolically:

    >>> qp.analyze(circuit, level=0)(3).resources.quantum_operations
    {'CNOT': 1, 'Hadamard': Expression({('a',): 1})}
    """
    qnode, partial_args, partial_kwargs = unwrap_partial(qnode)

    return apply_partial_args(partial(_track_qjit, qnode, level), partial_args, partial_kwargs)
