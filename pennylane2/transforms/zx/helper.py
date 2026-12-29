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
Helper functions for the ZX calculus module.
"""

from collections.abc import Callable
from functools import wraps

import numpy as np
from packaging.version import Version

from pennylane2.core.qscript import QuantumScript

_MIN_PYZX_VERSION = "0.10"


def _needs_pyzx(func):
    """Private function to use as a ZX-based transforms decorator to raise the
    appropriate error when the pyzx external package is missing or too old."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            # Importing pyzx calls ``np.set_printoptions(suppress=True)``; undo it.
            with np.printoptions():
                import pyzx  # pylint: disable=import-outside-toplevel

        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "The `pyzx` package is required. You can install it with `pip install 'pyzx>=0.10'`."
            ) from e

        if Version(pyzx.__version__) < Version(_MIN_PYZX_VERSION):
            raise ImportError(
                f"PennyLane's ZX transforms require pyzx>={_MIN_PYZX_VERSION}, "
                f"but version {pyzx.__version__} is installed."
            )

        return func(*args, **kwargs)

    return wrapper


def _apply_zx_transform(
    tape: QuantumScript,
    transform_fn: Callable[[object], object],
) -> QuantumScript:
    """Apply a PyZX transform and restore the original PennyLane wire labels."""
    # Avoid a circular import: converter.py imports ``_needs_pyzx`` from this module.
    from .converter import from_zx, to_zx  # pylint: disable=import-outside-toplevel

    transformed_graph = transform_fn(to_zx(tape))
    qscript = from_zx(transformed_graph)

    wire_map = dict(enumerate(tape.wires))
    mapped_operations = [op.map_wires(wire_map) for op in qscript.operations]

    return tape.copy(operations=mapped_operations)
