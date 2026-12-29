# Copyright 2023 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
r"""This module contains the experimental transforms building blocks (core)."""

from collections.abc import Callable
from .transform import Transform, BoundTransform
from .compile_pipeline import CompilePipeline


def transform(*, pass_name: str, setup_inputs: Callable | None = None) -> Transform:
    """Create a transform that runs a named compiler pass.

    Args:
        pass_name (str): name of the compiler pass
        setup_inputs (Callable or None): function that prepares the pass arguments

    **Example**

    >>> cancel = qp.transform(pass_name="cancel-inverses")
    """
    return Transform(pass_name=pass_name, setup_inputs=setup_inputs)


__all__ = ["transform", "Transform", "BoundTransform", "CompilePipeline"]
