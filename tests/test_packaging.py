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
"""Tests for PennyLane's distribution metadata."""

from importlib.metadata import requires

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def test_typing_extensions_version_requirement():
    """Require a version of typing_extensions that provides TypeIs."""
    requirements = map(Requirement, requires("pennylane2"))
    typing_extensions = next(
        req for req in requirements if canonicalize_name(req.name) == "typing-extensions"
    )
    assert "4.9.0" not in typing_extensions.specifier
    assert "4.10.0" in typing_extensions.specifier
