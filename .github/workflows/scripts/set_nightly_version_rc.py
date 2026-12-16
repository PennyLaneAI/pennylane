# Copyright 2025 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Bump the checked-out RC branch above the versions already published on TestPyPI."""

import json
import re
from pathlib import Path
from urllib.request import Request, urlopen


def next_rc_version(current: str, published: list[str]) -> str:
    """Continue the RC sequence even if the branch now carries a beta version."""
    match = re.fullmatch(r"(\d+\.\d+\.\d+)(?:[-.]?(?:a|b|dev|rc)\d+)?", current)
    if not match:
        raise ValueError(f"Unexpected PennyLane version: {current!r}")

    release = match[1]
    # The branch uses "-rcN"; TestPyPI normalizes the wheel version to "rcN".
    rc = re.compile(rf"{re.escape(release)}[-.]?rc(\d+)")
    numbers = (int(m[1]) for v in [current, *published] if (m := rc.fullmatch(v)))
    return f"{release}-rc{max(numbers, default=-1) + 1}"


def main() -> None:
    """Update the version in the working tree, not the checkout that supplied this script."""
    path = Path("pennylane2/_version.py")
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    match = re.fullmatch(r'__version__ = "([^"]+)"\n?', lines[-1])
    if not match:
        raise ValueError(f"Expected __version__ on the last line of {path}")

    request = Request(
        "https://test.pypi.org/simple/pennylane2/",
        headers={"Accept": "application/vnd.pypi.simple.v1+json"},
    )
    with urlopen(request, timeout=30) as response:
        published = json.load(response)["versions"]
    version = next_rc_version(match[1], published)
    lines[-1] = f'__version__ = "{version}"\n'
    path.write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
