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

"""Tests for the nightly RC publisher, run from a separate release checkout."""

import io
import json
import runpy
from pathlib import Path
from unittest.mock import patch

import pytest

SCRIPT = Path(__file__).parents[1] / ".github/workflows/scripts/set_nightly_version_rc.py"


@pytest.fixture
def version_file(tmp_path, monkeypatch):
    """The workflow keeps the script from main but changes the RC branch's version."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "pennylane2/_version.py"
    path.parent.mkdir()
    return path


@pytest.mark.parametrize(
    "current,published,expected",
    [
        ("2.0.0b1", ["2.0.0rc9", "2.0.0.dev11", "2.1.0rc20"], "2.0.0-rc10"),
        ("2.0.0-rc10", ["2.0.0rc9"], "2.0.0-rc11"),
        ("2.0.0rc1", ["2.0.0rc10", "2.0.0rc9"], "2.0.0-rc11"),
        ("2.1.0", ["2.0.0rc9", "2.1.0rc2.dev1"], "2.1.0-rc0"),
    ],
)
def test_bump_rc(version_file, current, published, expected):
    """Only RCs of the same release on the branch and TestPyPI count."""
    version_file.write_text(f'# header\n__version__ = "{current}"\n', encoding="utf-8")
    response = io.StringIO(json.dumps({"versions": published}))
    with patch("urllib.request.urlopen", return_value=response):
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert version_file.read_text(encoding="utf-8") == f'# header\n__version__ = "{expected}"\n'


def test_index_failure_leaves_version_untouched(version_file):
    """A failed lookup must not reset the sequence after a beta."""
    original = '__version__ = "2.0.0b1"\n'
    version_file.write_text(original, encoding="utf-8")
    with patch("urllib.request.urlopen", side_effect=TimeoutError), pytest.raises(TimeoutError):
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert version_file.read_text(encoding="utf-8") == original
