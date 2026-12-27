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
"""Unit tests for ``DaskExec`` lifecycle handling."""

import sys
from types import ModuleType
from unittest.mock import MagicMock

from pennylane2.concurrency.executors.external.dask import DaskExec

_FakeCluster = type("_FakeCluster", (), {})


def _install_fake_dask(monkeypatch, *, cluster_obj, client_obj):
    dask_mod = ModuleType("dask")
    distributed_mod = ModuleType("dask.distributed")
    deploy_mod = ModuleType("dask.distributed.deploy")

    distributed_mod.LocalCluster = MagicMock(return_value=cluster_obj)
    distributed_mod.Client = MagicMock(return_value=client_obj)
    deploy_mod.Cluster = _FakeCluster

    monkeypatch.setitem(sys.modules, "dask", dask_mod)
    monkeypatch.setitem(sys.modules, "dask.distributed", distributed_mod)
    monkeypatch.setitem(sys.modules, "dask.distributed.deploy", deploy_mod)


class TestDaskExecShutdown:
    """Tests for DaskExec.shutdown()."""

    def test_shutdown_closes_local_cluster_and_client(self, monkeypatch):
        """shutdown() closes both the client and local cluster when created locally."""
        cluster = MagicMock()
        client = MagicMock()
        client.scheduler_info.return_value = {"workers": {"w0": {}}}
        _install_fake_dask(monkeypatch, cluster_obj=cluster, client_obj=client)

        executor = DaskExec(max_workers=1, persist=True)
        executor.shutdown()

        client.shutdown.assert_called_once_with()
        cluster.close.assert_called_once_with()

    def test_shutdown_without_local_cluster(self, monkeypatch):
        """shutdown() succeeds when connecting to a remote cluster URL without _cluster."""
        cluster = MagicMock()
        client = MagicMock()
        client.scheduler_info.return_value = {"workers": {"w0": {}}}
        _install_fake_dask(monkeypatch, cluster_obj=cluster, client_obj=client)

        executor = DaskExec(client_provider="tcp://127.0.0.1:8786", persist=True)
        executor.shutdown()

        client.shutdown.assert_called_once_with()
        cluster.close.assert_not_called()

    def test_shutdown_when_uninitialized(self):
        """shutdown() is a safe no-op if __init__ failed before _client/_cluster were set."""
        executor = DaskExec.__new__(DaskExec)
        executor.shutdown()
