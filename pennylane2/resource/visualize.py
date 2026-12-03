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
"""Visualize the graph-decomposition solver solution for a compiled circuit."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property, partial
from pathlib import Path

import networkx as nx

from pennylane2 import capture
from pennylane2.core.transforms import BoundTransform, CompilePipeline
from pennylane2.workflow.get_compile_pipeline import unwrap_qjit_qnode

from ._utils import apply_partial_args, check_no_tape_transforms, unwrap_partial

_DECOMPOSE_PASS = "graph-decomposition"
_VISUALIZE_PREFIX = "pennylane_visualize"


def _chosen_rule_ids(data: dict) -> set[str]:
    """Return rule ids selected in ``data["solution"]``."""
    return {
        entry["chosen_rule_id"]
        for entry in data.get("solution", {}).values()
        if entry.get("chosen_rule_id")
    }


def _get_solution_ids(data: dict) -> set[str]:
    """Return op and rule ids on the chosen decomposition paths from the roots."""
    solution = data.get("solution", {})
    rules_by_id = {rule["rule_id"]: rule for rule in data.get("rules", [])}
    queue = list(data.get("roots", []))
    seen: set[str] = set()
    solution_ids: set[str] = set()

    while queue:
        op_id = queue.pop()
        if op_id in seen:
            continue
        seen.add(op_id)
        solution_ids.add(op_id)

        chosen = solution.get(op_id, {}).get("chosen_rule_id")
        if not chosen:
            continue

        solution_ids.add(chosen)
        rule = rules_by_id.get(chosen)
        if rule is None:
            continue
        for inp in rule.get("inputs", []):
            queue.append(inp["op"])

    return solution_ids


def _op_display_name(op_id: str, name_by_id: dict[str, str]) -> str:
    """Short display label for an operator id."""
    return name_by_id.get(op_id, op_id)


def _build_decomp_graph(data: dict, only_solution: bool = True) -> nx.MultiDiGraph:
    """Build the decomposition digraph from a solver JSON dump.

    Step 1: seed operator nodes whose ``name`` is in the target gateset at
    ``level=0``.

    Step 2+: from the gateset wave, repeatedly add rules whose inputs are
    already visited (frozen for the wave), with hyperedges
    ``inputs → rule → output``, until no new operator frontier remains.
    Each wave: rules at ``rule_level``, new outputs at ``output_level``, then
    both levels increase by 2.

    When ``only_solution`` is ``True`` (default), only nodes on the chosen
    decomposition paths from the roots are included.
    """
    graph = nx.MultiDiGraph()
    gateset = set(data.get("gateset", {}))
    roots = set(data.get("roots", []))
    solution_ids = _get_solution_ids(data)
    name_by_id = {
        op["id"]: op.get("name") or op["id"] for op in data.get("operators", [])
    }

    def _solution_style(node_id: str) -> dict:
        if node_id in solution_ids:
            return {"style": "filled", "fillcolor": "lightblue"}
        return {}

    def _solution_edge(u: str, v: str) -> dict:
        if u in solution_ids and v in solution_ids:
            return {"color": "blue"}
        return {}

    for op in data.get("operators", []):
        name = op.get("name")
        if name not in gateset:
            continue
        op_id = op["id"]
        if only_solution and op_id not in solution_ids:
            continue
        graph.add_node(
            op_id,
            kind="op",
            label=name or op_id,
            shape="ellipse",
            level=0,
            gateset=True,
            root=op_id in roots,
            **_solution_style(op_id),
        )

    frontier = {n for n, attrs in graph.nodes(data=True) if attrs.get("kind") == "op"}
    visited = set(frontier)
    added_rules: set[str] = set()
    rule_level = 1
    output_level = 2

    while frontier:
        next_frontier: list[str] = []
        for rule in data.get("rules", []):
            rule_id = rule["rule_id"]
            if rule_id in added_rules:
                continue
            if only_solution and rule_id not in solution_ids:
                continue
            inputs = [inp["op"] for inp in rule.get("inputs", [])]
            if not inputs or not all(op_id in visited for op_id in inputs):
                continue

            output = rule["output"]
            graph.add_node(
                rule_id,
                kind="rule",
                label=rule.get("frontend_name") or rule_id,
                shape="box",
                level=rule_level,
                rule_id=rule_id,
                **_solution_style(rule_id),
            )
            added_rules.add(rule_id)
            # Defer visited until wave end so mid-wave outputs cannot unlock
            # further rules at this level.
            if output not in visited and output not in next_frontier:
                graph.add_node(
                    output,
                    kind="op",
                    label=name_by_id.get(output, output),
                    shape="ellipse",
                    level=output_level,
                    gateset=name_by_id.get(output) in gateset,
                    root=output in roots,
                    **_solution_style(output),
                )
                next_frontier.append(output)
            for inp in rule.get("inputs", []):
                graph.add_edge(
                    inp["op"],
                    rule_id,
                    multiplicity=int(inp.get("multiplicity", 1)),
                    **_solution_edge(inp["op"], rule_id),
                )
            graph.add_edge(rule_id, output, **_solution_edge(rule_id, output))

        frontier = set(next_frontier)
        visited.update(frontier)
        rule_level += 2
        output_level += 2

    return graph


def _write_graph_dot(graph: nx.MultiDiGraph, path: str | Path) -> Path:
    """Write ``graph`` as a Graphviz DOT file to ``path``."""
    # pylint: disable-next=import-outside-toplevel
    import pydot
    from networkx.drawing.nx_pydot import to_pydot  # pylint: disable=import-outside-toplevel

    def _quoted(name) -> str:
        return '"' + str(name).replace("\\", "\\\\").replace('"', '\\"') + '"'

    export = nx.MultiDiGraph()
    by_level: dict[int, list[str]] = {}
    for node, attrs in graph.nodes(data=True):
        quoted_node = _quoted(node)
        by_level.setdefault(int(attrs.get("level", 0)), []).append(quoted_node)
        node_attrs = {
            "label": str(attrs.get("label", node)),
            "shape": str(attrs.get("shape", "ellipse")),
        }
        if "style" in attrs:
            node_attrs["style"] = str(attrs["style"])
        if "fillcolor" in attrs:
            node_attrs["fillcolor"] = str(attrs["fillcolor"])
        export.add_node(quoted_node, **node_attrs)
    for u, v, attrs in graph.edges(data=True):
        edge_attrs = {}
        if "color" in attrs:
            edge_attrs["color"] = str(attrs["color"])
        export.add_edge(_quoted(u), _quoted(v), **edge_attrs)

    dot = to_pydot(export)
    for level, nodes in sorted(by_level.items()):
        sub = pydot.Subgraph(graph_name=f"level_{level}", rank="same")
        for quoted_node in nodes:
            sub.add_node(pydot.Node(quoted_node))
        dot.add_subgraph(sub)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dot.write(str(path))
    return path


@dataclass
class GraphDecompDump:
    """One graph-decomposition solver dump produced by :func:`~.visualize`."""

    index: int
    stage: str
    pass_label: str
    path: Path
    data: dict
    only_solution: bool = True

    @property
    def status(self) -> str:
        """Solver status string from the dump JSON."""
        return self.data.get("status", "unknown")

    @property
    def roots(self) -> list[str]:
        """Root operator ids from the dump JSON."""
        return list(self.data.get("roots", []))

    @cached_property
    def graph(self) -> nx.MultiDiGraph:
        """Decomposition digraph grown from the gateset toward the roots."""
        return _build_decomp_graph(self.data, only_solution=self.only_solution)

    @property
    def chosen_rules(self) -> list[dict]:
        """Rules selected by the solver, in dump order."""
        chosen = _chosen_rule_ids(self.data)
        return [rule for rule in self.data.get("rules", []) if rule["rule_id"] in chosen]

    @property
    def unused_rules(self) -> list[dict]:
        """Candidate rules that were not selected."""
        chosen = _chosen_rule_ids(self.data)
        return [rule for rule in self.data.get("rules", []) if rule["rule_id"] not in chosen]

    def write_dot(self, path: str | Path | None = None) -> Path:
        """Write this dump's graph as a Graphviz DOT file.

        Args:
            path: Destination ``.dot`` path. Defaults to next to the JSON dump.

        Returns:
            The path written.
        """
        if path is None:
            path = self.path.with_suffix(".dot")
        return _write_graph_dot(self.graph, path)

    def __repr__(self) -> str:
        name_by_id = {
            op["id"]: op.get("name") or op["id"] for op in self.data.get("operators", [])
        }
        rules_by_id = {rule["rule_id"]: rule for rule in self.data.get("rules", [])}
        lines = [
            f"GraphDecompDump[{self.index}] {self.stage} {self.pass_label} "
            f"status={self.status} roots={len(self.roots)} nodes={self.graph.number_of_nodes()}"
        ]
        lines.append("  Chosen:")
        solution = self.data.get("solution", {})
        if not self.chosen_rules:
            lines.append("    (none)")
        else:
            for op_id, entry in solution.items():
                rule_id = entry.get("chosen_rule_id")
                if not rule_id:
                    continue
                rule = rules_by_id.get(rule_id, {})
                label = rule.get("frontend_name") or rule_id
                op_name = _op_display_name(op_id, name_by_id)
                cost = entry.get("total_cost", "")
                lines.append(f"    {op_name} → {label}  ({rule_id}, cost={cost})")
        lines.append(f"  Unused rules: {len(self.unused_rules)}")
        lines.append(f"  json: {self.path}")
        return "\n".join(lines)


@dataclass
class VisualizationResult:
    """Collected solver dumps from :func:`~.visualize`."""

    output_dir: Path
    dumps: list[GraphDecompDump] = field(default_factory=list)

    def write_dot(self, index: int = 0, path: str | Path | None = None) -> Path:
        """Write dump ``index`` as a DOT file. See :meth:`GraphDecompDump.write_dot`."""
        if not self.dumps:
            raise ValueError("No graph-decomposition dumps to export.")
        return self.dumps[index].write_dot(path)

    def __repr__(self) -> str:
        if not self.dumps:
            return f"VisualizationResult (0 dumps) in {self.output_dir}"
        lines = [f"VisualizationResult ({len(self.dumps)} dumps) in {self.output_dir}"]
        for dump in self.dumps:
            lines.append(repr(dump))
        return "\n".join(lines)


def _require_capture(qjit) -> None:
    """Raise if ``qjit`` was not compiled with program capture."""
    uses_capture = qjit.compile_options.capture
    if uses_capture == "global":
        uses_capture = capture.enabled()
    if not uses_capture:
        raise ValueError(
            "qp.visualize requires program capture. Compile the QNode with qp.qjit(capture=True)."
        )


def _with_json_dump(bound: BoundTransform, fname: str) -> BoundTransform:
    """Return a copy of ``bound`` that writes the solver graph to ``fname``."""
    return BoundTransform(
        bound._transform,  # pylint: disable=protected-access
        args=bound.args,
        kwargs={**bound.kwargs, "output_json": True, "output_fname": fname},
    )


def _pass_label(bound: BoundTransform) -> str:
    """Short label for a graph-decomposition BoundTransform."""
    gate_set = bound.kwargs.get("gate_set")
    if gate_set is None:
        return repr(bound)
    if isinstance(gate_set, dict):
        names = sorted(str(k) for k in gate_set)
    else:
        names = sorted(str(g) for g in gate_set)
    preview = ", ".join(names[:4])
    if len(names) > 4:
        preview += ", ..."
    return f"graph-decomposition(gate_set={{{preview}}})"


def _annotate_pipeline(
    pipeline: CompilePipeline, output_dir: Path, stage: str, start_index: int
) -> tuple[CompilePipeline, list[tuple[int, str, str, Path]]]:
    """Annotate graph-decomposition passes in ``pipeline`` with unique dump paths."""
    new_pipeline = CompilePipeline()
    expected: list[tuple[int, str, str, Path]] = []
    dump_index = start_index

    for bound in pipeline:
        if bound.pass_name != _DECOMPOSE_PASS:
            new_pipeline += bound
            continue
        path = output_dir / f"graph_decomp_{stage}_{dump_index}.json"
        new_pipeline += _with_json_dump(bound, str(path))
        expected.append((dump_index, stage, _pass_label(bound), path))
        dump_index += 1

    return new_pipeline, expected


def _load_dumps(
    expected: list[tuple[int, str, str, Path]], only_solution: bool = True
) -> list[GraphDecompDump]:
    """Load JSON dumps produced by annotated graph-decomposition passes."""
    dumps: list[GraphDecompDump] = []
    for index, stage, pass_label, path in expected:
        if not path.exists():
            raise FileNotFoundError(
                f"Expected graph-decomposition dump for {stage} pass {index} at {path}, "
                "but the file was not written. Ensure Catalyst forwards output_json/output_fname "
                "for graph-decomposition (including device_graph_decomposition_kwargs)."
            )
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        dumps.append(
            GraphDecompDump(
                index=index,
                stage=stage,
                pass_label=pass_label,
                path=path,
                data=data,
                only_solution=only_solution,
            )
        )
    return dumps


def _visualize_qjit(
    func, output_dir: Path | None, *args, only_solution: bool = True, **kwargs
) -> VisualizationResult:
    """Compile ``func`` with dump kwargs on every graph-decomposition and return the dumps."""
    from catalyst import QJIT  # pylint: disable=import-outside-toplevel

    original_qnode = unwrap_qjit_qnode(func, fn_name="qp.visualize")
    _require_capture(func)
    check_no_tape_transforms(original_qnode.compile_pipeline)

    if output_dir is None:
        output_dir = Path(
            tempfile.mkdtemp(prefix=f"{_VISUALIZE_PREFIX}_{os.getpid()}_{time.time_ns()}_")
        )
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    # pylint: disable-next=protected-access
    user_pipeline = copy.deepcopy(original_qnode._compile_pipeline)
    new_user_pipeline, expected = _annotate_pipeline(user_pipeline, output_dir, "user", 0)

    post_pipeline = copy.deepcopy(original_qnode.post_device_pipeline)
    new_post_pipeline, post_expected = _annotate_pipeline(
        post_pipeline, output_dir, "post-device", len(expected)
    )
    expected.extend(post_expected)

    device_index = len(expected)
    device_path = output_dir / f"graph_decomp_device_{device_index}.json"
    expected.append((device_index, "device", "Device Preprocessing", device_path))

    new_qnode = original_qnode.update_pipelines(
        new_user_pipeline, post_device_pipeline=new_post_pipeline
    )

    compile_options = copy.deepcopy(func.compile_options)
    compile_options.target = "mlir_opt"
    compile_options.enable_aot_compilation = False
    compile_options.skip_preprocess = False
    compile_options.device_graph_decomposition_kwargs = {
        "output_json": True,
        "output_fname": str(device_path),
    }
    if compile_options.pipelines is None:
        compile_options.pipelines = [("pipe", ["user-transform-stage"])]

    QJIT(new_qnode, compile_options=compile_options).aot_compile(*args, **kwargs)

    dumps = _load_dumps(expected, only_solution=only_solution)
    return VisualizationResult(output_dir=output_dir, dumps=dumps)


def visualize(
    qnode,
    *,
    output_dir: str | Path | None = None,
    only_solution: bool = True,
) -> Callable[..., VisualizationResult]:
    r"""Dump and visualize the graph-decomposition solver solution(s) for a qjit'd circuit.

    Compiles the QNode with its existing :class:`~.CompilePipeline`, enabling JSON dumps on
    every ``graph-decomposition`` pass (user transforms and device preprocessing). Does not
    insert resource-analysis passes.

    Each dump builds a :class:`networkx.MultiDiGraph` grown from the target gateset toward
    the circuit roots. Export it with :meth:`~.resource.visualize.GraphDecompDump.write_dot`.
    By default only the chosen solution paths are included; pass ``only_solution=False`` for
    the full candidate graph.

    .. note::

        Only QNodes decorated with :func:`@qp.qjit(capture=True) <~pennylane2.qjit>` are supported.
        Writing DOT files requires ``pydot``. Render with Graphviz, e.g.
        ``dot -Tpng out.dot -o out.png``.

    Args:
        qnode (:class:`~catalyst.jit.QJIT`): the qjit'd QNode to visualize.
        output_dir (str | Path | None): Directory for JSON dumps. Defaults to a new
            temporary directory that is not automatically deleted.
        only_solution (bool): If ``True`` (default), only include operators and rules on
            the chosen decomposition paths from the roots.

    Returns:
        A function with the same argument signature as ``qnode``. Calling it returns a
        :class:`~.resource.visualize.VisualizationResult` with one dump per
        graph-decomposition pass.

    .. seealso:: :func:`~.analyze`, :func:`~.estimate`

    **Example**

    .. code-block:: python

        @qp.qjit(capture=True)
        @qp.decompose(gate_set={"RX", "RZ", "CNOT"})
        @qp.qnode(qp.device("null.qubit", wires=2))
        def circuit(x):
            qp.Hadamard(0)
            qp.CRX(x, wires=[0, 1])
            return qp.probs()

        result = qp.visualize(circuit)(0.5)
        print(result)
        result.dumps[0].graph          # networkx MultiDiGraph
        result.write_dot(0, "out.dot") # Graphviz DOT file
    """
    qnode, partial_args, partial_kwargs = unwrap_partial(qnode)
    out = None if output_dir is None else Path(output_dir)
    return apply_partial_args(
        partial(_visualize_qjit, qnode, out, only_solution=only_solution),
        partial_args,
        partial_kwargs,
    )
