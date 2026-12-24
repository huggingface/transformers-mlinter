# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A splittable module must not combine tensors that can live on different devices."""

import ast
import re
from pathlib import Path

from ._helpers import Violation, _class_methods, _has_rule_suppression, _top_level_classes


RULE_ID = ""  # Set by discovery

INPUT = "the module input"
PARAMETER = "its own parameter"

# Forward arguments that carry the hidden state, so they sit wherever the previous module ran.
HIDDEN_STATE_ARGS = {
    "hidden_states",
    "hidden_state",
    "x",
    "input",
    "inputs",
    "input_tensor",
    "inputs_embeds",
    "features",
}
# Modules without weights run on whatever device their input is on.
WEIGHTLESS = re.compile(
    r"Dropout|DropPath|Identity|ReLU|GELU|SiLU|Tanh|Sigmoid|Softmax|Pool|Upsample|Flatten|Fold|Loss"
)
MERGE_FUNCTIONS = {"cat", "concat", "stack", "where", "add", "mul", "matmul", "bmm"}
# Attributes and methods whose result is not a tensor on the original device.
DEVICE_FREE_ATTRS = {"shape", "device", "dtype", "ndim", "config", "training"}
DEVICE_FREE_METHODS = {"to", "type_as", "size", "tolist", "item"}


def _leaf(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def _self_attr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        return node.attr
    return None


def _no_split_names(classes: list[ast.ClassDef]) -> set[str] | None:
    """Every name listed in a literal `_no_split_modules` of the file, or None when there is no such list."""
    names: set[str] | None = None
    for cls in classes:
        for stmt in cls.body:
            targets = stmt.targets if isinstance(stmt, ast.Assign) else []
            if isinstance(stmt, ast.AnnAssign):
                targets = [stmt.target]
            if not any(_leaf(t) == "_no_split_modules" for t in targets):
                continue
            value = stmt.value  # type: ignore[union-attr]
            if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
                names = (names or set()) | {
                    e.value for e in value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)
                }
    return names


def _splittable(classes: dict[str, ast.ClassDef], names: set[str]) -> set[str]:
    """Classes accelerate can split: reachable from a top-level model without going through a listed class.

    A class built both inside and outside a listed class is still splittable where it is outside.
    """
    builds = {
        name: {_leaf(n.func) for n in ast.walk(cls) if isinstance(n, ast.Call)} & set(classes) - {name}
        for name, cls in classes.items()
    }
    built = set().union(*builds.values())
    reached: set[str] = set()
    todo = [name for name in classes if name not in built]
    while todo:
        name = todo.pop()
        if name in reached or name in names:
            continue
        reached.add(name)
        todo += builds[name]
    return reached


class _Children:
    """What `__init__` assigns to `self`: submodules with weights, weightless submodules, and parameters."""

    def __init__(self, init: ast.FunctionDef):
        self.modules: set[str] = set()
        self.weightless: set[str] = set()
        self.parameters: set[str] = set()
        for node in ast.walk(init):
            if not isinstance(node, ast.Assign):
                continue
            for name in filter(None, map(_self_attr, node.targets)):
                value = node.value
                if isinstance(value, ast.Subscript) and _leaf(value.value).startswith("ACT"):
                    self.weightless.add(name)
                elif isinstance(value, ast.Call):
                    built = _leaf(value.func)
                    if built in ("Parameter", "Buffer"):
                        self.parameters.add(name)
                    elif WEIGHTLESS.search(built):
                        self.weightless.add(name)
                    elif built[:1].isupper() or built in ("from_config", "_from_config", "load_backbone"):
                        self.modules.add(name)


class _Flow:
    """Follow, statement by statement, which child produced each local value of a `forward`.

    A value's origins are the children whose device it is on. Unknown calls have no origin, so they never report.
    """

    def __init__(self, children: _Children):
        self.children = children
        self.origins: dict[str, set[str]] = {}
        self.loop_modules: dict[str, str] = {}  # `for layer in self.layers` -> {"layer": "layers"}
        self.merges: dict[int, set[str]] = {}

    def _merge(self, node: ast.expr | ast.stmt, values: list[set[str]]) -> set[str]:
        values = [v for v in values if v]
        found = set().union(*values)
        if len(found) > 1:
            self.merges.setdefault(node.lineno, set()).update(found)
        return {min(values[0])} if values else set()

    def _per_layer(self, origins: set[str]) -> set[str]:
        """Outputs collected over a loop come from several layers of the same list."""
        looped = origins & set(self.loop_modules.values())
        return origins | {f"another `{name}` layer" for name in looped}

    def _call(self, node: ast.Call) -> set[str]:
        func = node.func
        args = [self.value(a) for a in node.args]
        name = _self_attr(func.value) if isinstance(func, ast.Subscript) else _self_attr(func)
        if name in self.children.modules:
            return {name}
        if name in self.children.weightless:
            return args[0] if args else set()
        if isinstance(func, ast.Name) and func.id in self.loop_modules:
            return {self.loop_modules[func.id]}
        if name is not None or not isinstance(func, ast.Attribute):
            return set()
        if _leaf(func.value) in ("torch", "functional", "F"):
            if func.attr in MERGE_FUNCTIONS:
                return self._merge(node, args)
            return args[0] if args else set()
        if func.attr in DEVICE_FREE_METHODS:
            return set()
        if func.attr == "append" and isinstance(func.value, ast.Name):
            self.origins.setdefault(func.value.id, set()).update(self._per_layer(args[0] if args else set()))
            return set()
        return self.value(func.value)

    def value(self, node: ast.expr | None) -> set[str]:
        if isinstance(node, ast.Name):
            return set(self.origins.get(node.id, ()))
        if isinstance(node, ast.Attribute):
            name = _self_attr(node)
            if name is not None:
                return {PARAMETER} if name in self.children.parameters else set()
            return set() if node.attr in DEVICE_FREE_ATTRS else self.value(node.value)
        if isinstance(node, ast.Subscript):
            return self.value(node.value)
        if isinstance(node, ast.UnaryOp):
            return self.value(node.operand)
        if isinstance(node, ast.BinOp):
            if isinstance(node.left, (ast.Tuple, ast.List)) or isinstance(node.right, (ast.Tuple, ast.List)):
                return set()  # building an output tuple, not tensor arithmetic
            return self._merge(node, [self.value(node.left), self.value(node.right)])
        if isinstance(node, ast.IfExp):
            return self.value(node.body) or self.value(node.orelse)
        if isinstance(node, (ast.List, ast.Tuple)):
            return set().union(*(self.value(e) for e in node.elts))
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            for generator in node.generators:
                self._bind_loop(generator.target, generator.iter)
            return self._per_layer(self.value(node.elt))
        return self._call(node) if isinstance(node, ast.Call) else set()

    def _bind_loop(self, target: ast.expr, iterable: ast.expr) -> None:
        targets = list(target.elts) if isinstance(target, ast.Tuple) else [target]
        sources = [iterable]
        if isinstance(iterable, ast.Call) and _leaf(iterable.func) in ("enumerate", "zip", "reversed"):
            sources = list(iterable.args)
            if _leaf(iterable.func) == "enumerate":
                targets = targets[1:]
        for item, source in zip(targets, sources):
            while isinstance(source, ast.Subscript):
                source = source.value
            if not isinstance(item, ast.Name):
                continue
            name = _self_attr(source)
            if name in self.children.modules:
                self.loop_modules[item.id] = name
            else:
                self.origins[item.id] = self.value(source)

    def _assign(self, target: ast.expr, origins: set[str]) -> None:
        if isinstance(target, ast.Name):
            self.origins[target.id] = set(origins)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                self._assign(item, origins)

    def run(self, body: list[ast.stmt]) -> None:
        for stmt in body:
            if isinstance(stmt, ast.Assign):
                origins = self.value(stmt.value)
                for target in stmt.targets:
                    self._assign(target, origins)
            elif isinstance(stmt, ast.AugAssign):
                if isinstance(stmt.value, (ast.Tuple, ast.List)):
                    continue
                self._assign(stmt.target, self._merge(stmt, [self.value(stmt.target), self.value(stmt.value)]))
            elif isinstance(stmt, (ast.Expr, ast.Return)):
                self.value(stmt.value)
            elif isinstance(stmt, ast.For):
                self._bind_loop(stmt.target, stmt.iter)
                self.run(stmt.body)
            elif isinstance(stmt, ast.If):
                self.run(stmt.body)
                self.run(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.While)):
                self.run(stmt.body)


def check(tree: ast.Module, file_path: Path, source_lines: list[str]) -> list[Violation]:
    if not file_path.name.startswith("modeling_"):
        return []
    class_nodes = _top_level_classes(tree)
    names = _no_split_names(class_nodes)
    if names is None:  # the model does not support `device_map="auto"`
        return []
    classes = {c.name: c for c in class_nodes}
    splittable = _splittable(classes, names)

    violations: list[Violation] = []
    for cls in class_nodes:
        methods = _class_methods(cls)
        if cls.name not in splittable or "__init__" not in methods or "forward" not in methods:
            continue
        children = _Children(methods["__init__"])
        if not children.modules:
            continue
        flow = _Flow(children)
        args = methods["forward"].args
        for arg in [*args.args, *args.kwonlyargs]:
            if arg.arg in HIDDEN_STATE_ARGS:
                flow.origins[arg.arg] = {INPUT}
        flow.run(methods["forward"].body)
        for line, found in sorted(flow.merges.items()):
            if _has_rule_suppression(source_lines, RULE_ID, line):
                continue
            named = ", ".join(f"`{o}`" if o.isidentifier() else o for o in sorted(found))
            violations.append(
                Violation(
                    file_path=file_path,
                    line_number=line,
                    message=(
                        f"{RULE_ID}: {cls.name} combines tensors from {named}, which `device_map` can place on different "
                        f"devices. Add `{cls.name}` to `_no_split_modules`, or move one side with `.to(other.device)`."
                    ),
                )
            )
    return violations
