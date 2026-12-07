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

"""TRF072: `base_model_prefix` must name the attribute that holds the base model."""

import ast
import re
from pathlib import Path

from ._helpers import Violation, _has_rule_suppression, is_exempt_by_cutoff


RULE_ID = ""  # Set by discovery
CUTOFF_DATE = ""  # Set by discovery from rules.toml cutoff_date; empty means no exemption

# A head class name holds `For` followed by an uppercase letter or a digit: `LlamaForCausalLM`,
# `FooForConditionalGeneration`. `ForModel` itself matches, which is why the head test runs on names
# that already end in `Model` separately.
_HEAD_RE = re.compile(r"For[A-Z0-9]")


FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def _base_names(cls: ast.ClassDef) -> list[str]:
    """Simple names of a class's bases; a base that is neither a name nor an attribute is ignored."""
    names: list[str] = []
    for base in cls.bases:
        if isinstance(base, ast.Name):
            names.append(base.id)
        elif isinstance(base, ast.Attribute):
            names.append(base.attr)
    return names


def _is_head(name: str) -> bool:
    return bool(_HEAD_RE.search(name))


def _is_model(name: str, classes: dict[str, ast.ClassDef], seen: set[str] | None = None) -> bool:
    """Whether this file's class `name` subclasses something ending in `PreTrainedModel`."""
    seen = set() if seen is None else seen
    if name in seen:
        return False
    seen.add(name)
    cls = classes.get(name)
    if cls is None:
        # A base imported from another module: a `*PreTrainedModel` name is the anchor itself.
        return name.endswith("PreTrainedModel")
    return any(_is_model(base, classes, seen) for base in _base_names(cls))


def _resolve_prefix(name: str, classes: dict[str, ast.ClassDef], seen: set[str] | None = None) -> str | None:
    """`base_model_prefix` as `name` sees it: its own body first, then its bases in order.

    A head can override the prefix its `<Model>PreTrainedModel` sets, so a single file-wide value would
    check the wrong one.
    """
    seen = set() if seen is None else seen
    if name in seen:
        return None
    seen.add(name)
    cls = classes.get(name)
    if cls is None:
        return None
    for item in cls.body:
        if not isinstance(item, ast.Assign):
            continue
        if not (isinstance(item.value, ast.Constant) and isinstance(item.value.value, str)):
            continue
        if any(isinstance(target, ast.Name) and target.id == "base_model_prefix" for target in item.targets):
            return item.value.value
    for base in _base_names(cls):
        if base in classes:
            inherited = _resolve_prefix(base, classes, seen)
            if inherited is not None:
                return inherited
    return None


def _base_model_holders(init: FunctionNode, base_models: set[str]) -> dict[str, str]:
    """`self.<attr>` targets of `__init__` assigned a locally defined base-model class."""
    holders: dict[str, str] = {}
    for node in ast.walk(init):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        callee = node.value.func
        if isinstance(callee, ast.Name):
            callee_name = callee.id
        elif isinstance(callee, ast.Attribute):
            callee_name = callee.attr
        else:
            continue
        if callee_name not in base_models:
            continue
        for target in node.targets:
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
                holders[target.attr] = callee_name
    return holders


def _find_init(cls: ast.ClassDef) -> FunctionNode | None:
    """The class's own `__init__`; an inherited one is not visible in this file."""
    for item in cls.body:
        if isinstance(item, FunctionNode) and item.name == "__init__":
            return item
    return None


def check(tree: ast.Module, file_path: Path, source_lines: list[str]) -> list[Violation]:
    if not file_path.name.startswith(("modeling_", "modular_")):
        return []
    if is_exempt_by_cutoff(file_path, CUTOFF_DATE):
        return []

    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    # The base-model classes this file defines itself, so a head's `self.x = ...` can be resolved.
    base_models = {
        name for name in classes if _is_model(name, classes) and not _is_head(name) and name.endswith("Model")
    }

    violations: list[Violation] = []
    for head_name, head in classes.items():
        if not (_is_head(head_name) and _is_model(head_name, classes)):
            continue
        init = _find_init(head)
        if init is None:
            continue
        holders = _base_model_holders(init, base_models)
        # No local base model is out of scope, and a composite holding more than one is ambiguous.
        if len(holders) != 1:
            continue
        holder = next(iter(holders))
        prefix = _resolve_prefix(head_name, classes)
        if prefix is None:
            continue
        if prefix.split(".")[0] == holder:
            continue
        if _has_rule_suppression(source_lines, RULE_ID, head.lineno):
            continue
        violations.append(
            Violation(
                file_path=file_path,
                line_number=head.lineno,
                message=(
                    f"{RULE_ID}: `{head_name}` holds its base model (`{holders[holder]}`) as `self.{holder}`, "
                    f'but `base_model_prefix` resolves to {prefix!r}. Set `base_model_prefix = "{holder}"` so '
                    "base-model access and checkpoint key mapping work."
                ),
            )
        )
    return sorted(violations, key=lambda violation: violation.line_number)
