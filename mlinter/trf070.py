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

"""TRF070: `forward` must not use data-dependent output-shape ops (`.nonzero()`, `.masked_select()`, `.unique()`, `.unique_consecutive()`)."""

import ast
from pathlib import Path

from ._helpers import Violation, _has_rule_suppression, call_leaf_name


RULE_ID = ""  # Set by discovery

# Each produces a tensor whose shape depends on the tensor's values (an unbacked symint), which dynamo
# cannot specialize, so by default the graph breaks (and even with capture_dynamic_output_shape_ops it can
# force specialization downstream).
DATA_DEPENDENT_OPS = ("nonzero", "masked_select", "unique", "unique_consecutive")


FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def check(tree: ast.Module, file_path: Path, source_lines: list[str]) -> list[Violation]:
    if not file_path.name.startswith(("modeling_", "modular_")):
        return []

    violations: list[Violation] = []
    for function_node in ast.walk(tree):
        if not isinstance(function_node, (ast.FunctionDef, ast.AsyncFunctionDef)) or function_node.name != "forward":
            continue
        for node in ast.walk(function_node):
            if not isinstance(node, ast.Call):
                continue
            method = call_leaf_name(node)
            if method not in DATA_DEPENDENT_OPS:
                continue
            if _has_rule_suppression(source_lines, RULE_ID, node.lineno):
                continue
            violations.append(
                Violation(
                    file_path=file_path,
                    line_number=node.lineno,
                    message=(
                        f"{RULE_ID}: `.{method}()` inside `forward` has a data-dependent output shape "
                        "(an unbacked symint). By default dynamo graph-breaks here; even with "
                        "`capture_dynamic_output_shape_ops=True` it can force specialization. Compute a "
                        "fixed-shape equivalent or move it out of forward."
                    ),
                )
            )
    return violations
