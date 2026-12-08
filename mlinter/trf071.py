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

"""TRF071: multimodal models must return the shared Multimodal* output classes."""

import ast
import re
from collections.abc import Iterator
from pathlib import Path

from ._helpers import Violation


RULE_ID = ""  # Set by discovery

_FILE_PREFIXES = ("modeling_", "modular_")

# Deprecated per-modality attributes (BC properties on the shared outputs) -> what to use instead.
_DEPRECATED_ATTRS = {
    "image_hidden_states": "image_outputs",
    "video_hidden_states": "video_outputs",
    "audio_hidden_states": "audio_outputs",
    "image_features": "image_outputs",
    "video_features": "video_outputs",
    "audio_features": "audio_outputs",
}

# A forward is a multimodal generative forward when it takes text, a non-text modality and a cache,
# and is not an encoder-decoder. This keeps vision towers (no text input), dual encoders like CLIP (no
# cache) and seq2seq models like BLIP/Florence (decoder_input_ids) out of scope.
_TEXT_INPUTS = {"input_ids"}
_CACHE_ARGS = {"cache"}
_MODALITY_INPUTS = {
    "pixel_values",
    "input_features",
    "input_values",
    "pixel_values_images",  # old names and deprecated already
    "pixel_values_videos",  # old names and deprecated already
    "mm_encoder_outputs",
}
_SEQ2SEQ_ARGS = {"decoder_input_ids"}
# The LM-head class is a generative head: it subclasses `GenerationMixin`, or (for the standard naming) is a
# `<Model>For<Task>` class. A base `<Model>Model` matches neither, so even one that takes `labels` (e.g. a
# legacy label-merge path) stays the base model rather than being mistaken for the head and wrongly required to
# return the CausalLM output. `For[A-Z0-9]` (not a bare "For") avoids matching names like `Conformer`.
_GENERATION_MIXIN = "GenerationMixin"
_HEAD_NAME_RE = re.compile(r"For[A-Z0-9]")

_SHARED_PREFIX = "Multimodal"
# Generic outputs from modeling_outputs.py. A class whose bases all end here has no shared multimodal ancestor.
_GENERIC_PREFIXES = (
    "ModelOutput",
    "BaseModelOutput",
    "CausalLMOutput",
    "MoeModelOutput",
    "MoeCausalLMOutput",
    "Seq2Seq",
)
_BASE_OUTPUT = "MultimodalBaseModelOutputWithPast"
_HEAD_OUTPUT = "MultimodalCausalLMOutputWithPast"


def _param_names(func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    args = func.args
    return {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}


def _callee_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _own_returns(func: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[ast.Return]:
    """Yield the `return`s of `func` itself, not those of nested functions, lambdas or classes."""
    stack: list[ast.AST] = list(func.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Return):
            yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))


def _base_name(base: ast.expr) -> str | None:
    if isinstance(base, ast.Name):
        return base.id
    if isinstance(base, ast.Attribute):
        return base.attr
    return None


def _classify(name: str, classes: dict[str, ast.ClassDef], seen: frozenset[str] = frozenset()) -> tuple[str, str]:
    """Trace an output class back through local bases.

    Returns ("shared", <Multimodal* root>) if it descends from a shared multimodal output (subclassing one to
    add fields is fine), ("generic", name) if it only descends from generic outputs, and ("unknown", name) if the
    chain leaves the file through a base we cannot see.
    """
    if name.startswith(_SHARED_PREFIX):
        return "shared", name
    cls = classes.get(name)
    if cls is None:
        return ("generic" if name.startswith(_GENERIC_PREFIXES) else "unknown"), name
    if name in seen:
        return "unknown", name
    results = [_classify(base_name, classes, seen | {name}) for base in cls.bases if (base_name := _base_name(base))]
    for kind in ("shared", "unknown"):
        for result in results:
            if result[0] == kind:
                return result
    return "generic", name


def _is_output_like(cls: ast.ClassDef) -> bool:
    names = [cls.name]
    for base in cls.bases:
        if isinstance(base, ast.Name):
            names.append(base.id)
        elif isinstance(base, ast.Attribute):
            names.append(base.attr)
    return any("Output" in name for name in names)


def _check_deprecated_fields(cls: ast.ClassDef, file_path: Path) -> list[Violation]:
    """Per-model output classes must not (re)declare the deprecated per-modality fields."""
    if not _is_output_like(cls):
        return []
    violations = []
    for stmt in cls.body:
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id in _DEPRECATED_ATTRS
        ):
            replacement = _DEPRECATED_ATTRS[stmt.target.id]
            violations.append(
                Violation(
                    file_path=file_path,
                    line_number=stmt.lineno,
                    message=(
                        f"{RULE_ID}: {cls.name} declares a `{stmt.target.id}` field. Do not define a per-model "
                        f"output class; return {_BASE_OUTPUT} / {_HEAD_OUTPUT} and expose `{replacement}`."
                    ),
                )
            )
    return violations


def _check_forward_returns(cls: ast.ClassDef, file_path: Path, classes: dict[str, ast.ClassDef]) -> list[Violation]:
    violations = []
    for stmt in cls.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) or stmt.name != "forward":
            continue
        params = _param_names(stmt)
        if not (
            params & _TEXT_INPUTS and params & _MODALITY_INPUTS and params & _CACHE_ARGS and not params & _SEQ2SEQ_ARGS
        ):
            continue
        is_head = bool(_HEAD_NAME_RE.search(cls.name)) or any(
            _base_name(base) == _GENERATION_MIXIN for base in cls.bases
        )
        expected = _HEAD_OUTPUT if is_head else _BASE_OUTPUT

        for ret in _own_returns(stmt):
            if not isinstance(ret.value, ast.Call):
                continue
            callee = _callee_name(ret.value)
            # `return super().forward(...)` and friends are not output constructors.
            if callee is None or "Output" not in callee:
                continue
            kind, root = _classify(callee, classes)
            # In a modular file an output class we cannot resolve comes from the parent model: inconclusive.
            if kind == "unknown" and file_path.name.startswith("modular_"):
                continue
            if kind != "shared":
                violations.append(
                    Violation(
                        file_path=file_path,
                        line_number=ret.lineno,
                        message=(
                            f"{RULE_ID}: {cls.name}.forward is a multimodal forward but returns "
                            f"{callee}. Return {expected} and put the encoder outputs in `image_outputs` / "
                            f"`video_outputs` / `audio_outputs`."
                        ),
                    )
                )
            elif is_head != ("CausalLM" in root):
                violations.append(
                    Violation(
                        file_path=file_path,
                        line_number=ret.lineno,
                        message=(
                            f"{RULE_ID}: {cls.name}.forward returns {callee} (a {root}), but "
                            f"{'the LM-head class' if is_head else 'the base model'} must return {expected}."
                        ),
                    )
                )
    return violations


def check(tree: ast.Module, file_path: Path, source_lines: list[str]) -> list[Violation]:
    if not file_path.name.startswith(_FILE_PREFIXES):
        return []

    classes = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    violations: list[Violation] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            violations.extend(_check_forward_returns(node, file_path, classes))
            # One finding per file is enough: a wrong-output-class return already points the author at the
            # shared classes, so don't pile on deprecated-field violations once anything has been flagged.
            if not violations:
                violations.extend(_check_deprecated_fields(node, file_path))
    return sorted(violations, key=lambda v: v.line_number)
