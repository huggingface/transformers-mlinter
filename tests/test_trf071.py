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

import ast
import textwrap
from pathlib import Path

from mlinter import trf071


MODELING = "src/transformers/models/acme/modeling_acme.py"
MODULAR = "src/transformers/models/acme/modular_acme.py"


def _run(source: str, file_name: str = MODELING) -> list[str]:
    source = textwrap.dedent(source)
    violations = trf071.check(ast.parse(source), Path(file_name), source.splitlines())
    return [v.message for v in violations]


# --- the pre-#50379 llava shape: everything here is a violation -----------------------------------------------


LEGACY_LLAVA = """
    @dataclass
    class AcmeModelOutputWithPast(BaseModelOutputWithPast):
        image_hidden_states: torch.FloatTensor | None = None

    @dataclass
    class AcmeCausalLMOutputWithPast(ModelOutput):
        loss: torch.FloatTensor | None = None
        image_hidden_states: torch.FloatTensor | None = None

    class AcmeModel(AcmePreTrainedModel):
        def forward(self, input_ids=None, pixel_values=None, cache=None, **kwargs):
            return AcmeModelOutputWithPast(
                last_hidden_state=outputs.last_hidden_state,
                image_hidden_states=image_features,
            )

    class AcmeForConditionalGeneration(AcmePreTrainedModel):
        def forward(self, input_ids=None, pixel_values=None, cache=None, labels=None, **kwargs):
            outputs = self.model(input_ids=input_ids, pixel_values=pixel_values)
            return AcmeCausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                image_hidden_states=outputs.image_hidden_states,
            )
    """


def test_legacy_llava_shape_is_fully_flagged():
    # raise once for each returned `image_hidden_states` + once for not using `MultimodalBaseModelOutputWithPast`
    messages = _run(LEGACY_LLAVA)
    assert len(messages) == 3
    assert sum("declares a `image_hidden_states` field" in m for m in messages) == 1
    assert any("AcmeModel.forward" in m and "MultimodalBaseModelOutputWithPast" in m for m in messages)
    assert any(
        "AcmeForConditionalGeneration.forward" in m and "MultimodalCausalLMOutputWithPast" in m for m in messages
    )


# --- the post-#50379 llava shape: clean ----------------------------------------------------------------------


CURRENT_LLAVA = """
    class AcmeModel(AcmePreTrainedModel):
        def forward(
            self, input_ids=None, pixel_values=None, cache=None, mm_encoder_outputs=None, **kwargs
        ):
            image_features = None
            return MultimodalBaseModelOutputWithPast(
                last_hidden_state=outputs.last_hidden_state,
                cache=outputs.cache,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                image_outputs=mm_encoder_outputs.get("image"),
            )

    class AcmeForConditionalGeneration(AcmePreTrainedModel):
        def forward(self, input_ids=None, pixel_values=None, cache=None, labels=None, **kwargs):
            outputs = self.model(input_ids=input_ids, pixel_values=pixel_values)
            return MultimodalCausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                cache=outputs.cache,
                image_outputs=outputs.image_outputs,
            )
    """


def test_current_llava_shape_is_clean():
    assert _run(CURRENT_LLAVA) == []


def test_moe_variants_are_accepted():
    source = """
        class AcmeModel(AcmePreTrainedModel):
            def forward(self, input_ids=None, pixel_values=None, cache=None):
                return MultimodalMoeModelOutputWithPast(last_hidden_state=x, image_outputs=y)

        class AcmeForConditionalGeneration(AcmePreTrainedModel):
            def forward(self, input_ids=None, pixel_values=None, cache=None, labels=None):
                return MultimodalMoeCausalLMOutputWithPast(logits=x, image_outputs=y)
    """
    assert _run(source) == []


# --- base vs head pairing ------------------------------------------------------------------------------------


def test_head_returning_generic_causal_lm_output_is_flagged():
    source = """
        class AcmeForConditionalGeneration(AcmePreTrainedModel):
            def forward(self, input_ids=None, pixel_values=None, cache=None, labels=None):
                return CausalLMOutputWithPast(logits=logits)
    """
    (message,) = _run(source)
    assert "returns CausalLMOutputWithPast" in message
    assert "MultimodalCausalLMOutputWithPast" in message


def test_head_returning_base_output_is_flagged():
    source = """
        class AcmeForConditionalGeneration(AcmePreTrainedModel):
            def forward(self, input_ids=None, pixel_values=None, cache=None, logits_to_keep=0):
                return MultimodalBaseModelOutputWithPast(last_hidden_state=x)
    """
    (message,) = _run(source)
    assert "LM-head class" in message


def test_base_model_returning_causal_lm_output_is_flagged():
    source = """
        class AcmeModel(AcmePreTrainedModel):
            def forward(self, input_ids=None, pixel_values=None, cache=None):
                return MultimodalCausalLMOutputWithPast(logits=x)
    """
    (message,) = _run(source)
    assert "base model" in message


def test_base_model_taking_labels_is_not_mistaken_for_head():
    # A base `<Model>Model` can legitimately take `labels` (e.g. a legacy label-merge path). It does not
    # subclass GenerationMixin and is not a `For<Task>` class, so it stays the base model and returning the
    # base output is clean.
    source = """
        class AcmeModel(AcmePreTrainedModel):
            def forward(self, input_ids=None, pixel_values=None, cache=None, labels=None):
                return MultimodalBaseModelOutputWithPast(last_hidden_state=x)
    """
    assert _run(source) == []


def test_generation_mixin_head_without_for_name_is_treated_as_head():
    # A generative head may not follow the `<Model>For<Task>` naming, but it subclasses GenerationMixin, so
    # it is the head and returning the CausalLM output is clean.
    source = """
        class AcmeOmni(AcmePreTrainedModel, GenerationMixin):
            def forward(self, input_ids=None, pixel_values=None, cache=None, labels=None):
                return MultimodalCausalLMOutputWithPast(logits=x)
    """
    assert _run(source) == []


def test_vision_tower_is_out_of_scope():
    source = """
        class AcmeVisionModel(AcmePreTrainedModel):
            def forward(self, pixel_values=None, **kwargs):
                return BaseModelOutputWithPooling(last_hidden_state=x)
    """
    assert _run(source) == []


def test_dual_encoder_without_cache_is_out_of_scope():
    source = """
        class AcmeModel(AcmePreTrainedModel):
            def forward(self, input_ids=None, pixel_values=None, return_loss=None):
                return AcmeOutput(logits_per_image=x)
    """
    assert _run(source) == []


def test_encoder_decoder_is_out_of_scope():
    source = """
        class AcmeForConditionalGeneration(AcmePreTrainedModel):
            def forward(self, input_ids=None, pixel_values=None, decoder_input_ids=None, cache=None):
                return Seq2SeqLMOutput(logits=x)
    """
    assert _run(source) == []


def test_text_only_model_is_out_of_scope():
    source = """
        class AcmeForCausalLM(AcmePreTrainedModel):
            def forward(self, input_ids=None, cache=None, labels=None):
                return CausalLMOutputWithPast(logits=x)
    """
    assert _run(source) == []


def test_audio_only_model():
    source = """
        class AcmeForConditionalGeneration(AcmePreTrainedModel):
            def forward(self, input_ids=None, input_features=None, cache=None, labels=None):
                return CausalLMOutputWithPast(logits=x)
    """
    assert _run(source) == [
        "TRF071: AcmeForConditionalGeneration.forward is a multimodal forward but returns CausalLMOutputWithPast. Return MultimodalCausalLMOutputWithPast and put the encoder outputs in `image_outputs` / `video_outputs` / `audio_outputs`."
    ]


# --- return-statement handling -------------------------------------------------------------------------------


def test_only_the_forwards_own_returns_count():
    source = """
        class AcmeModel(AcmePreTrainedModel):
            def forward(self, input_ids=None, pixel_values=None, cache=None):
                def helper():
                    return BaseModelOutputWithPast(last_hidden_state=x)

                return MultimodalBaseModelOutputWithPast(last_hidden_state=x)
    """
    assert _run(source) == []


def test_non_constructor_returns_are_ignored():
    source = """
        class AcmeModel(AcmePreTrainedModel):
            def forward(self, input_ids=None, pixel_values=None, cache=None):
                if not return_dict:
                    return (x, y)
                if passthrough:
                    return outputs
                return super().forward(input_ids=input_ids)
    """
    assert _run(source) == []


def test_every_branch_is_checked():
    source = """
        class AcmeModel(AcmePreTrainedModel):
            def forward(self, input_ids=None, pixel_values=None, cache=None):
                if cond:
                    return BaseModelOutputWithPast(last_hidden_state=x)
                return AcmeOutput(last_hidden_state=x)
    """
    assert len(_run(source)) == 2


# --- deprecated attribute access -----------------------------------------------------------------------------


def test_reading_deprecated_attribute_is_not_flagged():
    # The rule only checks output-class field declarations, not attribute reads, so a plain
    # `outputs.video_hidden_states` access is left alone.
    source = """
        def helper(outputs):
            return outputs.video_hidden_states
    """
    assert _run(source, MODULAR) == []


def test_local_variable_named_image_hidden_states_is_fine():
    source = """
        def helper(vision_tower, pixel_values):
            image_hidden_states = vision_tower(pixel_values).last_hidden_state
            return image_hidden_states
    """
    assert _run(source) == []


def test_non_output_class_field_is_fine():
    source = """
        class AcmeConfig(PreTrainedConfig):
            image_hidden_states: int = 3
    """
    assert _run(source) == []


# --- file scoping and modular --------------------------------------------------------------------------------


def test_non_modeling_files_are_ignored():
    assert _run(LEGACY_LLAVA, "src/transformers/models/acme/configuration_acme.py") == []
    assert _run(LEGACY_LLAVA, "src/transformers/models/acme/processing_acme.py") == []


def test_modular_override_returning_per_model_output_is_flagged():
    source = """
        class AcmeModel(LlavaModel):
            def forward(self, input_ids=None, pixel_values=None, cache=None):
                return AcmeModelOutputWithPast(last_hidden_state=x)
    """
    assert _run(source, MODULAR) == []


def test_modular_class_inheriting_forward_from_imported_base_is_clean():
    # The forward (and so the outputs) live in the imported parent; the local AST says nothing about them.
    source = """
        class AcmeModel(LlavaModel):
            pass

        class AcmeForConditionalGeneration(LlavaForConditionalGeneration):
            pass
    """
    assert _run(source, MODULAR) == []
