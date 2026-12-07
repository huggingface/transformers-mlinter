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


from tests.rule_test_utils import RuleTestCase, mlinter


class TRF072Test(RuleTestCase):
    # --- TRF072: base_model_prefix must name the attribute holding the base model ---

    def test_trf072_flags_prefix_not_matching_holder(self):
        source = """
class FooPreTrainedModel(PreTrainedModel):
    base_model_prefix = "model"


class FooModel(FooPreTrainedModel):
    pass


class FooForCausalLM(FooPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.backbone = FooModel(config)
"""
        violations = self._run(mlinter.TRF072, source)
        self.assertEqual(len(violations), 1)
        self.assertIn("backbone", violations[0].message)
        self.assertIn("base_model_prefix", violations[0].message)

    def test_trf072_accepts_matching_prefix(self):
        source = """
class FooPreTrainedModel(PreTrainedModel):
    base_model_prefix = "model"


class FooModel(FooPreTrainedModel):
    pass


class FooForCausalLM(FooPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.model = FooModel(config)
"""
        self.assertEqual(self._run(mlinter.TRF072, source), [])

    def test_trf072_resolves_overridden_prefix(self):
        source = """
class FooPreTrainedModel(PreTrainedModel):
    base_model_prefix = "model"


class FooModel(FooPreTrainedModel):
    pass


class FooForQuestionAnswering(FooPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        super().__init__(config)
        self.model = FooModel(config)
"""
        violations = self._run(mlinter.TRF072, source)
        self.assertEqual(len(violations), 1)
        self.assertIn("'transformer'", violations[0].message)

    def test_trf072_skips_head_building_no_base_model(self):
        source = """
class FooPreTrainedModel(PreTrainedModel):
    base_model_prefix = "model"


class FooEncoder(nn.Module):
    pass


class FooForCausalLM(FooPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.encoder = FooEncoder(config)
"""
        self.assertEqual(self._run(mlinter.TRF072, source), [])

    def test_trf072_skips_ambiguous_multiple_base_models(self):
        source = """
class FooPreTrainedModel(PreTrainedModel):
    base_model_prefix = "model"


class FooModel(FooPreTrainedModel):
    pass


class FooAuxModel(FooPreTrainedModel):
    pass


class FooForConditionalGeneration(FooPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.backbone = FooModel(config)
        self.aux = FooAuxModel(config)
"""
        self.assertEqual(self._run(mlinter.TRF072, source), [])

    def test_trf072_ignores_calls_outside_init(self):
        source = """
class FooPreTrainedModel(PreTrainedModel):
    base_model_prefix = "model"


class FooModel(FooPreTrainedModel):
    pass
"""
        self.assertEqual(self._run(mlinter.TRF072, source), [])

    def test_trf072_respects_suppression(self):
        source = """
class FooPreTrainedModel(PreTrainedModel):
    base_model_prefix = "model"


class FooModel(FooPreTrainedModel):
    pass


# trf-ignore: TRF072
class FooForCausalLM(FooPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.backbone = FooModel(config)
"""
        self.assertEqual(self._run(mlinter.TRF072, source), [])

    def test_trf072_ignores_non_modeling_file(self):
        source = """
class FooPreTrainedModel(PreTrainedModel):
    base_model_prefix = "model"


class FooModel(FooPreTrainedModel):
    pass


class FooForCausalLM(FooPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.backbone = FooModel(config)
"""
        self.assertEqual(self._run(mlinter.TRF072, source, file_name="configuration_foo.py"), [])
