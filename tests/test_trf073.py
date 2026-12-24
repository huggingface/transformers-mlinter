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


def model(layer: str, no_split: str = '["FooDecoderLayer"]') -> str:
    """A model that builds `FooBlock`, whose body is `layer`, outside any listed module."""
    return f"""
class FooPreTrainedModel(PreTrainedModel):
    _no_split_modules = {no_split}

class FooBlock(nn.Module):
{layer}

class FooDecoderLayer(nn.Module):
    def __init__(self, config):
        self.block = FooBlock(config)

class FooModel(FooPreTrainedModel):
    def __init__(self, config):
        self.block = FooBlock(config)
        self.layers = nn.ModuleList([FooDecoderLayer(config) for _ in range(2)])
"""


RESIDUAL = """
    def __init__(self, config):
        self.norm = nn.LayerNorm(8)
        self.dropout = nn.Dropout(0.1)
        self.proj = nn.Linear(8, 8)

    def forward(self, hidden_states):
        residual = hidden_states
        hidden_states = self.proj(self.norm(hidden_states))
        hidden_states = self.dropout(hidden_states)
        return residual + hidden_states
"""


class TRF073Test(RuleTestCase):
    # --- TRF073: a splittable module must not combine tensors from different devices ---

    def _messages(self, source, **kwargs):
        return [v.message for v in self._run(mlinter.TRF073, source, **kwargs)]

    def test_trf073_flags_residual(self):
        messages = self._messages(model(RESIDUAL))
        self.assertEqual(len(messages), 1)
        self.assertIn("FooBlock combines tensors from `proj`, the module input", messages[0])

    def test_trf073_accepts_a_listed_module(self):
        self.assertEqual(self._messages(model(RESIDUAL, '["FooDecoderLayer", "FooBlock"]')), [])

    def test_trf073_flags_every_module_when_the_list_is_empty(self):
        self.assertEqual(len(self._messages(model(RESIDUAL, "[]"))), 1)

    def test_trf073_skips_models_without_a_list(self):
        self.assertEqual(self._messages(model(RESIDUAL, "None")), [])

    def test_trf073_accepts_a_module_only_built_inside_a_listed_one(self):
        source = model(RESIDUAL).replace(
            "        self.block = FooBlock(config)\n        self.layers", "        self.layers"
        )
        self.assertEqual(self._messages(source), [])

    def test_trf073_accepts_a_value_moved_with_to(self):
        source = model(
            RESIDUAL.replace("residual + hidden_states", "residual.to(hidden_states.device) + hidden_states")
        )
        self.assertEqual(self._messages(source), [])

    def test_trf073_flags_two_children(self):
        source = model("""
    def __init__(self, config):
        self.wte = nn.Embedding(8, 8)
        self.wpe = nn.Embedding(8, 8)

    def forward(self, input_ids, position_ids):
        return self.wte(input_ids) + self.wpe(position_ids)
""")
        self.assertIn("`wpe`, `wte`", self._messages(source)[0])

    def test_trf073_flags_its_own_parameter(self):
        source = model("""
    def __init__(self, config):
        self.patch_embedding = nn.Conv2d(3, 8, 1)
        self.class_embedding = nn.Parameter(torch.zeros(1, 1, 8))

    def forward(self, pixel_values):
        embeds = self.patch_embedding(pixel_values).flatten(2)
        return torch.cat([self.class_embedding.expand(2, 1, -1), embeds], dim=1)
""")
        self.assertIn("its own parameter, `patch_embedding`", self._messages(source)[0])

    def test_trf073_flags_outputs_collected_over_a_module_list(self):
        source = model("""
    def __init__(self, config):
        self.convs = nn.ModuleList([nn.Conv2d(8, 8, 1) for _ in range(3)])

    def forward(self, features):
        outputs = []
        for conv in self.convs:
            outputs.append(conv(features))
        return torch.cat(outputs, dim=1)
""")
        self.assertIn("another `convs` layer", self._messages(source)[0])

    def test_trf073_accepts_a_chain_and_an_output_tuple(self):
        source = model("""
    def __init__(self, config):
        self.encoder = FooEncoder(config)
        self.head = nn.Linear(8, 8)

    def forward(self, hidden_states):
        outputs = self.encoder(hidden_states)
        logits = self.head(outputs[0]) * 2
        return (logits,) + outputs[1:]
""")
        self.assertEqual(self._messages(source), [])

    def test_trf073_can_be_suppressed(self):
        source = model(
            RESIDUAL.replace(
                "return residual + hidden_states", "return residual + hidden_states  # trf-ignore: TRF073"
            )
        )
        self.assertEqual(self._messages(source), [])

    def test_trf073_only_reads_modeling_files(self):
        self.assertEqual(self._messages(model(RESIDUAL), file_name="modular_foo.py"), [])
