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


class TRF070Test(RuleTestCase):
    # --- TRF070: no data-dependent output-shape ops inside forward ---

    def test_trf070_flags_nonzero_method_in_forward(self):
        source = """
class FooModel(FooPreTrainedModel):
    def forward(self, hidden_states, expert_mask):
        selected = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for idx in selected:
            hidden_states = self.experts[idx](hidden_states)
        return hidden_states
"""
        violations = self._run(mlinter.TRF070, source)
        self.assertEqual(len(violations), 1)
        self.assertIn(".nonzero()", violations[0].message)

    def test_trf070_flags_torch_nonzero_in_forward(self):
        source = """
class FooModel(FooPreTrainedModel):
    def forward(self, hidden_states, mask):
        idx = torch.nonzero(mask)
        return hidden_states[idx]
"""
        violations = self._run(mlinter.TRF070, source)
        self.assertEqual(len(violations), 1)

    def test_trf070_flags_masked_select_in_forward(self):
        source = """
class FooModel(FooPreTrainedModel):
    def forward(self, hidden_states, mask):
        vals = hidden_states.masked_select(mask)
        return vals.sum()
"""
        violations = self._run(mlinter.TRF070, source)
        self.assertEqual(len(violations), 1)
        self.assertIn(".masked_select()", violations[0].message)

    def test_trf070_flags_unique_in_forward(self):
        source = """
class FooModel(FooPreTrainedModel):
    def forward(self, input_ids):
        ids = input_ids.unique()
        return ids
"""
        violations = self._run(mlinter.TRF070, source)
        self.assertEqual(len(violations), 1)
        self.assertIn(".unique()", violations[0].message)

    def test_trf070_flags_unique_consecutive_in_forward(self):
        source = """
class FooModel(FooPreTrainedModel):
    def forward(self, hidden_states, eos_mask):
        counts = torch.unique_consecutive(eos_mask.sum(1))
        return counts
"""
        violations = self._run(mlinter.TRF070, source)
        self.assertEqual(len(violations), 1)
        self.assertIn(".unique_consecutive()", violations[0].message)

    def test_trf070_ignores_calls_outside_forward(self):
        source = """
class FooModel(FooPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.token_indices = torch.nonzero(config.mask)

    def post_process(self, hidden_states, mask):
        return hidden_states.masked_select(mask)
"""
        self.assertEqual(self._run(mlinter.TRF070, source), [])

    def test_trf070_respects_suppression(self):
        source = """
class FooModel(FooPreTrainedModel):
    def forward(self, hidden_states, expert_mask):
        # trf-ignore: TRF070
        selected = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for idx in selected:
            hidden_states = self.experts[idx](hidden_states)
        return hidden_states
"""
        self.assertEqual(self._run(mlinter.TRF070, source), [])

    def test_trf070_ignores_non_modeling_file(self):
        source = """
class FooModel(FooPreTrainedModel):
    def forward(self, hidden_states, mask):
        return hidden_states.masked_select(mask)
"""
        self.assertEqual(self._run(mlinter.TRF070, source, file_name="custom_foo.py"), [])
