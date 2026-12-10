"""固定随机种子的最小逻辑测试，不使用真实图片或真实标签。"""

from __future__ import annotations

import inspect
import unittest

import torch

from experiments.learned_attribute_reranker.losses import (
    compute_reranker_losses,
    pairwise_ranking_loss,
)
from experiments.learned_attribute_reranker.model import AttributeTransitionReranker
from experiments.learned_attribute_reranker.schema import AttributeSchema


SEED = 20261210


def make_schema() -> AttributeSchema:
    sizes = [22] * 6 + [21] * 6
    attributes = {}
    for index, count in enumerate(sizes):
        name = f"attribute_{index:02d}"
        attributes[name] = {
            "type": "single" if index % 2 == 0 else "multi",
            "classes": [f"{name}_value_{value:02d}" for value in range(count)],
        }
    return AttributeSchema.from_mapping({"attributes": attributes})


def make_batch(schema: AttributeSchema, batch: int = 2, candidates: int = 5):
    text_dim = 768
    classes = schema.num_classes
    torch.manual_seed(SEED + batch + candidates)
    return {
        "text_features": torch.randn(batch, text_dim),
        "reference_attributes": torch.rand(batch, classes),
        "candidate_attributes": torch.rand(batch, candidates, classes),
        "original_scores": torch.randn(batch, candidates),
        "attribute_valid_mask": torch.ones(batch, classes, dtype=torch.bool),
        "candidate_valid_mask": torch.ones(batch, candidates, dtype=torch.bool),
    }


def make_supervision(schema: AttributeSchema, batch: int, candidates: int):
    heads = schema.num_heads
    width = schema.max_classes_per_head
    return {
        "candidate_satisfied": torch.full((batch, candidates), -1.0),
        "candidate_supervision_mask": torch.zeros(batch, candidates, dtype=torch.bool),
        "candidate_valid_mask": torch.ones(batch, candidates, dtype=torch.bool),
        "operation_targets": torch.full((batch, heads), -1, dtype=torch.long),
        "operation_mask": torch.zeros(batch, heads, dtype=torch.bool),
        "single_value_targets": torch.full((batch, heads), -1, dtype=torch.long),
        "single_value_mask": torch.zeros(batch, heads, dtype=torch.bool),
        "multi_value_targets": torch.full((batch, heads, width), -1.0),
        "multi_value_mask": torch.zeros(batch, heads, width, dtype=torch.bool),
        "attribute_satisfaction_targets": torch.full((batch, candidates, heads), -1.0),
        "attribute_satisfaction_mask": torch.zeros(batch, candidates, heads, dtype=torch.bool),
    }


class AttributeTransitionRerankerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(SEED)
        self.schema = make_schema()

    def test_schema_preserves_vocabulary_order_and_258_class_layout(self):
        self.assertEqual(self.schema.num_heads, 12)
        self.assertEqual(self.schema.num_classes, 258)
        self.assertEqual(self.schema.heads[0].name, "attribute_00")
        self.assertEqual(self.schema.head_slices[0], slice(0, 22))
        self.assertEqual(self.schema.head_slices[-1], slice(237, 258))

    def test_schema_uses_declared_attribute_order_and_checks_frozen_order(self):
        vocabulary = {
            "attribute_order": ["neck", "color"],
            "attributes": {
                "color": {"type": "multi", "classes": ["blue", "red"]},
                "neck": {"type": "single", "classes": ["v", "crew"]},
            },
        }
        frozen = {
            "models": {
                "neck": {"type": "single"},
                "color": {"type": "multi"},
            }
        }
        schema = AttributeSchema.from_mapping(vocabulary, frozen)
        self.assertEqual([head.name for head in schema.heads], ["neck", "color"])
        self.assertEqual(schema.head_slices, (slice(0, 2), slice(2, 4)))

    def test_variable_batch_and_candidate_shapes_are_finite(self):
        model = AttributeTransitionReranker(self.schema, dropout=0.0).eval()
        for batch, candidates in ((1, 1), (2, 7), (3, 13)):
            inputs = make_batch(self.schema, batch, candidates)
            with torch.no_grad():
                outputs = model(**inputs)
            self.assertEqual(outputs["scores"].shape, (batch, candidates))
            self.assertEqual(outputs["delta_scores"].shape, (batch, candidates))
            self.assertEqual(outputs["operation_logits"].shape, (batch, 12, 5))
            self.assertEqual(outputs["value_logits"].shape, (batch, 12, 22))
            for value in outputs.values():
                self.assertTrue(torch.isfinite(value).all())
            self.assertTrue((outputs["delta_scores"].abs() <= 1).all())

    def test_alpha_zero_restores_original_scores_exactly(self):
        model = AttributeTransitionReranker(self.schema, dropout=0.0).eval()
        inputs = make_batch(self.schema, 2, 4)
        with torch.no_grad():
            outputs = model(**inputs, alpha=0.0)
        self.assertTrue(torch.equal(outputs["scores"], inputs["original_scores"]))

    def test_unspecified_disabled_and_masked_attributes_do_not_correct(self):
        model = AttributeTransitionReranker(
            self.schema, dropout=0.0, operation_threshold=0.45
        ).eval()
        with torch.no_grad():
            model.text_parser.operation_head.weight.zero_()
            model.text_parser.operation_head.bias.view(12, 5)[:, :4] = -20.0
            model.text_parser.operation_head.bias.view(12, 5)[:, 4] = 20.0
        inputs = make_batch(self.schema, 2, 3)
        with torch.no_grad():
            unspecified = model(**inputs)
        self.assertTrue(torch.equal(unspecified["delta_scores"], torch.zeros_like(inputs["original_scores"])))

        with torch.no_grad():
            model.text_parser.operation_head.bias.view(12, 5)[:, :4] = -20.0
            model.text_parser.operation_head.bias.view(12, 5)[:, 0] = 20.0
        inputs["attribute_valid_mask"].zero_()
        with torch.no_grad():
            masked = model(**inputs)
        self.assertTrue(torch.equal(masked["delta_scores"], torch.zeros_like(inputs["original_scores"])))

        inputs = make_batch(self.schema, 1, 2)
        inputs["attribute_valid_mask"][:, :22] = False
        subset_model = AttributeTransitionReranker(
            self.schema, dropout=0.0, enabled_heads=[head.name for head in self.schema.heads[1:]]
        ).eval()
        with torch.no_grad():
            subset_model.text_parser.operation_head.weight.zero_()
            subset_model.text_parser.operation_head.bias.view(12, 5)[:, :4] = -20.0
            subset_model.text_parser.operation_head.bias.view(12, 5)[:, 0] = 20.0
            subset_model.text_parser.value_head.weight.zero_()
            subset_model.text_parser.value_head.bias.zero_()
            disabled = subset_model(**inputs)
        self.assertEqual(disabled["head_valid_mask"][..., 0].sum().item(), 0)
        self.assertTrue(torch.isfinite(disabled["scores"]).all())

    def test_unknown_labels_and_all_masked_supervision_have_zero_finite_loss(self):
        model = AttributeTransitionReranker(self.schema, dropout=0.0).train()
        inputs = make_batch(self.schema, 2, 3)
        outputs = model(**inputs)
        supervision = make_supervision(self.schema, 2, 3)
        # 即使占位掩码误开，-1/未知值也会被识别为未知，而不是负例。
        supervision["candidate_satisfied"].fill_(-1)
        supervision["candidate_supervision_mask"].fill_(True)
        supervision["operation_targets"].fill_(-1)
        supervision["operation_mask"].fill_(True)
        supervision["single_value_targets"].fill_(-1)
        supervision["single_value_mask"].fill_(True)
        supervision["multi_value_targets"].fill_(-1)
        supervision["multi_value_mask"].fill_(True)
        supervision["attribute_satisfaction_targets"].fill_(-1)
        supervision["attribute_satisfaction_mask"].fill_(True)
        losses = compute_reranker_losses(outputs, supervision, self.schema)
        for name in ("loss", "rank_loss", "text_loss", "attribute_loss"):
            self.assertTrue(torch.isfinite(losses[name]))
            self.assertEqual(losses[name].item(), 0.0)
        self.assertEqual(losses["rank_pair_count"].item(), 0)
        losses["loss"].backward()

    def test_known_labels_produce_each_configured_loss(self):
        model = AttributeTransitionReranker(self.schema, dropout=0.0).train()
        outputs = model(**make_batch(self.schema, 1, 2))
        supervision = make_supervision(self.schema, 1, 2)
        supervision["candidate_satisfied"][0] = torch.tensor([1.0, 0.0])
        supervision["candidate_supervision_mask"][0] = True
        supervision["operation_targets"][0, 0] = 0
        supervision["operation_mask"][0, 0] = True
        supervision["single_value_targets"][0, 0] = 0
        supervision["single_value_mask"][0, 0] = True
        supervision["multi_value_targets"][0, 1, :21] = 0
        supervision["multi_value_targets"][0, 1, 0] = 1
        supervision["multi_value_mask"][0, 1, :21] = True
        supervision["attribute_satisfaction_targets"][0, :, 0] = torch.tensor([1.0, 0.0])
        supervision["attribute_satisfaction_mask"][0, :, 0] = True
        losses = compute_reranker_losses(outputs, supervision, self.schema)
        self.assertEqual(losses["rank_pair_count"].item(), 1)
        self.assertGreater(losses["operation_loss"].item(), 0.0)
        self.assertGreater(losses["value_loss"].item(), 0.0)
        self.assertGreater(losses["attribute_loss"].item(), 0.0)

    def test_pairwise_loss_backpropagates_into_both_new_modules(self):
        model = AttributeTransitionReranker(self.schema, dropout=0.0).train()
        inputs = make_batch(self.schema, 1, 3)
        outputs = model(**inputs)
        labels = torch.tensor([[1.0, 0.0, 0.0]])
        rank_loss, count = pairwise_ranking_loss(
            outputs["scores"], labels, torch.ones_like(labels, dtype=torch.bool), margin=0.3
        )
        self.assertEqual(count.item(), 2)
        rank_loss.backward()
        parser_grad = model.text_parser.operation_head.weight.grad
        value_grad = model.text_parser.value_head.weight.grad
        scorer_grad = model.transition_scorer[-1].weight.grad
        self.assertIsNotNone(parser_grad)
        self.assertIsNotNone(value_grad)
        self.assertIsNotNone(scorer_grad)
        self.assertGreater(parser_grad.abs().sum().item(), 0.0)
        self.assertGreater(value_grad.abs().sum().item(), 0.0)
        self.assertGreater(scorer_grad.abs().sum().item(), 0.0)

    def test_optimization_ranks_explicitly_satisfied_candidate_higher(self):
        schema = AttributeSchema.from_mapping(
            {"attributes": {"color": {"type": "single", "classes": ["blue", "red"]}}}
        )
        model = AttributeTransitionReranker(
            schema, text_dim=8, hidden_dim=32, alpha=1.0, dropout=0.0
        ).train()
        with torch.no_grad():
            model.text_parser.operation_head.weight.zero_()
            model.text_parser.operation_head.bias.copy_(torch.tensor([-8.0, 8.0, -8.0, -8.0, -8.0]))
            model.text_parser.value_head.weight.zero_()
            model.text_parser.value_head.bias.copy_(torch.tensor([6.0, -6.0]))
        text = torch.zeros(1, 8)
        reference = torch.tensor([[0.05, 0.05]])
        candidates = torch.tensor([[[0.95, 0.05], [0.05, 0.95]]])
        original = torch.zeros(1, 2)
        class_mask = torch.ones(1, 2, dtype=torch.bool)
        candidate_mask = torch.ones(1, 2, dtype=torch.bool)
        satisfaction = torch.tensor([[1.0, 0.0]])
        supervision_mask = torch.ones(1, 2, dtype=torch.bool)
        optimizer = torch.optim.Adam(model.transition_scorer.parameters(), lr=0.02)
        for _ in range(120):
            optimizer.zero_grad(set_to_none=True)
            outputs = model(text, reference, candidates, original, class_mask, candidate_mask)
            loss, _ = pairwise_ranking_loss(
                outputs["scores"], satisfaction, supervision_mask, candidate_mask, margin=0.5
            )
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            trained = model(text, reference, candidates, original, class_mask, candidate_mask)
        self.assertGreater(trained["scores"][0, 0].item(), trained["scores"][0, 1].item())

    def test_forward_api_does_not_accept_training_labels(self):
        signature = inspect.signature(AttributeTransitionReranker.forward)
        self.assertNotIn("labels", signature.parameters)
        self.assertNotIn("supervision", signature.parameters)
        model = AttributeTransitionReranker(self.schema, dropout=0.0)
        inputs = make_batch(self.schema, 1, 1)
        with self.assertRaises(TypeError):
            model(**inputs, labels=torch.zeros(1, 1))


if __name__ == "__main__":
    unittest.main()
