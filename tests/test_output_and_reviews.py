import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from refund_auditor.module.refundauditor import (
    decider_prompt, input_capabilities, verifier_prompt, verifier_result,
)
from refund_auditor.pipeline.store import AuditStore, model_directory
from refund_auditor.pipeline.types import AuditCase, AuditImage, ModelSpec, PipelineContext


def make_case(reviews):
    return AuditCase(
        case_id="sample", key="sample", bucket="Negative", category="category",
        label="Negative", generator=None, review_id="1", review_texts=reviews,
        images=[AuditImage(str(i), Path(f"{i}.jpg"), f"{i}.jpg")
                for i in range(len(reviews))],
        mode="MultiImage_WithReview", case_granularity="review_group",
        review_text_state="matched", image_group_state="multi_valid",
    )


class OutputPathTests(unittest.TestCase):
    def test_model_names_stay_in_output_and_preserve_identity(self):
        names = ["../../escaped", "/absolute", r"C:\outside", r"..\..\outside",
                 "org/model", "org__model", "CON", "NUL.txt", "model.",
                 "qwen3.7-plus", "", "a" * 300]
        self.assertEqual(len({model_directory(n) for n in names}), len(names))
        self.assertEqual(model_directory("qwen3.7-plus"), "qwen3.7-plus")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            case = make_case(["review"])
            models = [ModelSpec(n, "openai_compat", n, "TEST_KEY") for n in names]
            store = AuditStore(root, models, [case])
            for model in models:
                report = {
                    "model": {"name": model.name}, "case": case.to_json(),
                    "final_report": {"mllm_decision": "approve"},
                    "modules": {"extractor": {"status": "ok", "output": {}}},
                    "api_usage": {"requests": [{"raw_response_text": "response"}]},
                }
                store.write_report(case, model, report)
                path = store.report_path(case, model).resolve()
                self.assertTrue(path.is_relative_to(root))
                self.assertEqual(path.relative_to(root).parts[1], model_directory(model.name))
                stored = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(stored["model"]["name"], model.name)
                response = stored["api_usage"]["requests"][0]["raw_response_path"]
                self.assertEqual((root / response).read_text(encoding="utf-8"), "response")
                self.assertTrue(store.is_done(case, model))
            summary = json.loads(store.flush_summary().read_text(encoding="utf-8"))
            self.assertEqual(set(summary["models"]), set(names))
            for path in root.rglob("*"):
                self.assertTrue(path.resolve().is_relative_to(root))


class ReviewTests(unittest.TestCase):
    def test_shared_comments_preserve_order_and_manifest(self):
        case = make_case(["first", None, "third"])
        self.assertEqual(case.merged_review_text(), "first third")
        self.assertEqual(make_case([" z ", "a", "z", "b"]).merged_review_text(), "z a b")
        self.assertEqual(case.to_json()["review_texts"], ["first", None, "third"])
        self.assertEqual(make_case([None, " ", " third "]).merged_review_text(), "third")

    def test_model_prompts_do_not_reveal_comment_layout(self):
        def prompts(case):
            ctx = PipelineContext(ModelSpec("test", "openai_compat", "test", "UNUSED"))
            flags = input_capabilities(case, with_review=True)
            initial = verifier_prompt(case, ctx, flags)
            result = verifier_result(case, ctx, flags, {
                "assessments": [{"risk_score": 0.1, "reason": "ok"}] * 2,
                "rechecks": ["check crack"],
            })
            self.assertEqual(result.status, "ok")
            ctx.add_result(result)
            followup = verifier_prompt(case, ctx, flags, current_verification=result,
                                       recheck_questions=["check crack"])
            return initial, followup, decider_prompt(case, ctx)

        for reviews, expected in [
            (["crack", "split"], "crack split"),
            (["crack", "crack"], "crack"),
            (["crack", None], "crack"),
            ([None, "crack"], "crack"),
        ]:
            generated = replace(make_case(reviews), label="DeepFake", bucket="DeepFake/G",
                                generator="G")
            with self.subTest(reviews=reviews):
                initial, followup, final = prompts(generated)
                self.assertEqual((initial, followup, final), prompts(make_case([expected, expected])))
                for prompt in (initial, followup):
                    self.assertEqual(json.loads(prompt.split("Inputs:", 1)[1])["review_text"], expected)
                stages = json.loads(final.split("Inputs:", 1)[1])["input_stage_results"]
                self.assertEqual(stages["case"]["review_text"], expected)
                self.assertEqual(stages["case"]["num_images"], 2)

    def test_shared_and_empty_reviews(self):
        self.assertEqual(make_case(["same", "same"]).merged_review_text(), "same")
        self.assertEqual(make_case(["one"]).merged_review_text(), "one")
        self.assertIsNone(make_case([None, " "]).merged_review_text())


if __name__ == "__main__":
    unittest.main()
