import unittest
from medical_insight_service.evaluation import expected_numeric_mentions, score_evaluation

class NumericMentionTests(unittest.TestCase):
    def setUp(self):
        self.case = {"id": "test", "expected_facts": {"data.value": 1234, "data.delta": -0.149852,
                     "data.anomaly_level": 3, "data.flag": True, "row_count": 42}}
    def test_incomplete_generic_answer(self):
        self.assertEqual(expected_numeric_mentions(self.case, "검증된 답변입니다.")["mentioned_count"], 0)
    def test_signed_rounded_and_grouped_numbers(self):
        self.assertEqual(expected_numeric_mentions(self.case, "1,234건, 변화 -0.15, Level 3")["missing_paths"], [])
    def test_wrong_sign_and_integer(self):
        self.assertEqual(expected_numeric_mentions(self.case, "1235건, 변화 0.15, Level 3")["missing_paths"],
                         ["data.value", "data.delta"])
    def test_date_is_not_result(self):
        self.assertIn("data.anomaly_level", expected_numeric_mentions(self.case, "2024년 3월")["missing_paths"])
    def test_missing_and_legacy_records_are_not_reported_as_zero(self):
        self.assertIsNone(score_evaluation([self.case], [{"case_id": "test"}])["numeric_mention_coverage"])
    def test_metric_separate_from_historical_proxy(self):
        r = {"case_id": "test", "outcome": "correct",
             "numeric_mention_coverage": expected_numeric_mentions(self.case, "Level 3")}
        result = score_evaluation([self.case], [r])
        self.assertEqual(result["answer_accuracy"], 1)
        self.assertAlmostEqual(result["numeric_mention_coverage"], 1/3)
