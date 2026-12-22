import unittest
import re
import tempfile
from pathlib import Path
import numpy as np
from analyze import normalize_document, analyze, pair_rankings, vectorize


class AnalysisTests(unittest.TestCase):
    def test_normalization(self):
        tokenizer = lambda text: re.findall(r"\w+|[^\w\s]", text)
        result = normalize_document("The NATIONS must unite!", tokenizer,
                                    {"the", "must"}, lambda token: token.rstrip("s"))
        self.assertEqual(result, "nation unite")

    def test_vectorization(self):
        counts, _, weights, _ = vectorize(["national union liberty", "liberty and freedom"])
        self.assertEqual(counts.shape[0], 2)
        self.assertEqual(weights.shape[0], 2)

    def test_pair_rankings(self):
        matrix = np.array([[1, .8, .2], [.8, 1, .3], [.2, .3, 1]])
        self.assertEqual(pair_rankings(["A", "B", "C"], matrix)[0], ("A", "B", .8))

    def test_workflow(self):
        records = [("1900-Alpha", "union liberty nation"), ("1904-Beta", "money trade economy"),
                   ("1908-Gamma", "union liberty people")]
        with tempfile.TemporaryDirectory() as tmp:
            summary = analyze(records, [text for _, text in records], Path(tmp))
            self.assertEqual(summary["documents"], 3)
            self.assertEqual(summary["ward_merges"], 2)
            self.assertEqual(summary["cosine_pairs"], 3)
            self.assertTrue((Path(tmp) / "similarity_heatmap.png").is_file())


if __name__ == "__main__":
    unittest.main()
