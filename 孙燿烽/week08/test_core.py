"""核心口径与实现的自检：python -m unittest -v test_core.py"""

import itertools
import math
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from common import (ROOT, cosent_loss, cosine_loss, infonce_loss, load_split, pair_metrics, read_json,
                    search_threshold)


class ThresholdTest(unittest.TestCase):
    def test_exact_search_matches_brute_force(self):
        """精确切点搜索 = 暴力枚举所有可实现切点的最优 weighted F1（含同分、全正、全负）。"""
        from sklearn.metrics import f1_score
        rng = np.random.default_rng(0)
        for trial in range(30):
            n = int(rng.integers(5, 60))
            labels = rng.integers(0, 2, n)
            scores = np.round(rng.normal(size=n) + labels * rng.uniform(0, 2), 1)  # 故意制造同分
            thr, f1 = search_threshold(scores, labels)
            candidates = list(np.unique(scores)) + [scores.max() + 1]
            brute = max(f1_score(labels, (scores >= t).astype(int), average="weighted", zero_division=0)
                        for t in candidates)
            got = f1_score(labels, (scores >= thr).astype(int), average="weighted", zero_division=0)
            self.assertAlmostEqual(f1, brute, places=10)
            self.assertAlmostEqual(got, brute, places=10)

    def test_metrics_report_three_f1_views(self):
        m = pair_metrics([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], 0.5)
        self.assertEqual(m["accuracy"], 0.5)
        self.assertAlmostEqual(m["f1_pos"], 0.5)
        self.assertAlmostEqual(m["f1_weighted"], 0.5)
        self.assertEqual(m["auc"], 0.75)


class LossTest(unittest.TestCase):
    def test_cosent_matches_definition(self):
        torch.manual_seed(0)
        cos = torch.rand(7) * 2 - 1
        labels = torch.tensor([1, 0, 1, 1, 0, 0, 1])
        scale = 20.0
        terms = [math.exp(scale * (cos[j] - cos[i]).item())
                 for i, j in itertools.product(range(7), range(7)) if labels[i] == 1 and labels[j] == 0]
        self.assertAlmostEqual(cosent_loss(cos, labels, scale).item(), math.log(1 + sum(terms)), places=4)

    def test_cosent_all_one_class_is_zero(self):
        cos = torch.tensor([0.3, 0.9, -0.2])
        self.assertAlmostEqual(cosent_loss(cos, torch.tensor([1, 1, 1]), 20.0).item(), 0.0, places=6)

    def test_cosine_loss_matches_torch(self):
        torch.manual_seed(1)
        a, b = F.normalize(torch.randn(8, 16), dim=-1), F.normalize(torch.randn(8, 16), dim=-1)
        labels = torch.tensor([1, 0, 1, 0, 0, 1, 1, 0])
        expected = F.cosine_embedding_loss(a, b, labels.float() * 2 - 1, margin=0.3)
        self.assertAlmostEqual(cosine_loss((a * b).sum(-1), labels, 0.3).item(), expected.item(), places=5)

    def test_infonce_masks_duplicate_positives(self):
        """batch 内同一句 positive 出现两次时，另一份不能被当作负例。"""
        torch.manual_seed(2)
        a, p, n = (F.normalize(torch.randn(3, 8), dim=-1) for _ in range(3))
        p[2] = p[0]
        texts = ["x", "y", "x"]
        loss = infonce_loss(a, p, n, 20.0, pos_texts=texts)
        logits = 20.0 * a @ torch.cat([p, n]).T
        logits[0, 2] = float("-inf")
        logits[2, 0] = float("-inf")
        self.assertAlmostEqual(loss.item(), F.cross_entropy(logits, torch.arange(3)).item(), places=5)


class RetrievalTest(unittest.TestCase):
    def test_rank_and_metrics(self):
        from run_retrieval import first_relevant_rank, retrieval_metrics
        self.assertEqual(first_relevant_rank([5, 3, 9], {9, 3}), 2)
        self.assertEqual(first_relevant_rank([5, 3, 9], {7}), 0)
        m = retrieval_metrics([1, 2, 0, 11], ks=[1, 10])
        self.assertAlmostEqual(m["hit@1"], 0.25)
        self.assertAlmostEqual(m["hit@10"], 0.5)
        self.assertAlmostEqual(m["mrr@10"], (1 + 0.5) / 4)   # 名次 11 超出 @10，记 0

    def test_task_excludes_nothing_relevant_and_is_symmetric(self):
        from run_retrieval import build_task
        rows = [{"sentence1": "a", "sentence2": "b", "label": 1},
                {"sentence1": "a", "sentence2": "c", "label": 0},
                {"sentence1": "c", "sentence2": "d", "label": 1}]
        task = build_task(rows)
        self.assertEqual(task["queries"], ["a", "c"])
        corpus = task["corpus"]
        self.assertEqual([{corpus[i] for i in rel} for rel in task["relevant"]], [{"b"}, {"d"}])

    def test_bm25_pair_score_is_order_free(self):
        from run_lexical import BM25
        bm25 = BM25(["花呗怎么还款", "借呗额度怎么提高", "今天天气不错"])
        a = bm25.pair_scores(["花呗怎么还款"], ["花呗如何还钱"])
        b = bm25.pair_scores(["花呗如何还钱"], ["花呗怎么还款"])
        self.assertAlmostEqual(float(a[0]), float(b[0]))


class DataTest(unittest.TestCase):
    def test_splits_have_no_pair_leakage(self):
        key = lambda r: tuple(sorted((r["sentence1"], r["sentence2"])))
        train = {key(r) for r in load_split("train")}
        for name in ("val", "test"):
            self.assertEqual(len(train & {key(r) for r in load_split(name)}), 0, name)

    def test_manifest_matches_files(self):
        from common import file_sha256
        manifest = read_json(ROOT / "data" / "manifest.json")
        for name, digest in manifest["files_sha256"].items():
            self.assertEqual(file_sha256(ROOT / "data" / name), digest, name)

    def test_cross_scores_are_not_quantized(self):
        """CrossEncoder 分数用 fp32 分类头算出：测试集概率几乎两两不同（bf16 logits 时只有 27% 不同）。"""
        for path in sorted((ROOT / "results").glob("cross_*.json")):
            scores = read_json(path)["test_scores"]
            self.assertGreater(len(set(scores)) / len(scores), 0.9, path.name)

    def test_official_eval_splits_untouched(self):
        manifest = read_json(ROOT / "data" / "manifest.json")
        self.assertEqual(manifest["splits"]["val"]["pairs"], 8802)
        self.assertEqual(manifest["splits"]["test"]["pairs"], 12500)


if __name__ == "__main__":
    unittest.main()
