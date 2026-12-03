"""词面基线（不训练）：字符 Jaccard 与 BM25，阈值同样只在验证集上搜。

BM25 以「字 + 相邻二字」为词项（没有分词器依赖，二字词项保留一点语序），
IDF / 平均长度来自训练集句子；句对打分取两个方向的平均，使分数与句子先后无关。
BM25 类也被 run_retrieval.py 用来做词面召回。
"""

import numpy as np

from common import load_split, save_result, search_threshold, timed


def analyzer(text):
    return list(text) + [text[i:i + 2] for i in range(len(text) - 1)]


class BM25:
    def __init__(self, corpus, k1=1.2, b=0.75):
        from sklearn.feature_extraction.text import CountVectorizer
        self.vectorizer = CountVectorizer(analyzer=analyzer, lowercase=False)
        counts = self.vectorizer.fit_transform(corpus)
        n_docs = counts.shape[0]
        df = np.asarray((counts > 0).sum(0)).ravel()
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        self.avgdl = float(counts.sum(1).mean())
        self.k1, self.b = k1, b

    def docs(self, texts):
        """每个文档的 BM25 词项权重（稀疏矩阵）；查询 · 文档^T 即 BM25 分数。"""
        x = self.vectorizer.transform(texts).tocsr().astype(np.float64)
        lengths = np.asarray(x.sum(1)).ravel()
        rows = np.repeat(np.arange(x.shape[0]), np.diff(x.indptr))
        tf = x.data
        x.data = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * lengths[rows] / self.avgdl))
        x.data *= self.idf[x.indices]
        return x

    def queries(self, texts):
        return self.vectorizer.transform(texts).tocsr().astype(np.float64)

    def pair_scores(self, left, right):
        forward = np.asarray(self.queries(left).multiply(self.docs(right)).sum(1)).ravel()
        backward = np.asarray(self.queries(right).multiply(self.docs(left)).sum(1)).ravel()
        return (forward + backward) / 2


def jaccard(rows):
    return np.array([len(set(r["sentence1"]) & set(r["sentence2"])) / len(set(r["sentence1"]) | set(r["sentence2"]))
                     for r in rows])


def main():
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    val_labels = [r["label"] for r in val]
    corpus = sorted({r["sentence1"] for r in train} | {r["sentence2"] for r in train})
    bm25, fit_seconds = timed(BM25, corpus)
    for method, score_fn in [
        ("lexical_jaccard", jaccard),
        ("lexical_bm25", lambda rows: bm25.pair_scores([r["sentence1"] for r in rows],
                                                       [r["sentence2"] for r in rows])),
    ]:
        val_scores = score_fn(val)
        test_scores, seconds = timed(score_fn, test)
        threshold, _ = search_threshold(val_scores, val_labels)
        cost = {"train_seconds": round(fit_seconds, 2) if method == "lexical_bm25" else 0.0,
                "test_seconds": round(seconds, 3), "ms_per_pair": seconds * 1000 / len(test),
                "params": 0, "peak_gpu_gib": 0.0}
        settings = {"tokens": "字 + 相邻二字", "idf_corpus": f"训练集 {len(corpus)} 个去重句子",
                    "k1": bm25.k1, "b": bm25.b} if method == "lexical_bm25" else {"tokens": "字集合"}
        save_result(method, val_scores=val_scores, test_scores=test_scores, threshold=threshold,
                    decision="val_search", settings=settings, cost=cost)


if __name__ == "__main__":
    main()
