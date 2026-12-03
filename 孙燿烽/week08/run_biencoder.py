"""BiEncoder（表示型）：零样本向量 / 四种损失微调。

  python run_biencoder.py --base bge --zero-shot           # 不训练，直接用基模向量
  python run_biencoder.py --base macbert --loss cosine     # 课程默认 CosineEmbeddingLoss
  python run_biencoder.py --base bert --loss cosent        # 损失对照（triplet / cosent / infonce）
  python run_biencoder.py --base bert --loss cosine --layers 4   # 课程的 4 层加速配置

两句各自独立编码（共享权重），相似度 = 归一化向量的点积；阈值只在验证集上搜索。
cosine / cosent 直接吃 (s1, s2, label) 句对；triplet / infonce 吃离线构造的 (anchor, pos, neg)
三元组：anchor/pos 来自正例句对，neg 优先取 anchor 自己在负例句对里的搭档（LCQMC 的负例
大多字面相近，是天然的难负例），没有就从训练集句池随机抽。
"""

import argparse
import random
from collections import defaultdict

import numpy as np
import torch

from common import (ROOT, bi_scores, build_biencoder, config, cosent_loss, cosine_loss, count_params,
                    fit, infonce_loss, load_split, load_tokenizer, save_result, search_threshold,
                    seed_everything, timed, triplet_loss)


def build_triplets(train, seed):
    own_neg = defaultdict(list)
    for r in train:
        if r["label"] == 0:
            own_neg[r["sentence1"]].append(r["sentence2"])
            own_neg[r["sentence2"]].append(r["sentence1"])
    pool = sorted({r["sentence1"] for r in train} | {r["sentence2"] for r in train})
    rng = random.Random(seed)
    triplets, n_own = [], 0
    for r in train:
        if r["label"] != 1:
            continue
        a, p = r["sentence1"], r["sentence2"]
        candidates = [x for x in own_neg.get(a, []) if x != p]
        if candidates:
            n = rng.choice(candidates)
            n_own += 1
        else:
            n = rng.choice(pool)
            while n in (a, p):
                n = rng.choice(pool)
        triplets.append((a, p, n))
    return triplets, n_own


def method_key(args):
    if args.zero_shot:
        return f"bi_zs_{args.base}"
    return f"bi_{args.loss}_{args.base}" + (f"_l{args.layers}" if args.layers else "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, choices=["bert", "roberta", "macbert", "bge"])
    parser.add_argument("--loss", default="cosine", choices=["cosine", "triplet", "cosent", "infonce"])
    parser.add_argument("--layers", type=int, default=None, help="只用前 N 层（默认全部层）")
    parser.add_argument("--zero-shot", action="store_true")
    args = parser.parse_args()
    cfg = config()
    seed_everything(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    method = method_key(args)
    print(f"== {method}", flush=True)

    tokenizer = load_tokenizer(args.base)
    model = build_biencoder(args.base, args.layers).to(device)
    val, test = load_split("val"), load_split("test")
    val_labels = [r["label"] for r in val]
    max_len = cfg["max_length_single"]
    settings = {"base": args.base, "repo_id": cfg["models"][args.base]["repo_id"],
                "pool": cfg["models"][args.base]["pool"], "layers": model.bert.config.num_hidden_layers,
                "loss": None if args.zero_shot else args.loss, "zero_shot": args.zero_shot}

    def evaluate():
        scores = bi_scores(model, tokenizer, val, device, cfg)
        thr, f1w = search_threshold(scores, val_labels)
        return f1w, {"val_f1_weighted": round(f1w, 4), "val_threshold": round(thr, 4)}

    fit_out = {"history": [], "steps": [], "selected": None, "train_seconds": 0.0, "eval_seconds": 0.0,
               "peak_gpu_gib": 0.0}
    if not args.zero_shot:
        train = load_split("train")
        loss_cfg = cfg["losses"]
        if args.loss in ("cosine", "cosent"):
            items = train
            settings["train_items"] = f"{len(train)} 句对"
        else:
            items, n_own = build_triplets(train, cfg["seed"])
            settings["train_items"] = f"{len(items)} 三元组（{n_own} 个用 anchor 自身的负例搭档）"
        print(f"  train items: {settings['train_items']}", flush=True)

        def batch_loss(idx):
            batch = [items[i] for i in idx]
            if args.loss in ("cosine", "cosent"):
                texts = [r["sentence1"] for r in batch] + [r["sentence2"] for r in batch]
            else:
                texts = [t[0] for t in batch] + [t[1] for t in batch] + [t[2] for t in batch]
            enc = tokenizer(texts, padding=True, truncation=True, max_length=max_len,
                            return_tensors="pt").to(device)
            emb = model(**enc)
            bsz = len(batch)
            if args.loss in ("cosine", "cosent"):
                cos = (emb[:bsz] * emb[bsz:]).sum(-1)
                labels = torch.tensor([r["label"] for r in batch], device=device)
                if args.loss == "cosine":
                    return cosine_loss(cos, labels, loss_cfg["cosine_margin"])
                return cosent_loss(cos, labels, loss_cfg["cosent_scale"])
            a, p, n = emb[:bsz], emb[bsz:2 * bsz], emb[2 * bsz:]
            if args.loss == "triplet":
                return triplet_loss(a, p, n, loss_cfg["triplet_margin"])
            return infonce_loss(a, p, n, loss_cfg["infonce_scale"], pos_texts=[t[1] for t in batch])

        ckpt = ROOT / "checkpoints" / f"{method}.pt"
        fit_out = fit(model, len(items), batch_loss, evaluate, cfg, ckpt, cfg["seed"])
        model.load_state_dict(torch.load(ckpt, map_location=device))

    val_scores = bi_scores(model, tokenizer, val, device, cfg)
    threshold, _ = search_threshold(val_scores, val_labels)
    test_scores, seconds = timed(bi_scores, model, tokenizer, test, device, cfg)
    n_sent = len({r["sentence1"] for r in test} | {r["sentence2"] for r in test})
    cost = {"train_seconds": fit_out["train_seconds"], "eval_seconds": fit_out["eval_seconds"],
            "test_seconds": round(seconds, 2), "ms_per_pair": seconds * 1000 / len(test),
            "test_unique_sentences": n_sent, "sentences_per_second": n_sent / seconds,
            "params": count_params(model), "peak_gpu_gib": fit_out["peak_gpu_gib"],
            "total_steps": fit_out.get("total_steps"), "embedding_dim": model.bert.config.hidden_size}
    save_result(method, val_scores=val_scores, test_scores=test_scores, threshold=threshold,
                decision="val_search", settings=settings, history=fit_out["history"],
                selected=fit_out["selected"], cost=cost, extra={"loss_curve": fit_out["steps"]})


if __name__ == "__main__":
    main()
