"""CrossEncoder（交互型）：[CLS] s1 [SEP] s2 [SEP] → 二分类交叉熵。

  python run_crossencoder.py --base macbert
  python run_crossencoder.py --base bert --layers 4     # 课程的 4 层加速配置

主口径与课程一致：argmax（等价于 P(同义) >= 0.5），按验证集 F1(weighted) 选 checkpoint。
LCQMC 训练集正例占 57.8%，而验证/测试集是 50/50，argmax 的切点可能偏向正例，
所以另外报告「验证集上重搜阈值」的结果（写在 extra.val_tuned 里），两者并列。

  python run_crossencoder.py --base bert --rescore      # 不重训：用已存 checkpoint 重新打分

--rescore 保留原结果中的训练历史、选中轮次与训练成本，只重算 val/test 分数与指标
（本次用于把推理改成 fp32 分类头之后，重算五个已训练模型的分数）。
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from common import (ROOT, build_crossencoder, config, count_params, cross_scores, fit, load_split,
                    load_tokenizer, pair_metrics, read_json, save_result, search_threshold,
                    seed_everything, timed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, choices=["bert", "roberta", "macbert", "bge"])
    parser.add_argument("--layers", type=int, default=None, help="只用前 N 层（默认全部层）")
    parser.add_argument("--rescore", action="store_true", help="不训练，用已存 checkpoint 重算分数")
    args = parser.parse_args()
    cfg = config()
    seed_everything(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    method = f"cross_{args.base}" + (f"_l{args.layers}" if args.layers else "")
    print(f"== {method}", flush=True)

    tokenizer = load_tokenizer(args.base)
    model = build_crossencoder(args.base, args.layers).to(device)
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    val_labels = np.array([r["label"] for r in val])
    max_len, eval_bs = cfg["max_length_pair"], cfg["train"]["eval_batch_size"]
    pairs = lambda rows: [(r["sentence1"], r["sentence2"]) for r in rows]

    def evaluate():
        probs = cross_scores(model, tokenizer, pairs(val), device, eval_bs, max_len)
        m = pair_metrics(val_labels, probs, 0.5)
        return m["f1_weighted"], {"val_f1_weighted": round(m["f1_weighted"], 4),
                                  "val_acc": round(m["accuracy"], 4), "val_auc": round(m["auc"], 4)}

    def batch_loss(idx):
        batch = [train[i] for i in idx]
        enc = tokenizer([r["sentence1"] for r in batch], [r["sentence2"] for r in batch], padding=True,
                        truncation=True, max_length=max_len, return_tensors="pt").to(device)
        labels = torch.tensor([r["label"] for r in batch], device=device)
        return F.cross_entropy(model(**enc), labels)

    ckpt = ROOT / "checkpoints" / f"{method}.pt"
    if args.rescore:
        previous = read_json(ROOT / "results" / f"{method}.json")
        fit_out = {"steps": previous["extra"]["loss_curve"], "history": previous["history"],
                   "selected": previous["selected"], **previous["cost"]}
    else:
        fit_out = fit(model, len(train), batch_loss, evaluate, cfg, ckpt, cfg["seed"], head_lr_mult=5.0)
    model.load_state_dict(torch.load(ckpt, map_location=device))

    val_scores = cross_scores(model, tokenizer, pairs(val), device, eval_bs, max_len)
    test_scores, seconds = timed(cross_scores, model, tokenizer, pairs(test), device, eval_bs, max_len)
    tuned, _ = search_threshold(val_scores, val_labels)
    test_labels = [r["label"] for r in test]
    extra = {"loss_curve": fit_out["steps"],
             "val_tuned": {"threshold": tuned,
                           "val": pair_metrics(val_labels, val_scores, tuned),
                           "test": pair_metrics(test_labels, test_scores, tuned)}}
    if args.rescore:
        extra["rescored"] = "fp32 分类头重新打分；训练历史与选中轮次沿用原结果（按 bf16 分类头的验证分数选出）"
    cost = {"train_seconds": fit_out["train_seconds"], "eval_seconds": fit_out["eval_seconds"],
            "test_seconds": round(seconds, 2), "ms_per_pair": seconds * 1000 / len(test),
            "params": count_params(model), "peak_gpu_gib": fit_out["peak_gpu_gib"],
            "total_steps": fit_out["total_steps"]}
    settings = {"base": args.base, "repo_id": cfg["models"][args.base]["repo_id"],
                "layers": model.bert.config.num_hidden_layers, "head_lr_mult": 5.0,
                "train_items": f"{len(train)} 句对"}
    save_result(method, val_scores=val_scores, test_scores=test_scores, threshold=0.5, decision="argmax",
                settings=settings, history=fit_out["history"], selected=fit_out["selected"], cost=cost,
                extra=extra)


if __name__ == "__main__":
    main()
