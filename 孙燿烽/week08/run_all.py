"""按顺序复现全部实验：下载 → 数据准备 → 零样本/词面基线 → 训练 → 检索与精排 → 汇总 → 测试。

--skip-existing 按「results/<method>.json 已存在」跳过整个方法（不是 epoch 级断点续训）。
每个方法的完整屏幕输出写到 <method>.log（被 .gitignore 忽略）。
"""

import argparse
import subprocess
import sys

from common import ROOT

ZERO_SHOT = [(f"bi_zs_{b}", ["run_biencoder.py", "--base", b, "--zero-shot"])
             for b in ["bert", "roberta", "macbert", "bge"]]
LEXICAL = [("lexical_bm25", ["run_lexical.py"])]
# 先跑基模对照（每个基模一对 Bi / Cross），再跑课程的 4 层配置，最后是损失对照
TRAINING = []
for b in ["bge", "bert", "macbert", "roberta"]:
    TRAINING += [(f"bi_cosine_{b}", ["run_biencoder.py", "--base", b, "--loss", "cosine"]),
                 (f"cross_{b}", ["run_crossencoder.py", "--base", b])]
TRAINING += [("bi_cosine_bert_l4", ["run_biencoder.py", "--base", "bert", "--loss", "cosine", "--layers", "4"]),
             ("cross_bert_l4", ["run_crossencoder.py", "--base", "bert", "--layers", "4"])]
TRAINING += [(f"bi_{loss}_bert", ["run_biencoder.py", "--base", "bert", "--loss", loss])
             for loss in ["cosent", "infonce", "triplet"]]
# bge 是已经做过对比学习的向量模型：用绝对目标的 CosineEmbeddingLoss 微调后反而低于零样本，
# 所以在 bge 上补做两种相对/排序型损失（每个约 3 分钟），看问题出在「微调」还是出在「损失」
TRAINING += [(f"bi_{loss}_bge", ["run_biencoder.py", "--base", "bge", "--loss", loss])
             for loss in ["cosent", "infonce"]]


def run(command, log_name=None):
    print("$", " ".join(command), flush=True)
    if log_name is None:
        subprocess.run([sys.executable, *command], cwd=ROOT, check=True)
        return
    with (ROOT / f"{log_name}.log").open("w", encoding="utf-8") as log:
        subprocess.run([sys.executable, *command], cwd=ROOT, check=True, stdout=log,
                       stderr=subprocess.STDOUT)
    tail = (ROOT / f"{log_name}.log").read_text(encoding="utf-8").strip().splitlines()
    print("  " + (tail[-1] if tail else ""), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="不下载，要求本地资源已就绪")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--train-only", action="store_true", help="只跑零样本/词面/训练，不做检索与汇总")
    args = parser.parse_args()
    if not args.offline:
        run(["download_assets.py"])
    if not (ROOT / "data" / "train.jsonl").exists():
        run(["prepare_data.py"])
    for method, command in ZERO_SHOT + LEXICAL + TRAINING:
        if args.skip_existing and (ROOT / "results" / f"{method}.json").exists():
            print("skip", method, flush=True)
            continue
        run(command, method)
    if args.train_only:
        return
    run(["run_retrieval.py"], "retrieval")
    run(["analyze_rerank.py"], "rerank_cases")
    run(["summarize.py"])
    run(["-m", "unittest", "-v", "test_core.py"])


if __name__ == "__main__":
    main()
