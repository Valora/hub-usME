"""在 data/cases.json 上跑 config.json eval.runs 里的各组配置，逐题判分，结果写入 results/runs/<run>.json。

  python run_eval.py                          # 全部 runs
  python run_eval.py --runs qwen1.5b_tools    # 只跑一组
  python run_eval.py --cases L3-03 L3-06      # 只跑几题（调试用，不覆盖完整结果）
  python run_eval.py --rejudge                # 不重跑模型，用当前 cases.json 和 judge.py 重判已保存的轨迹

本地模型贪心解码，工具全是本地确定性推理，失败用注入制造 → 同一份代码重跑结果一致。
"""

import argparse
import gc
import time
from datetime import datetime

import torch

from agent.llm import build_llm
from agent.react import run_agent
from common import config, environment, read_json, resolve, write_json
from judge import judge
from summarize import summarize
from tools.models import ModelHub
from tools.registry import Registry


def run_one(run, cases, cfg, hub):
    llm = build_llm(cfg, run["backend"], run.get("model"), hub.device)
    registry = Registry(hub)
    records = []
    for case in cases:
        registry.set_injection(case.get("inject"))
        traj = run_agent(case["question"], llm, registry, tools_enabled=run["tools"],
                         max_steps=cfg["agent"]["max_steps"])
        registry.set_injection(None)
        verdict = judge(case, traj)
        records.append({"judgment": verdict, "trajectory": traj})
        mark = "✓" if verdict["pass"] else "✗"
        print(f"  {mark} {case['id']:<6} {len(traj['steps'])} 步 {verdict['seconds']:5.1f}s  "
              + ("；".join(verdict["reasons"]) or "—"), flush=True)
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return records


def rejudge(cfg, suite):
    cases = {c["id"]: c for c in suite["cases"]}
    for run in cfg["eval"]["runs"]:
        path = resolve(f"results/runs/{run['name']}.json")
        if not path.exists():
            continue
        out = read_json(path)
        for rec in out["records"]:
            rec["judgment"] = judge(cases[rec["judgment"]["id"]], rec["trajectory"])
        write_json(path, out)
    summarize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="*")
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--rejudge", action="store_true")
    args = parser.parse_args()

    cfg = config()
    suite = read_json(resolve(cfg["eval"]["cases"]))
    if args.rejudge:
        rejudge(cfg, suite)
        return
    cases = [c for c in suite["cases"] if not args.cases or c["id"] in args.cases]
    runs = [r for r in cfg["eval"]["runs"] if not args.runs or r["name"] in args.runs]
    hub = ModelHub(cfg)
    for run in runs:
        print(f"== {run['name']}（{len(cases)} 题）", flush=True)
        start = time.perf_counter()
        records = run_one(run, cases, cfg, hub)
        out = {"run": run, "created": datetime.now().isoformat(timespec="seconds"),
               "seconds": round(time.perf_counter() - start, 1), "max_steps": cfg["agent"]["max_steps"],
               "environment": environment(), "records": records}
        n_pass = sum(r["judgment"]["pass"] for r in records)
        print(f"   通过 {n_pass}/{len(records)}，用时 {out['seconds']} s", flush=True)
        if args.cases:
            print("   （只跑了部分题，不写结果文件）")
            continue
        write_json(resolve(f"results/runs/{run['name']}.json"), out)
    if not args.cases:
        summarize()


if __name__ == "__main__":
    main()
