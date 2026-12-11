"""命令行入口：问一个问题，实时打印每一步工具调用。

  python main.py "123456 乘以 789 等于多少？"
  python main.py "这条评论是好评吗：房间很干净，前台也热情" --model qwen0.5b
  python main.py "两句话是一个意思吗：信用卡怎么申请 / 怎样办理信用卡" --backend api
  python main.py "根号 2 乘以圆周率是多少" --no-tools      # 对照：不给工具
  python main.py "..." --save results/demo.json             # 保存完整轨迹
"""

import argparse

from agent.llm import build_llm
from agent.react import run_agent
from common import config, write_json
from tools.models import ModelHub
from tools.registry import Registry


def show(event):
    if event["type"] == "step":
        s = event["step"]
        if s["thought"]:
            print(f"  思考：{s['thought']}")
        flag = "✓" if s["ok"] else f"✗ {s['error_type']}"
        target = s["tool"] or "（格式错误）"
        args = s["args"] if s["args"] is not None else s["raw_args"]
        print(f"[{s['step']}] {target} {args}  {flag}  {s['latency_ms']} ms")
        for line in s["observation"].splitlines():
            print("    │ " + line)
    else:
        t = event["trajectory"]
        print("\n最终回答：" + t["final_answer"])
        print(f"\n（{len(t['steps'])} 次工具调用，{t['llm_calls']} 次模型调用，"
              f"tokens {t['tokens']['prompt']}+{t['tokens']['completion']}，耗时 {t['total_ms'] / 1000:.1f} s"
              + ("，步数用尽后强制收尾" if t["forced_summary"] else "") + "）")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--backend", choices=["local", "api"], default="local")
    parser.add_argument("--model", help="本地模型名，见 config.json llm.local_models")
    parser.add_argument("--no-tools", action="store_true")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--save", help="把轨迹写入这个 JSON 文件")
    args = parser.parse_args()

    cfg = config()
    hub = ModelHub(cfg)
    llm = build_llm(cfg, args.backend, args.model, hub.device)
    print(f"模型：{llm.name}　工具：{'关闭' if args.no_tools else '开启'}\n问题：{args.question}\n")
    traj = run_agent(args.question, llm, Registry(hub), tools_enabled=not args.no_tools,
                     max_steps=args.max_steps or cfg["agent"]["max_steps"], emit=show)
    if args.save:
        write_json(args.save, traj)


if __name__ == "__main__":
    main()
