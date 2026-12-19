"""命令行入口：问一个问题，实时打印每一步搜索 / 读网页。

  python main.py "DeepSeek 最新发布的模型是什么？"         # 单个问题
  python main.py                                            # 交互模式，可以连续追问
  python main.py "今天杭州天气怎么样" --no-tools            # 对照：不让它联网
  python main.py "..." --save runs/demo.json -v             # 保存完整轨迹；-v 打印工具返回全文
"""

import argparse
import json
from pathlib import Path

from agent import run_agent
from llm import DeepSeekAPI, FatalAPIError
from tools import Registry
from web import strip_controls

ROOT = Path(__file__).resolve().parent


def make_printer(verbose):
    def show(event):
        if event["type"] != "step":
            return
        s = event["step"]
        if s["thought"]:
            print(f"  思考：{strip_controls(s['thought'])}")
        flag = "✓" if s["ok"] and not s["error_type"] else ("∅ 无结果" if s["ok"] else f"✗ {s['error_type']}")
        args = s["args"] if s["args"] is not None else s["raw_args"]
        print(f"[{s['step']}] {s['tool']} {json.dumps(args, ensure_ascii=False)}  {flag}  {s['latency_ms']:.0f} ms")
        lines = strip_controls(s["observation"]).splitlines()
        shown = lines if verbose else lines[:6]
        for line in shown:
            print("    │ " + (line if verbose or len(line) <= 120 else line[:120] + "…"))
        if len(shown) < len(lines):
            print(f"    │ …（共 {len(lines)} 行，-v 查看全文）")
    return show


def summary(traj):
    return (f"（{len(traj['steps'])} 次工具调用，{traj['llm_calls']} 次模型调用，"
            f"tokens {traj['tokens']['prompt']}+{traj['tokens']['completion']}，耗时 {traj['total_ms'] / 1000:.1f} s"
            + ("，步数用尽后强制收尾" if traj["forced_summary"] else "") + "）")


def main():
    parser = argparse.ArgumentParser(description="能联网搜索的 Agent（DeepSeek + 必应搜索）")
    parser.add_argument("question", nargs="?", help="不填则进入交互模式")
    parser.add_argument("--no-tools", action="store_true", help="不给工具，作对照")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--save", help="把轨迹写入这个 JSON 文件")
    parser.add_argument("-v", "--verbose", action="store_true", help="打印工具返回的全文")
    args = parser.parse_args()

    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    llm = DeepSeekAPI(cfg["llm"])
    registry = Registry(cfg)
    max_steps = args.max_steps or cfg["agent"]["max_steps"]
    show = make_printer(args.verbose)
    print(f"模型：{llm.name}　联网：{'关闭' if args.no_tools else '开启'}")

    def ask(question, history):
        traj = run_agent(question, llm, registry, history=history, tools_enabled=not args.no_tools,
                         max_steps=max_steps, emit=show)
        print("\n" + strip_controls(traj["final_answer"]) + "\n\n" + summary(traj))
        return traj

    try:
        if args.question:
            print(f"问题：{args.question}\n")
            trajs = [ask(args.question, None)]
        else:
            print("交互模式：输入问题回车提问，可以接着追问；输入空行或 Ctrl-D 退出。\n")
            trajs, history = [], []
            while True:
                try:
                    question = input("你：").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not question:
                    break
                traj = ask(question, history)
                trajs.append(traj)
                # 多轮只保留问答本身，不带上一轮的工具结果，避免上下文无限变长
                history += [{"role": "user", "content": question},
                            {"role": "assistant", "content": traj["final_answer"]}]
                history = history[-12:]
                print()
    except FatalAPIError as e:
        raise SystemExit(f"DeepSeek API 调用失败（检查 key、余额和 config.json 里的模型名）：{e}") from None

    if args.save and trajs:
        path = Path(args.save)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(trajs[0] if len(trajs) == 1 else trajs, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        print(f"轨迹已保存到 {path}")


if __name__ == "__main__":
    main()
