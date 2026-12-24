"""命令行入口。

  python main.py --list                                                # 列出发现的 skill，不需要 key
  python main.py "data/demo_train.jsonl 和 data/demo_test.jsonl 能直接拿去训练吗？"
  python main.py "……" --save runs/demo.json                           # 保存完整轨迹
"""

import argparse
import json
from pathlib import Path

from harness import discover, run
from llm import DeepSeekAPI, FatalAPIError

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="最小的 skill harness（DeepSeek）")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--list", action="store_true", help="只列出发现的 skill")
    parser.add_argument("--save", type=Path, help="把轨迹写入这个 JSON 文件")
    args = parser.parse_args()

    skills = discover(ROOT / "skills")
    if args.list or not args.question:
        for s in skills.values():
            print(f"{s.name}\n  描述：{s.description}\n  附带：{'、'.join(s.files())}")
        return
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    llm = DeepSeekAPI(cfg["llm"])
    try:
        traj = run(args.question, llm, skills, max_steps=cfg["max_steps"],
                   timeout=cfg["script_timeout_seconds"], max_chars=cfg["max_output_chars"])
    except FatalAPIError as e:
        raise SystemExit(f"DeepSeek API 调用失败（检查 key、余额和模型名）：{e}") from None
    print("\n" + traj["final_answer"])
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(traj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\n轨迹已保存到 {args.save}")


if __name__ == "__main__":
    main()
