# Week11：做一个 skill，用 harness 加载使用

- **skill**：[dataset-check](skills/dataset-check/SKILL.md)，训练前给文本数据集做体检。前几周每次作业都要先确认数据里没有重复、冲突和泄漏，适合固定成一个 skill。
- **harness**：[harness.py](harness.py)，自己写的最小 skill 运行环境，模型用 DeepSeek API，只用 Python 标准库。
- skill 按通用的 `SKILL.md` 格式写，所以**同一份 skill 不改动也能被 Claude Code 加载**，两边都实际跑过。

## 1. Skill

```
skills/dataset-check/
├── SKILL.md                    # 名字、描述（什么时候用）、操作步骤、回答格式
├── scripts/check_dataset.py    # 统计由脚本完成，不让模型自己数
└── references/fix-guide.md     # 每类问题怎么修，查出问题时才读
```

脚本检查 7 类问题：坏行、空文本、缺标签、同一文本标签冲突、重复、类别不均衡、文件之间的泄漏。支持 jsonl / csv、单句 / 句子对，只读不写。

分工：数数交给脚本（结果确定），判断和建议交给模型（按 SKILL.md 的规则）。

## 2. Harness

```
skills/*/SKILL.md ──启动时只读 name + description──→ 系统提示
                                                      │
用户问题 ──→ DeepSeek ──load_skill──────→ SKILL.md 正文进入上下文
               ▲      ──run_skill_script→ 运行脚本，只有输出进入上下文
               │      ──read_skill_file─→ 参考文件进入上下文
               └────────── tool 消息 ◀────┘        …… → 最终回答
```

- **渐进式加载**：没用到的内容不占上下文。测试里逐轮检查了模型收到的消息，正文、脚本输出、参考文件都是被请求之后才出现。
- **与具体 skill 无关**：harness 里没有 `dataset-check` 的字样，往 `skills/` 放一个新目录就能用。
- **限制**：要先加载 skill 才能用它的文件；只能访问该 skill 自己目录里的文件，只能运行 `scripts/` 下的 `.py`；脚本不经过 shell，有超时，环境变量里去掉了 API key。
- 工具失败不会中断循环，会把原因和下一步写给模型看（沿用 week09 的做法）。循环和 [llm.py](llm.py) 来自 week10。

## 3. 运行结果

`data/demo_*.jsonl` 是自己编的 29 行酒店评论，埋了上面 7 类问题，所以知道标准答案。

| 问题 | Harness | 工具调用 | 结果 |
|---|---|---|---|
| demo 数据能直接训练吗？ | 自己写的 + DeepSeek | 加载 → 跑脚本 → 读修复指南 | 7 类问题和行号全对，结论「修复后再训练」（[轨迹](runs/deepseek_demo.json)） |
| week06 的数据有没有问题？ | 自己写的 + DeepSeek | 加载 → 跑脚本 | 没有问题，按说明跳过了修复指南（[轨迹](runs/deepseek_week06.json)） |
| 什么是过拟合？ | 自己写的 + DeepSeek | 无 | 直接回答，没有误触发（[轨迹](runs/deepseek_no_skill.json)） |
| demo 数据能直接训练吗？ | Claude Code | 加载 → 跑脚本 → 读修复指南 → 读两个数据文件 | 7 类问题和行号全对，结论相同（[轨迹](runs/claude_code_demo.json)） |

**换 harness 发现的问题**：SKILL.md 里的命令最初写成 `scripts/check_dataset.py …`，没有写 `python3`。Claude Code 照着把它当可执行文件运行，权限检查没通过，任务没完成。补上 `python3` 后重跑通过。自己的 harness 有专门的脚本工具，只用它测是发现不了的。

局限：每个问题只跑了一次，没有做多次重复的触发率评测；脚本只比对完全相同的文本，查不出近似重复和标错的标签。

## 4. 运行

```bash
cd week11
python3 -m unittest -v test_core.py       # 10 项离线测试，不需要 key
python3 main.py --list                    # 列出发现的 skill，不需要 key

echo "DEEPSEEK_API_KEY=sk-..." > .env     # .env 已加入 .gitignore
python3 main.py "data/demo_train.jsonl 和 data/demo_test.jsonl 能直接拿去训练吗？"

# 用 Claude Code 加载同一份 skill
claude --plugin-dir . -p "data/demo_train.jsonl 和 data/demo_test.jsonl 能直接拿去训练吗？" \
  --allowedTools "Skill" "Read" "Bash(python3:*)"
```
