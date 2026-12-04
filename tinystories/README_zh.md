# TinyStories：故事模型可以多小？运行指南

这套代码在 nanoGPT 的基础上改写，所有文件都在这个文件夹里，不需要另外 clone nanoGPT。

## 文件一览

| 文件 | 作用 |
|---|---|
| `data/tinystories/prepare.py` | 下载 TinyStories V2，训练 4096 词表的 BPE tokenizer，写出 `train.bin` / `val.bin` / `meta.json`（含 val 的 token 数和字节数） |
| `model.py` | GPT 模型（和 nanoGPT 的一样，略有精简） |
| `train.py` | 训练脚本，按**训练时间**停止（默认 30 分钟），学习率按时间做 cosine 衰减，记录 val loss 随时间和 token 数的变化 |
| `configs/*.py` | `smoke`（5 分钟测试）、`m1` / `m5` / `m20` / `m90` 四个大小、可选的 `m20_wide` / `m20_deep` |
| `eval_bpb.py` | 在完整 val 集上算 loss，并换算成 bits per byte |
| `compare_llama2c.py` | 把 llama2.c 的模型（260K、15M、42M、110M）在**同一份** val 文本上算 bits per byte，用来对比 |
| `generate.py` | 每个模型用相同的 10 个开头 × 5 次采样 = 50 个故事 |
| `judge.py` | 盲评：打乱所有故事、隐藏模型名，用 Claude 当评委或人工打分，算 95% bootstrap 置信区间 |
| `report.py` | 画 loss 曲线图、生成结果表和故事样例 |
| `run_all.sh` | 一次跑完四个大小的训练 + 评估 + 生成 + 报告 |

## 模型大小

所有模型共用同一个 tokenizer（4096 词表）、上下文 512、每步 65,536 个 token、30 分钟训练时间。

| 配置 | 层数 × 宽度 | 参数量（learned numbers） | 不含 embedding |
|---|---|---|---|
| m1 | 6 × 96 | 1.11M | 0.66M |
| m5 | 5 × 256 | 5.11M | 3.93M |
| m20 | 10 × 384 | 19.47M | 17.70M |
| m90 | 12 × 768 | 88.49M | 84.95M |
| m20_wide（选做） | 4 × 576 | 18.58M | 15.93M |
| m20_deep（选做） | 18 × 288 | 19.2M | 17.9M |

**为什么不用 GPT-2 的 tokenizer：** GPT-2 词表有 50257 个 token，光 embedding 就要 50257 × 宽度个参数（宽度 64 时就有 3.2M），根本做不出 1M 的模型。TinyStories 用词很简单，4096 个 token 足够。因为最后用 bits per byte 比较，换 tokenizer 不影响和 llama2.c 的对比。

## 第 0 步：在 GPU 服务器上打开终端

1. 浏览器打开老师给的带 `?token=` 的链接（Jupyter）。
2. 左上角 **Upload** 上传 `tinystories.zip`。
3. 右上角 **New → Terminal**（JupyterLab 是 File → New → Terminal）。
4. 在终端里：

```bash
unzip tinystories.zip && cd tinystories
nvidia-smi                       # 确认看到 A100
pip install -r requirements.txt  # torch 一般已经装好
```

（用 VS Code 也可以：装 Jupyter 扩展 → 打开 notebook → Select Kernel → Existing Jupyter Server → 粘贴完整链接。但跑长时间训练还是建议用网页里的 Terminal + tmux。）

## 第 1 步：准备数据（约 10–20 分钟）

```bash
tmux new -s ts                       # 开一个 tmux，浏览器关了也不会断
python data/tinystories/prepare.py
```

会下载约 2.2 GB 文本，需要大约 6 GB 内存。结束时会打印 `meta.json`，里面的 `val_tokens_per_byte` 大概在 0.25 左右。
如果下载慢或连不上 Hugging Face：`export HF_ENDPOINT=https://hf-mirror.com` 后再运行。

**tmux 常用操作：** `Ctrl+b` 然后按 `d` 退出（程序继续跑）；`tmux attach -t ts` 回来；`Ctrl+b` 然后按 `[` 可以上下翻页，按 `q` 退出翻页。

## 第 2 步：5 分钟冒烟测试

```bash
python train.py configs/smoke.py
python eval_bpb.py out/smoke
python generate.py out/smoke --samples_per_prompt 2
head -n 2 out/smoke/stories.jsonl
```

检查：loss 在往下走、`eval_bpb.py` 打出一个 bits per byte 数字、故事是能读的英文（5 分钟的小模型写得差很正常）。
第一步会因为 `torch.compile` 慢 1 分钟左右，这段时间不计入训练预算。

## 第 3 步：训练四个大小（约 2.2 小时）

```bash
tmux attach -t ts      # 或 tmux new -s ts
./run_all.sh
```

脚本依次训练 m1 → m5 → m20 → m90，每个 30 分钟，然后自动做完整 val 评估、生成故事、出图表。
中途断了重新运行 `./run_all.sh`，已经训练完的会跳过。
想看进度：`tail -f logs/m20.txt`。

如果 m90 显存不够（报 out of memory），把 `configs/m90.py` 里改成 `batch_size, grad_accum = 32, 4`（每步 token 数不变）。

选做（约 1 小时）：`./run_wide_deep.sh`，和 m20 一起比较“宽而浅 vs 窄而深”。

## 第 4 步：和 llama2.c 对比

```bash
python compare_llama2c.py
```

会下载 llama2.c 的 4 个模型，在我们同一份 val 文本上算 bits per byte，结果写到 `results/llama2c_bpb.json`，`report.py` 会自动加到结果表里。

## 第 5 步：盲评打分

```bash
python judge.py prepare out/m1 out/m5 out/m20 out/m90   # 加上 out/m20_wide out/m20_deep 如果做了选做
```

这会把所有故事打乱、换成匿名编号（`judge/blind.jsonl`），对应关系存在 `judge/key.json`（人工打分前不要打开）。

**方法 A：Claude 当评委**（需要 Anthropic API key）

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python judge.py llm --limit 5      # 先试 5 个
python judge.py llm                # 全部（200–300 个故事，大约几美元）
python judge.py summarize
```

默认评委是 `claude-opus-5-5`，评分提示仿照 TinyStories 论文：给出故事开头和 `***` 后的续写，打 grammar / consistency / creativity（1–10）以及是否连贯（是/否）。中途出错重新运行同一条命令，只补没打分的。

**方法 B：人工盲评**
打开 `judge/human_sheet.csv`（Excel 或 Google Sheets），填 grammar / consistency / creativity（1–10）和 coherent（1/0），另存为 `judge/human_sheet_filled.csv`，然后：

```bash
python judge.py human --csv judge/human_sheet_filled.csv
python judge.py summarize --scores judge/human_scores.jsonl
```

两种都做的话，结果表会各列一组分数。

## 第 6 步：出最终结果

```bash
python report.py out/m1 out/m5 out/m20 out/m90      # 加上选做的 run
```

`results/` 里会有：
- `loss_curves.png`：所有模型的 val loss，左图横轴是训练时间，右图横轴是 token 数
- `results.md`：参数量、步数、token 数、val loss、bits per byte、评分（带 95% 置信区间），以及 llama2.c 的对比
- `stories.md`：每个模型对同一个开头写的两个故事（换开头用 `--story_prompt 3`）

最后用这些回答题目的问题：**从多大开始故事变得连贯？** 看 `coherent` 那一列（被评为连贯的比例）和 consistency 分数在哪个大小跳上去，再配合 `stories.md` 里的例子说明。

## 一些细节（写报告时可能用到）

- **bits per byte** = 每 token 的 loss（nats）× 每字节 token 数 ÷ ln 2。字节数 = 每个故事的 UTF-8 字节数 + 每个故事 1 个字节（`<|endoftext|>` 代表的分隔符）。llama2.c 那边用同样的算法（BOS 当分隔符）。
- **完整 val 评估**用重叠窗口：窗口 512，步长 256，每个 token 只算一次，并且至少有 256 个 token 的上文。训练过程中记录的 val loss 只用 50 个固定 batch，所以会和最终值略有差别。
- **时间预算**只算训练步的时间，不含 eval 和第一步的编译，这样所有模型的条件一样。学习率先 warmup 200 步，然后按“已用时间 / 30 分钟”做 cosine 衰减到 1/10。
- 小模型 30 分钟里可能把训练集过不止一遍（数据随机采样），大模型一般不到一遍。报告里可以写上 `tokens` 和训练集 token 数（在 `meta.json` 里）的比值。
- 置信区间是对故事做 bootstrap（10,000 次重采样）。同一个开头的 5 个故事之间有相关性，区间可能略偏窄，可以在报告里提一句。
