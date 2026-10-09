# 2024 输入、2025 ZChina：代码准备与检查计划

## 固定设置

- 现有 2024 财务及关系候选、2024 页面/图片索引作为输入，预测 2025 年末连续 ZChina 分数。只在目标层读取 2025 金额；评分按已有公式复算校验。
- 有评分公司按分数排序分层，种子 17，训练 80%、测试 20%，不单设验证集；总训练人数取四舍五入的 80%。缺分数的公司作为无监督图邻居。
- Wikipedia 正文作为文本来源，同条目正文和内嵌图片作为页面级配对，来源名称保留。历史版本、财务原始披露版本及关系披露时间检查按研究者决定暂缓；本轮属于探索实验，不能描述为已核验的历史回测。
- 使用现有 Qwen2-VL-7B-Instruct；冻结骨干，固定训练 30 轮、学习率 1e-4、训练种子 17。无早停，使用最终轮 checkpoint，不根据测试结果选模型。
- 故障恢复另存 `latest_training_state.pt`：首次参数更新、每 50 次更新及每轮末原子写入参数、优化器、已完成位置、当前随机顺序和随机数状态；恢复时核对完整数据与训练设置，不用于选择评估模型。

## 数据与接口

1. 从筛后接口复用 2024 财务、公司及关系；从冻结筛选清单取全部通过图片，重新核对图片哈希。按公司和内容去重，不设每公司图片数量上限。
2. 接入 2024 页面索引正文，并接入通过的 2024 页面配图所引用的父页面。原始正文完整保留；模型文本固定取前 1,000 字符，记录截取长度和原文哈希。
3. 筛选后仍有图文引用的记录构建页面级正文—图片配对。空图注允许页面级配对；不将公司补充图片自动配正文，也不把页面对应声明为已验证新闻事件。
4. 保留文本真实修订时间。超出 2024 窗口的最新百科正文单独声明时间例外，仅供探索模式；财务和图片仍检查原有输入时间窗口。原始接口和严格历史文件不覆盖。
5. 新文件写到 `data/prepared/exploratory_2024_2025/`。`smga.experiment` 负责生成；`smga.server --dataset-file` 明确指定输入。探索训练还需 `--experiment-mode exploratory`，原严格训练校验继续保留。
6. 每张图片固定 64 个视觉 token；单公司序列预算 8,192、批次预算 131,072。按长度分组，每组最多 8,192 个补齐 token：冻结骨干先编码到第 14 层，在完整邻域统一执行图适配器，再逐组继续原生上层解码。全部图片、关系和配对保留，图消息传递不拆成独立小图。预算不足时明确报错。

## 检查与验收

- 检查 8:2 全局人数、划分复现、公司不重叠、缺评分保留；目标数值及非划分公司信息一致。
- 测试空验证集训练运行完固定轮数，无验证/测试参与选模型；财务和目标归一化只拟合训练公司；保存和加载最终 checkpoint。
- 检查通过图片的哈希、同公司重复与跨公司图片、配对引用和公司一致性；版本时间例外只允许最新百科正文，拒绝未来财务或严格模式的例外。
- 跑现有及新增测试、全数据加载检查、代表性长文本/多图处理器检查，再跑 1 轮 pilot。Pilot 使用合并数据本身，保留原训练/测试归属和完整邻居，不额外注入未筛选图片。
- 验证三模态、图文对齐、有限梯度、骨干冻结、参数更新和 checkpoint 重载预测一致，记录显存。检查结束后停止；正式 30 轮全量训练另行启动。
- 对比分组和普通计算的预测、图状态及训练梯度；检查最高连接度公司保留完整邻域且能完成 GPU 前向、反向。

## 2026-10-09 实际检查结果

- 5,680 家公司全部保留：4,135 家训练、1,034 家测试、511 家缺评分作为图邻居；验证集为 0。
- 输入为 22,110 条财务、673 条百科正文、698 张通过图片（661 Commons、37 Wikipedia）、25 组页面图文配对、34,212 条原始关系记录。
- 56 项测试通过，包含原生 Qwen 因果注意力、RoPE、分组预测与梯度一致性，以及 BF16 配对权重精度检查。
- 1 轮 pilot 通过，43 个训练张量更新，骨干冻结，重载预测差异 0；峰值分配显存 18.4 GiB。
- 全部公司序列预算检查通过：最长单公司 2,709 tokens；最大邻域 440 家公司，分组后 53,588 tokens（普通补齐为 556,600），GPU 前向/反向通过，峰值分配显存 22.1 GiB。
- 服务器报告：`reports/pilot_latest.json`、`reports/smoke_strict_exploratory_80_20.json`、`reports/exploratory_all_company_budgets.json`、`reports/tests_exploratory_80_20.log`；其中 smoke 文件名的 strict 是旧命名，报告内实际数据模式为 exploratory。
- 历史版本检查仍按约定暂缓；正式全量训练未启动。

上述为首次启动前的验收记录。首次全量训练于 2026-10-09 21:41（北京时间）因多图分组顺序错误中断，没有中途存档。随后修复图片占位与网格顺序，增加包含实际视觉塔的多图预测/梯度一致性测试，以及中断后逐位一致的断点续训测试；保留失败运行的快照和日志。

修复后的 61 项测试通过，包含 CUDA 优化器与随机数状态恢复；原失败目标 `300518.SZ` 的旧输入能复现原报错，修复后 GPU 前向和反向通过。

## 服务器操作

在项目根目录，已安装本项目的 `.venv` 环境中执行：

```bash
.venv/bin/python -m smga.experiment --root "$PWD"
.venv/bin/python -m smga.server validate --root "$PWD" \
  --dataset-file data/prepared/exploratory_2024_2025/dataset_exploratory.json \
  --config configs/exploratory_80_20.toml
.venv/bin/python -m smga.server pilot --root "$PWD" \
  --dataset-file data/prepared/exploratory_2024_2025/dataset_exploratory.json \
  --config configs/exploratory_80_20.toml
```

准备完成后，未来的探索全量训练入口为（本轮不执行）：

```bash
.venv/bin/python -m smga.server train --root "$PWD" \
  --dataset-file data/prepared/exploratory_2024_2025/dataset_exploratory.json \
  --config configs/exploratory_80_20.toml --experiment-mode exploratory
```

需要恢复已启动的固定 30 轮训练时，使用该次运行保存的数据快照（数据、划分和训练设置必须一致）：

```bash
.venv/bin/python -m smga.server train --root "$PWD" \
  --dataset-file runs/exploratory-zchina-80-20/dataset_snapshot.json \
  --config configs/exploratory_80_20.toml --experiment-mode exploratory \
  --resume runs/exploratory-zchina-80-20/latest_training_state.pt
```
