# 企业风险实验目录：2024 输入，2025 标签

2026-10-09 更新：当前 8:2、无验证集、Wikipedia 正文及筛后全部图片的探索实验准备方式见 [EXPERIMENT_80_20.md](EXPERIMENT_80_20.md)。以下早期接口统计和历史训练说明保留作旧配置参考。

部署工作目录示例：`/path/to/corporate-risk-2024-2025`。代码、数据和模型在此工作目录下按下面的结构组织。

当前目标使用连续的 2025 ZChina 评分，已经接入 5169 家有分数的公司。先用候选数据运行小规模 pilot，检查训练、验证、测试、模型保存和重新加载；正式历史实验仍单独运行。

本轮接口测试：43 项测试通过。此前显存检查中，Qwen2-VL-7B 实际前向及反向通过，适配器梯度存在且全部有限。40 家公司、9 张图片的普通配置峰值预留显存 25.0 GiB；440 家公司、38 张图片的高连接度配置峰值预留显存 48.5 GiB，后者使用每图 64 视觉 tokens 并保留全部邻居。单张 A800 80GB 可承载这两组检查配置；正式新闻加入后仍需按最终证据预算复核。

当前统一公司名册有 5680 家；主接口候选有 22110 条财务证据、726 张补充图片、34212 条关系。2025 ZChina 已导入并逐行复算。记忆中的文本来源已找到，属于 Wikipedia 百科正文；当前正文未恢复为 2024 版本。财务历史版本、关系披露日期及图片相关性仍留待后续审核，本轮先运行 pilot。检查详情保存在 `reports/zchina_regression_import.json`、`reports/pilot_latest.json` 和 `logs/tests_regression.log`。

`code/smga` 是可编辑的模型和数据接口，`code/commons-crawler` 保存现有爬虫源码副本；`.venv` 是独立运行环境；`models` 保存模型；`data/raw` 归集原始来源；`data/normalized` 保存统一的公司、证据、关系和标签记录；`data/prepared` 对接模型；`reports` 和 `logs` 保存检查结果。已有大型图片目录和 Qwen2.5 权重通过符号链接归集，没有移动或删除原始文件。财务和关系压缩包已解压，中文文件名已恢复。爬虫的私密配置未复制，旧爬虫没有被重新启动。

主模型为 Qwen2-VL-7B-Instruct，固定 2024 原始发布提交 `f330ecbd3b9fe4a541a2e253d81f219cb16a725e`。已有 Qwen2.5-VL-7B 是辅助来源，不用于主实验。


## 从 GitHub 部署

本目录提供工作目录的配置和脚本模板。先把仓库放到 `WORKSPACE/code/smga`，再把本目录的 `configs`、`scripts` 复制到 `WORKSPACE`；不要直接在仓库的 `deployment/scripts` 下运行脚本。

```bash
TASK_ROOT=/path/to/corporate-risk-2024-2025
mkdir -p "$TASK_ROOT/code" "$TASK_ROOT/configs" "$TASK_ROOT/scripts" "$TASK_ROOT/reports" "$TASK_ROOT/logs"
git clone https://github.com/yuyangshen-02/selective_gnn_lora_risk_prediction.git "$TASK_ROOT/code/smga"
python3 -m venv "$TASK_ROOT/.venv"
"$TASK_ROOT/.venv/bin/python" -m pip install -e "$TASK_ROOT/code/smga[qwen,data]"
cp "$TASK_ROOT/code/smga/deployment/configs/"*.toml "$TASK_ROOT/configs/"
cp "$TASK_ROOT/code/smga/deployment/scripts/"*.sh "$TASK_ROOT/scripts/"
```

按下文的来源布局接入自己的原始数据，将固定版本的 Qwen2-VL-7B-Instruct 放到 `WORKSPACE/models/Qwen2-VL-7B-Instruct`。历史输入和风险标签核实完成后再启动正式训练。仓库包含源码、配置、脚本和格式说明；部署机器的原始数据、模型权重、日志及来源清单单独保存。

## 命令

```bash
cd /path/to/corporate-risk-2024-2025
bash scripts/prepare.sh
bash scripts/experiment.sh validate --dataset interface
bash scripts/experiment.sh smoke --dataset interface
bash scripts/experiment.sh pilot
# 正式实验使用经过筛查的严格数据
bash scripts/experiment.sh train
```

`validate` 检查真实数据到 processor 的格式与 token 位置；`smoke` 用实际公司及完整 1 跳邻居执行前向、标量梯度探测，报告显存。探测不训练风险标签、不保存训练后的模型，也不报告预测效果。`pilot` 可直接使用候选数据：每个既有 split 选 2 家公司，保留完整一跳邻居，运行 1 epoch、1 次优化器更新，并检查冻结主干、有限梯度、参数实际变化和 checkpoint 重载预测一致。pilot 将现有百科正文及爬虫图注/图片加入独立快照，保留实际采集日期，因此仅用于流程检查。它使用每图 64 个视觉 tokens，输出保存在 `runs/pilot-zchina-时间戳/`。正式 `train` 使用严格历史输入。

`configs/experiment.toml` 控制图宽度、插入层、处理预算和训练参数。默认 BF16、关闭显式证据时间特征、目标批量 1、梯度累积 8、1 跳关系图、单次插入第 14 层、图片 64–256 视觉 tokens、每公司 2048 tokens 上限。关系邻居不随机裁剪，超预算会显示具体数量并停止。

`configs/experiment_dense.toml` 是另一个显存检查配置：保留全部邻居和已选图片，把图片上限降低为 64 视觉 tokens，并允许最多 131072 个填充 tokens。它用于评估高连接度公司的资源需求；图片分辨率不同，后续正式实验需要固定使用的预算。调用时追加 `--config configs/experiment_dense.toml`。

## 图片筛查 API

`configs/image_screen.toml` 单独配置云端筛查模型，默认固定为 `qwen3.7-flash-2026-07-15`。把 `base_url` 改为密钥所属工作空间的 OpenAI 兼容地址。密钥从 `DASHSCOPE_API_KEY` 环境变量读取，或从工作目录下 `.secrets/qwen_api.json` 的 `api_key` 字段读取；凭据文件权限须为 `600`，目录权限建议为 `700`，该目录已被 Git 忽略。配置模板不含密钥。

```bash
cd /path/to/corporate-risk-2024-2025
# 第一次运行：冻结清单并筛 100 条（80 Commons、20 Wikipedia）
bash scripts/image_screen.sh pilot --run-dir reports/image_screen/20261008-v1
# 查看 pilot_review.html 和 pilot_contact_sheets/，由研究者审核
# 由研究者检查 pilot 后，自行决定是否启动完整候选清单
bash scripts/image_screen.sh screen --run-dir reports/image_screen/20261008-v1
# 全量完成后，导出独立筛后数据集
bash scripts/image_screen.sh export --run-dir reports/image_screen/20261008-v1
```

筛查提示只包含公司名称和图片，不传来源元数据、风险标签、2025 评分、split 或既有相关性判断。没有事件上下文时 `event_relation` 固定为 `not_provided`，不自动生成图文配对。图片先记录原文件 SHA-256 并检查能否解码；同一公司的相同文件哈希只调用一次。

筛查结果逐条追加到 `reports/image_screen/<run>/results.jsonl`，保存模型、提示词及图像哈希、token 用量、响应和四类状态。完全匹配模型、提示词、输入图片和参数的已完成结果可以断点复用；错误项可重新尝试，原图发生变化时记录错误并跳过该条请求。默认 4 个并发、每秒最多 2 个新请求，单图最多尝试 3 次；对本次运行按官方单价累计估算，达到 10 元上限后暂停发出新请求。`pilot` 只运行 100 条并生成图片检查页，结束后等待研究者检查；完整清单须由研究者之后手动启动。筛后 JSON 单独写入 `data/prepared/image_screened/`，保留所有公司和目标划分，不更改历史验证，也不纳入 Wikipedia。`strict` 导出只使用原本已验证且筛选通过的图片；API 判断不会把来源历史标记提升为已验证。图片筛选使用云端推理，不加载本地 Qwen 主模型或 GPU。

## 数据口径

- 公司 ID 固定为字符串 `000001.SZ` / `600519.SH` / `920xxx.BJ`。旧 `A000001`、裸代码和唯一明确的公司名映射保留在元数据；模糊或同名主体不自动合并。公司名仅用于来源解析，不作为 VLM 的财务风险特征。
- 财务输入限报告期在 2024 且在 2024 内披露。每家公司每张主表或指标表选最新的符合条件报告，固定 44 个字段，金额保持元、原比例保持百分数点，缺失是 `null` 并配布尔掩码。归一化仍由训练公司记录拟合。
- 2024 年报若 2025 才披露则不输入。原东财包说明历史值经过追溯调整，因此仅按 NOTICE_DATE 筛选不能证明数值是原披露版本。未核实值留在候选层。
- 原 Excel 保留 2024 年竞争/供应记录、2024 年末投资快照。供应边方向为供应商到客户，投资边为投资者到被投资公司；竞争阈值 0.3，同年度重复边合并并保留全部来源行。模型加载器再生成独立类型的逆向边。
- Excel 的观察年份/统计截止日不等于公开日期，没有披露时间的边先作为候选。
- Wikipedia 是百科条目，不是独立新闻。现有 2024 年目录按照修订年或图片上传年分组，但正文是最新版本。最新正文和最新图注不进入历史模型输入；程序要求对应 oldid 的正文文件。
- 默认主实验不纳入 Wikipedia，仍保留该来源的格式适配和规范记录供论文预分析或辅助实验使用。需要辅助实验时用 `bash scripts/prepare.sh --include-wikipedia`；其正文和图片始终单独标明来源，不计入独立新闻。
- Commons 描述和图注先作为元数据；不被当作新闻。独立补充图片不制造新闻配对，关键词检索到的公司关联仍需相关性审核。
- `historical_verified=true` 的新闻配对仍需相同公司、可核实 event、依据、权重和双方证据均已入选。只靠同公司或同年份不能配对。
- 未配对的图文证据也保留 `event_id`，同一事件的证据不会仅因为缺少配对行而被当作对比学习负样本。

## 两个准备数据文件

`dataset_strict.json` 只纳入有历史验证的证据和关系。`dataset_interface.json` 用于实际文件格式测试，允许日期合格但版本/语义未核实的候选财务或图片。候选关系的年末代理时间只存在于 interface 文件，原始规范表仍保留 `available_at=null`。interface 文件写明 `training_allowed=false`，正式训练入口拒绝它。

## 连续评分接口

将现有评分明细放在 `data/labels/zchina_scores_2025.csv`，然后运行：

```bash
.venv/bin/python -m smga.targets --root "$PWD" --scores data/labels/zchina_scores_2025.csv
```

评分来源共 5263 家公司，其中 5169 家有连续分数、94 家缺计算字段；统一图中另有 417 家不在评分目标名册内。缺分数的公司保留为无监督邻居，不填为零。已有分数按排序分层固定划分为训练 3100、验证 1030、测试 1039 家。

导入器验证报告期为 2025-12-31，检查公司 ID、重复行，并按原始金额复算公式。净利润使用合并口径 NETPROFIT，平均总资产为 2024/2025 年末总资产均值，留存收益为盈余公积加未分配利润。2025 财务金额只参与目标计算，模型证据仍使用输入数据自己的字段。

模型配置使用 `prediction_task="regression"`、`num_classes=1`，公司记录使用浮点 `target_value`；负数和 -1 都是合法评分，只有 `null`/NaN 表示未知。训练损失为仅用训练公司统计标准化的 MSE 加图文对齐损失。验证按原始 ZChina 单位的 RMSE 选择 checkpoint；测试报告 MAE、RMSE、R²，并将反标准化预测写入 CSV。checkpoint 同时保存财务和目标归一化统计。

`prepare` 检测到评分 CSV 时会自动再次导入，旧 ST/*ST/违约分类文件不参与这一评分任务。未提供评分 CSV 时保留原分类兼容接口。

## 补充历史审核与新闻

可核实的来源在 `data/labels/input_reviews.jsonl` 中按记录 ID 追加：

```json
{"record_id":"规范记录ID","historical_verified":true,"available_at":"2024-06-01T00:00:00+08:00","source_url":"https://历史版本证据地址"}
```

严格版本接受该审核并保留原记录与审核证据。日期和版本都要验证，不能仅修改标志绕过历史截止。

独立新闻规范记录放在 `data/raw/news/evidence.jsonl`，每行至少包含 `evidence_id`、`company_id`、`modality="text"`、`source_kind`、`source_id`、`text`、`available_at`、`historical_verified` 和来源版本证明。新闻图片也可按同样证据结构接入。对应配对放在 `data/raw/news/pairs.jsonl`，使用 `left_evidence_id`、`right_evidence_id`、`weight`、`event_id`、`justification`、`historical_verified`。

Wikipedia 历史正文的读取路径为 `data/normalized/wikipedia_historical/<page_id>/rev_<year_end_revid>.txt`，同目录保存 `.source.json` 版本证明。必须来自该 revision，不能复制当前正文来冒充历史版本。补取命令为：

```bash
.venv/bin/python -m smga.recover_wikipedia --root "$PWD"
# 有代理时追加 --proxy http://127.0.0.1:代理端口
```

程序按 revision ID 批量取回官方原始 wikitext，不展开当前模板，保存正文哈希、版本日期和 API 响应。恢复后重新执行 prepare。只有文件引用和原图注在确切历史正文的同一行中同时出现，才构造图注到图片的有依据配对，其 event ID 标记该历史来源中的图片出现。

`input_reviews.jsonl` 的财务审核可提供 `replacement_financial_values`（按 44 个字段的固定顺序）以替换为原披露版本的数值。股票上市日期缺失的公司仍需在原始名册中补充可核实日期后重建；不会自动以当前存续状态决定历史纳入。
