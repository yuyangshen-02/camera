# CAMERA

本目录提供 CAMERA 的运行代码。需要 Python 3.10 或以上版本，并配合 **Qwen2-VL-7B-Instruct** backbone 使用。请单独下载基础模型与 checkpoint，并准备兼容的本地输入数据。

This directory provides the CAMERA runtime. Python 3.10 or newer and the **Qwen2-VL-7B-Instruct** backbone are required. Download the backbone and checkpoints separately and provide compatible local input data.

- Backbone / 基础模型：[Qwen/Qwen2-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)
- Checkpoints / 权重：[w90q8j/CAMERA](https://huggingface.co/w90q8j/CAMERA)

## Install / 安装

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[qwen]'
hf download Qwen/Qwen2-VL-7B-Instruct --local-dir models/Qwen2-VL-7B-Instruct
hf download w90q8j/CAMERA --local-dir checkpoints
```

## Run / 运行

修改 `configs/` 中的本地数据、backbone 和输出路径，然后选择对应任务配置。

Update the local data, backbone and output paths in `configs/`, then select the corresponding task configuration.

```bash
camera train --config configs/financial_risk.toml
camera predict --dataset data/financial_risk.json \
  --backbone models/Qwen2-VL-7B-Instruct \
  --checkpoint checkpoints/financial_risk_epoch15.pt \
  --output runs/financial_risk/predictions.json
```

| Configuration / 配置 | Checkpoint / 权重 |
|---|---|
| `financial_risk.toml` | `financial_risk_epoch15.pt` |
| `audit_risk.toml` | `audit_risk_epoch15.pt` |
| `zchina.toml` | `zchina_epoch15.pt` |
| `zdoubleprime.toml` | `zdoubleprime_epoch15.pt` |
