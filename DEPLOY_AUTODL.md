# HybriMoE 部署踩坑总结（AutoDL / RTX 4090）

最终可用方案：**conda 隔离环境 `hybrimoe`（Python 3.11）+ flash-attn 预编译 wheel + 固定旧版 llama.cpp**。

适用环境参考：

- AutoDL，数据盘 `/root/autodl-tmp`
- GPU：NVIDIA GeForce RTX 4090
- CUDA：12.1
- 系统：Ubuntu 22.04

---

## 一、推荐最终流程（可直接照做）

### 0. 系统依赖

```bash
apt update && apt install -y git wget gcc g++ cmake ninja-build
```

> 若提示 `ninja-build` 无安装候选，多半是没先 `apt update`。

### 1. 拉取代码与子模块

```bash
cd /root/autodl-tmp
git clone https://github.com/PKU-SEC-Lab/HybriMoE.git
cd HybriMoE
git submodule update --init --recursive
```

确认子模块非空：

```bash
ls third_party/pybind11 third_party/llama.cpp
```

### 关键：回退 llama.cpp（否则编译/链接会挂）

仓库默认 submodule 过新，与 HybriMoE / llamafile 旧 API 不兼容。需钉到 ktransformers 同款提交：

```bash
cd third_party/llama.cpp
git checkout a94e6ff8774b7c9f950d9545baf0ce35e8d1ed2f
cd ../..
```

### 关键：编译 flags 修复

编辑 `ktransformers/ktransformers_ext/CMakeLists.txt`，将：

```cmake
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -ffast-math")
```

改为：

```cmake
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -ffast-math -fno-finite-math-only")
```

否则 ggml 会报错：`pass -fno-finite-math-only to the compiler to fix`。

### 可选：Lite yaml 中 lm_head 必须在 GPU

`ktransformers/optimize/optimize_rules/DeepSeek-V2-Lite-Chat.yaml` 里若 `lm_head` 为：

```yaml
generate_device: "cpu"
generate_op: "KLinearMarlin"
```

会触发 `AssertionError: Marlin quantized linear only supports GPU device`。应改为：

```yaml
generate_device: "cuda"
prefill_device: "cuda"
generate_op: "KLinearMarlin"
prefill_op: "KLinearTorch"
```

### 2. 隔离环境（推荐：Python 3.11）

base 镜像若是 Python 3.12，**没有** torch2.3 对应的官方 flash-attn wheel，源码编译易失败且极慢。用 3.11 隔离环境装预编译包：

```bash
conda create -y -n hybrimoe python=3.11 pip
conda activate hybrimoe

pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121

# 官方 wheel（cu122 + torch2.3 在 cu121 上实测可用；cxx11abi 需与 torch 一致，本环境为 FALSE）
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8+cu122torch2.3cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
```

验证：

```bash
python -c "import torch, flash_attn; from flash_attn import flash_attn_func; print(torch.__version__, flash_attn.__version__, torch.cuda.is_available())"
```

### 3. 编译安装 HybriMoE

```bash
conda activate hybrimoe
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6   # 必须，见下文
export CUDA_PATH=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST="8.9"   # 4090；A100→8.0；可按卡改

pip install 'huggingface-hub>=0.23.2,<1.0' triton ninja packaging einops numpy

cd /root/autodl-tmp/HybriMoE
bash install.sh
```

首次编译可能要十几分钟。成功后应能：

```bash
python -c "import ktransformers, cpuinfer_ext, flash_attn; print('ok')"
```

### 4. 下载模型（ModelScope 更稳）

需要两样：**HF 配置/tokenizer** + **GGUF 权重**。不要下完整大权重。

```bash
mkdir -p /root/autodl-tmp/models
pip install modelscope

python - <<'PY'
from modelscope import snapshot_download
import os
base = '/root/autodl-tmp/models'

snapshot_download(
    'deepseek-ai/DeepSeek-V2-Lite-Chat',
    local_dir=os.path.join(base, 'DeepSeek-V2-Lite-Chat'),
    allow_patterns=['*.json', '*.py', 'tokenizer*', 'LICENSE', 'README.md'],
    ignore_patterns=['*.safetensors', '*.bin', '*.pt', '*.gguf'],
)

snapshot_download(
    'second-state/DeepSeek-V2-Lite-Chat-GGUF',
    local_dir=os.path.join(base, 'DeepSeek-V2-Lite-Chat-GGUF'),
    allow_patterns=['DeepSeek-V2-Lite-Chat-Q4_K_M.gguf', 'config.json', 'configuration.json'],
)
print('done')
PY
```

最终结构：

```text
/root/autodl-tmp/models/
  DeepSeek-V2-Lite-Chat/                 # config、tokenizer、modeling_*.py 等
  DeepSeek-V2-Lite-Chat-GGUF/
    DeepSeek-V2-Lite-Chat-Q4_K_M.gguf    # ~9.7GB
```

> 数据盘约 50G 时够用；勿误下完整 safetensors。

### 5. 运行

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate hybrimoe
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64:$LD_LIBRARY_PATH

cd /root/autodl-tmp/HybriMoE
mkdir -p logs

# A0 基线：有缓存、无预取
python ktransformers/local_chat.py \
  --model_path /root/autodl-tmp/models/DeepSeek-V2-Lite-Chat \
  --gguf_path /root/autodl-tmp/models/DeepSeek-V2-Lite-Chat-GGUF \
  --optimize_config_path ktransformers/optimize/optimize_rules/DeepSeek-V2-Lite-Chat.yaml \
  --cache_size 16 \
  --prefetch_size 0 \
  2>&1 | tee logs/baseline_cache16_pref0.log

# 对照：开预取
python ktransformers/local_chat.py \
  --model_path /root/autodl-tmp/models/DeepSeek-V2-Lite-Chat \
  --gguf_path /root/autodl-tmp/models/DeepSeek-V2-Lite-Chat-GGUF \
  --optimize_config_path ktransformers/optimize/optimize_rules/DeepSeek-V2-Lite-Chat.yaml \
  --cache_size 16 \
  --prefetch_size 4 \
  2>&1 | tee logs/baseline_cache16_pref4.log
```

**参数注意：**

- 实际参数名是 `--optimize_config_path`（README 里的 `--optimize_rule_path` 是错的）
- V2-Lite 用 `DeepSeek-V2-Lite-Chat.yaml`，不要用 README 示例的 `DeepSeek-V2-Chat-gpu.yaml`
- `--gguf_path` 指向含 `.gguf` 的**目录**即可

---

## 二、按阶段踩过的坑

### 1. 系统 / 基础环境

| 问题 | 原因 | 解决 |
|------|------|------|
| `ninja-build` 无安装候选 | 没 `apt update`，源索引空 | 先 `apt update` 再装 |
| 子模块为空导致编译失败 | 未 init submodule | `git submodule update --init --recursive` |

### 2. 编译 HybriMoE / ktransformers

| 问题 | 原因 | 解决 |
|------|------|------|
| ggml `#error ... -fno-finite-math-only` | `CMakeLists.txt` 开了 `-ffast-math` | 追加 `-fno-finite-math-only` |
| 找不到 `llama.cpp/ggml*.h` / `GGML_TASK_TYPE_COMPUTE` | 默认 submodule 太新，API/目录变了 | **checkout `a94e6ff`** |
| `GLIBCXX_3.4.30 not found` | conda 自带旧 `libstdc++`，torch 先加载它 | `export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6` |
| `huggingface-hub==1.x` 与 `transformers==4.43.2` 冲突 | hub 过新 | `pip install 'huggingface-hub>=0.23.2,<1.0'` |
| 缺 `triton` | 依赖未装 | `pip install triton` |

### 3. 运行配置

| 问题 | 原因 | 解决 |
|------|------|------|
| `Marlin quantized linear only supports GPU` | Lite yaml 里 `lm_head` 用了 `cpu` + Marlin | 改为 `generate_device: "cuda"` |
| README 参数名错 | 写的是 `--optimize_rule_path` | 实际是 `--optimize_config_path` |
| 应用错 yaml | README 示例用 `DeepSeek-V2-Chat-gpu.yaml` | Lite 用 `DeepSeek-V2-Lite-Chat.yaml` |

### 4. flash-attn

| 问题 | 原因 | 解决 |
|------|------|------|
| base（Python **3.12**）装不上 | torch2.3 **没有** cp312 官方 wheel；源码编译易失败/极慢 | **新建 py3.11 环境**，装官方 wheel |
| 源码编译失败 / 很慢 | 并行过高、版本过新、无预编译包 | 用 `v2.5.8` + `cu122torch2.3` + `cp311` wheel |
| `NameError: flash_attn_func` | 未安装 flash-attn | 装 wheel；或临时走 SDPA 回退（见 `attention.py`） |
| `flashinfer-python` 最新版 | 依赖 torch≥2.4 的 `custom_op` | 当前 torch2.3 不兼容，不必强装 |

### 5. 模型下载

| 问题 | 原因 | 解决 |
|------|------|------|
| HF / wget 不稳 | 网络 | 用 **ModelScope** |
| 磁盘不够 | 误下完整权重 | 只要 config/tokenizer + Q4 GGUF |

---

## 三、关键版本锁定

| 组件 | 版本 / 提交 |
|------|-------------|
| CUDA | 12.1 |
| GPU arch | 4090 → `TORCH_CUDA_ARCH_LIST=8.9` |
| Python（推荐） | **3.11**（conda `hybrimoe`） |
| torch | 2.3.0+cu121 |
| flash-attn | 2.5.8（官方 wheel，cxx11abiFALSE） |
| llama.cpp submodule | **`a94e6ff8774b7c9f950d9545baf0ce35e8d1ed2f`** |
| transformers | 4.43.2（随项目） |
| huggingface-hub | `<1.0` |

---

## 四、每次启动 checklist

```text
1. conda activate hybrimoe
2. export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
3. export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64:$LD_LIBRARY_PATH
4. cd /root/autodl-tmp/HybriMoE
5. python ktransformers/local_chat.py ... --optimize_config_path .../DeepSeek-V2-Lite-Chat.yaml
```

对照实验：

- 基线：`--cache_size 16 --prefetch_size 0`
- 预取：`--cache_size 16 --prefetch_size 4`

---

## 五、一句话记忆

**不要用 base 的 Python 3.12 硬编 flash-attn；用 py3.11 隔离环境装 wheel；llama.cpp 必须钉死旧提交 `a94e6ff`；每次运行都要 `LD_PRELOAD` 系统 libstdc++；Lite 的 lm_head 必须在 cuda；参数名是 `--optimize_config_path`。**

---

## 六、本机实测参考（短 prompt `hi`）

在修好环境后，`cache_size=16` 单轮结果量级：

| 配置 | prefill | decode |
|------|---------|--------|
| `prefetch_size=0` | ~22 tok/s | ~5.6 tok/s |
| `prefetch_size=4` | ~20 tok/s | ~10.0 tok/s |

日志可落在 `logs/baseline_cache16_pref0.log` / `logs/baseline_cache16_pref4.log`。
更稳的吞吐对比建议换更长 prompt、多跑几轮。
