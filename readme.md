# **基于 LLaMA-Factory 与 DeepSpeed 对多模态大模型（Qwen2-VL）进行高效微调**

我们的项目核心架构是基于 DeepSpeed 的数据并行训练。虽然 DeepSpeed 用 ZeRO 技术把模型切碎了放在各张卡上以节省显存，但本质上我们依然是多卡同时处理不同的数据样本，以此来加速训练过程。

## 项目背景 (Background)

**大模型时代的挑战**：当前 AI 领域最火的是大语言模型（LLM）和多模态大模型（LMM，如 GPT-4V, Qwen-VL）。这些模型虽然强大，但参数量巨大（从 7B 到 70B 甚至更大）。

**显存墙 (Memory Wall)**：在训练或微调这些模型时，单张 GPU 的显存往往不够用（OOM - Out of Memory）。

**计算瓶颈**：即使显存够，巨大的计算量导致训练时间极长。

**我们的切入点**：研究**底层系统如何支撑大模型的训练**。利用 **LLaMA-Factory** 这一集成框架，结合 **DeepSpeed** 分布式加速引擎，探究在有限的硬件资源下，如何通过系统优化策略（如并行计算、显存优化、量化技术）来提升训练效率。

### LLaMA-Factory

LLaMA-Factory 是一个基于 PyTorch 和 HuggingFace 的**高层封装框架**。在没有它之前，微调一个模型需要手写几百行 Python 代码来处理数据加载、模型初始化、梯度更新、保存断点等繁琐流程。LLaMA-Factory 把这些都标准化了，你只需要修改 YAML 配置文件即可。

在我们的项目中，LLaMA-Factory 扮演**“总指挥”**的角色。

- **启动入口**： 在 `run.sh` 中，`llamafactory-cli train config/qwen2vl_lora.yaml` 这一行就是启动命令。我们不需要写 `python train.py`，而是直接调用这个 CLI 工具。
- **定义任务规格**： 通过 `config/qwen2vl_lora.yaml` 文件，我们告诉了 LLaMA-Factory 以下关键信息：
  - **模型**：`model_name_or_path: Qwen/Qwen2-VL-2B-Instruct`（我们要训练 Qwen2-VL）。
  - **数据**：`dataset: dummy_demo`（我们用注册好的 dummy 数据）。
  - **方法**：`finetuning_type: lora`（我们不全量微调，而是用省资源的 LoRA 方法）。
  - **精度**：`bf16: true`（使用半精度训练以加速）。

后续做实验改参数（比如改 Batch Size, Learning Rate），基本只需要动 LLaMA-Factory 的 YAML 文件。

### DeepSpeed

DeepSpeed 是微软开发的深度学习优化库。它的核心是 **ZeRO (Zero Redundancy Optimizer)** 技术。 在普通的数据并行训练中，每张显卡都要存一份**完整**的模型参数、梯度和优化器状态。这非常浪费显存！DeepSpeed ZeRO 通过把这些数据**切分（Shard）** 到不同的显卡上，让显存占用大幅降低。

DeepSpeed 扮演**“底层加速器”**的角色，主要负责**显存管理和通信**。

- **启用配置**： 虽然在 `qwen2vl_lora.yaml` 里可以指定 DeepSpeed 配置文件，但在实际运行时，LLaMA-Factory 会通过环境变量或参数调用 DeepSpeed。 `config/ds_z2_config.json` 就是它的说明书。
- **核心利用点：ZeRO Stage 2**： 在 `ds_z2_config.json` 中，设置了 `"stage": 2`。这意味着：
  - **不切分**：模型参数（Weights）。
  - **切分**：梯度（Gradients）和优化器状态（Optimizer States）。
  - **效果**：这使得单张显卡的显存压力大大减轻。加 DeepSpeed，可以让 Batch Size 开的更大。
- **混合精度训练**： 配置文件中 `"bf16": { "enabled": "auto" }` 让 DeepSpeed 自动管理 BF16 格式的数据计算，在保持精度的同时减少了一半的显存占用和通信带宽。

当在终端运行 `bash run.sh` 时，整个系统是这样流转的：

1. **用户指令**：下达命令，LLaMA-Factory 接管。
2. **配置解析**：LLaMA-Factory 读取 `qwen2vl_lora.yaml`，知道要用 Qwen 模型和 COCO 数据。
3. **环境初始化**：LLaMA-Factory 发现需要分布式训练（因为你在 `run.sh` 里设置了 `CUDA_VISIBLE_DEVICES=0,1,2,3` 多卡环境），于是它会召唤 **DeepSpeed**。
4. **模型包裹**：DeepSpeed 接管 PyTorch 的模型对象，根据 `ds_z2_config.json` 的指示，把优化器状态打散，分配给 4 张显卡。
5. **训练循环**：
   - LLaMA-Factory 负责把数据喂进去。
   - DeepSpeed 负责在后台进行高效的梯度计算和参数更新（ZeRO 技术在此时疯狂运作，卡之间频繁通信交换数据）。
6. **结果产出**：训练完成后，LLaMA-Factory 将新的权重（LoRA 权重）保存到 `saves/` 目录下。



##  项目意义

**分布式计算**：通过多卡训练，研究数据并行（Data Parallelism）和模型分片（Sharding）的效率。

**系统性能调优**：探究 Batch Size、梯度累积、混合精度训练（BF16）对系统吞吐量（Throughput）的影响。

**软硬件协同**：理解 GPU 显存、计算单元（Tensor Cores）与 CPU 内存、PCIe 带宽之间的交互与瓶颈。

**工程实践**：掌握当前工业界最主流的大模型微调工具链（DeepSpeed + LoRA + FlashAttention）。

## pipeline

将项目拆解为数据流：

1. **数据层 (Data Layer)**：
   - 使用 **COCO 2017** 数据集（图像+文本描述）。
   - `prepare_coco2017_dataset.py` 负责把原始数据转换成模型能看懂的“对话格式”（User: 给你张图，描述一下; Assistant: 这是一只猫...）。
2. **系统层 (System Layer - 核心)**：
   - **LLaMA-Factory**：负责组织训练循环。
   - **DeepSpeed**：它负责把模型参数切分到不同的显卡上（ZeRO技术），管理显存，做梯度更新。
   - **LoRA**：我们不训练整个大模型（太贵），只训练模型旁边附加的一小部分参数（低秩矩阵），大大降低显存需求。
3. **硬件层 (Hardware Layer)**：
   - 利用服务器上的多张 GPU（如 4x 4090 或 A800）进行并行计算。
4. **观测指标 (Metrics)**：
   - 我们**不关注**模型是不是变聪明了（Loss下降即可）。
   - 我们**只关注**系统指标：**Samples/s (吞吐量)**、**GPU Memory (显存占用)**、**Training Time (训练耗时)**。

## 实验基准设置

- **模型**：Qwen2-VL-2B-Instruct (20亿参数，多模态)。
- **微调方式**：LoRA (只微调部分参数)。
- **并行策略**：DeepSpeed ZeRO Stage 2 (切分优化器状态和梯度，模型参数不切分)。
- **精度**：BF16 (半精度，比FP32快且省显存)。
- **负载**：Per Device Batch Size = 1, Gradient Accumulation = 8。

基于这个 Baseline 进行修改，控制变量，画出图表。





## 流程

文件目录：

```
project_root/
├── env_setup.sh          # 一键安装环境脚本
├── dataset/
│   ├── dataset_info.json # LLaMA-Factory 的数据注册文件
│   ├── dummy/            # 极小数据集
│   │   ├── dummy.json
│   │   └── test_image.jpg
│   └── standard_coco/    # 跑实验需要的训练数据集
│   │   ├── standard.json
│   │   └── images
│   └── prepare_coco2017_dataset.py/   #用于生成训练数据集的Python文件，支持自动下载并解压文件夹，然后将数据处理成可供训练的格式
├── config/
│   ├── ds_z2_config.json # DeepSpeed 配置文件
│   └── qwen2vl_lora.yaml # 训练参数配置文件
└── run.sh                # 一键运行脚本
```



配置环境-->利用dummy跑run.sh把全流程跑通-->构建自己所需的训练数据集-->修改ds_z2_config.json和qwen2vl_lora.yaml这俩配置文件，改成自己选题所需的配置-->跑实验画图

由于咱们是跑训练过程中的吞吐量、延迟、通信等等，因此不太需要管模型的性能指标（准确率、BELU这种），只需要看到loss是一个下降的过程就可以



### 配置环境

直接运行env_setup.sh 脚本即可，注意如果卡不是4090的话，CUDA版本需要相应的更改，pytorch那里的版本需要改成适合自己卡的

```bash
# 运行安装脚本
bash env_setup.sh

# 激活环境
conda activate qwen_finetune
```

### 模型下载

qwen2vl_lora.yaml

```yaml
### 模型参数
model_name_or_path: Qwen/Qwen2-VL-2B-Instruct  # 刚开始用2B跑通，后面换7B
trust_remote_code: true

### 方法
stage: sft
do_train: true
finetuning_type: lora
lora_target: all

### 数据集 (对应 dataset_info.json 里的 key)
dataset: dummy_demo
dataset_dir: ./dataset  # 指向整理的数据集目录
template: qwen2_vl
cutoff_len: 1024
max_samples: 1000
overwrite_cache: true
preprocessing_num_workers: 16

### 输出
output_dir: saves/qwen2vl_lora/standard_coco
logging_steps: 1
save_steps: 100
plot_loss: true
overwrite_output_dir: true

### 训练参数 
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 1.0e-4
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
ddp_timeout: 180000000

### 硬件加速 
# deepspeed: config/ds_z2_config.json  # 默认不开启，由命令行参数传入
# flash_attn: fa2
```

model_name_or_path里，用的是2B的模型，计划是先用2B跑通，之后换7B，也可以直接用7B跑，运行run.sh之后默认用hugging face下载模型，我在run.sh中加入了

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

改用国内的hg镜像源，下载速度还算快

也可以自己提前下好模型，然后更改model_name_or_path到自己下载的模型的路径位置

### 数据集

在dataset文件夹中使用以下命令运行，可以在服务器后台运行代码：

```bash
nohup python prepare_dataset.py > prepare.log 2>&1 &
```

会自动下载COCO2017数据集的train文件夹压缩文件，之后会自动解压，然后根据LLaMA-Factory的数据集命名格式进行处理，生成json文件，默认是生成5K条（自己可以调整生成数据的大小，COCO总数据集应该是有118K）

下载完成之后，需要在dataset/dataset_info.json中注册，参考格式如下：

```json
"standard_demo": {
    "file_name": "standard/standard.json",
    "formatting": "sharegpt",
    "columns": {
      "messages": "conversations",
      "images": "images"
    },
    "tags": {
      "role_tag": "from",
      "content_tag": "value",
      "user_tag": "user",
      "assistant_tag": "assistant"
    }
  }
```

### 进行训练

根据自己的任务内容，调整qwen2vl_lora.yaml文件

运行run.sh文件

```bash
bash run.sh
```



## 任务分工

大家根据以下提供的八个参考方向中，每人挑选一个，也就是总计6个方向，每人负责各自方向的ppt中的内容以及图表的制作，之后我再统一放到一个ppt中，此外加上任务的前言、背景、任务设置以及总结，构成最终的汇报ppt。



**Pytorch原生 DDP vs. FSDP (Fully Sharded Data Parallel)**

计算框架维度 - 不同的后端

**任务**：不使用 DeepSpeed，而是使用 Pytorch 原生的分布式实现。对比 DDP 和 FSDP 在多模态模型上的表现。

**预期结论**：探究原生框架与第三方框架（DeepSpeed）的效率差异。

 

 

**DeepSpeed ZeRO Stages 对比**：

**任务**：固定 Batch Size，分别测试 **ZeRO-0, ZeRO-1, ZeRO-2, ZeRO-3**。

**预期结论**：记录显存占用如何随Stage增加而降低，但通信开销（训练时间）如何增加。

 

**Batch Size 与 Throughput 的非线性关系**。

**任务**：固定并行策略（如 ZeRO-2），从极小 Batch Size (e.g., 1) 指数级增加到 OOM（显存溢出）。

**预期结论**：画出吞吐量曲线，找到“最佳甜点区”（GPU利用率最高且不溢出的点），分析显存墙（Memory Wall）效应。

 

 

**精度与效率维度 - 量化微调**

**LoRA (16-bit) vs. QLoRA (4-bit)**。

**任务**：对比标准 LoRA 微调和 4-bit 量化微调（QLoRA）。

**预期结论**：QLoRA 极大地降低了显存，但是否因为“反量化”计算导致训练速度变慢？这是一个系统级 Trade-off 研究点。

 

 

**模型参数量对分布式效率的影响**。

**任务**：对比微调 **Qwen2-VL-2B** 与 **Qwen2-VL-7B** (甚至 72B-Int4，如果显存够)。

**预期结论**：观察大模型是否更容易让计算成为瓶颈，而小模型更容易让通信成为瓶颈。

 

 

**强扩展性测试 (Strong Scaling)**

固定总任务量（Total Batch Size 不变），观察增加显卡数量后，训练速度是不是线性提升的。

任务：设定一个固定的 Global Batch Size（例如 128）。分别测试 1卡、2卡、4卡 并行训练。为了保持总 Batch Size 不变，卡数增加时，每张卡的 Per Device Batch Size 或 Gradient Accumulation 需要相应减少。

**预期图表**：

​                ● X轴是卡数，Y轴是吞吐量（Samples/s）或总训练时间。

​                ● 理想情况下是线性增长，但实际上会有损耗（因为通信开销）。

**系统价值**：探究多卡并行时的**边际效应递减**问题 。

 

 

 

**存储分层优化 (CPU Offloading)**

DeepSpeed 支持将优化器状态和参数卸载（Offload）到 CPU 内存（RAM）中

对比“纯显存训练”与“CPU Offloading 训练”。

**具体任务**：

​                ● 基于 **DeepSpeed ZeRO-3**。

​                ● 实验 A：offload_optimizer: none，offload_param: none（全在显卡）。

​                ● 实验 B：offload_optimizer: cpu（优化器状态放内存）。

​                ● 实验 C：offload_param: cpu（模型参数也放内存）。

**预期结论**：

​                ● 开启 Offload 后，**显存占用会极大幅度下降**（甚至能在一张卡上跑 70B 模型）。

​                ● 但是，**训练速度会显著变慢**（因为要在 CPU 内存和 GPU 显存之间频繁搬运数据，受限于 PCIe 带宽）。

 

 

**计算算子优化 (FlashAttention)** 

探究底层算子优化对端到端训练速度的影响。

**具体任务**：

​                ● 控制变量：模型、Batch Size、卡数都一样。

​                ● 实验 A：使用标准的 Attention 实现（SDPA 或 Eager）。

​                ● 实验 B：开启 **FlashAttention-2** 加速（LLaMA-Factory 中通常只需一个参数 --flash_attn）。

​                ● （可选）实验 C：如果有条件，可以对比长序列（Context Length = 4096 或 8192）下的差异。

**预期结论**：

​                ● 在序列较短时，两者差异不大。

​                ● **随着序列长度增加**（如处理长文本或高分辨率图像），FlashAttention 的速度优势和显存节省优势会呈指数级扩大。

