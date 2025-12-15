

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





