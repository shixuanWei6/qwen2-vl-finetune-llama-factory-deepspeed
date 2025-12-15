import os
import json
import zipfile
import requests
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm
import subprocess

# ================= 配置区域 =================
TARGET_SAMPLES = 5000  # 目标数量
OUTPUT_DIR = "./standard_coco"
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")
JSON_FILE = os.path.join(OUTPUT_DIR, "standard.json")

# COCO 官方下载地址
TRAIN_URL = "https://www.modelscope.cn/datasets/PAI/COCO2017/resolve/master/train2017.zip"
VAL_URL = "https://www.modelscope.cn/datasets/PAI/COCO2017/resolve/master/val2017.zip"

# 本地存放路径
COCO_DIR = "COCO2017"
TRAIN_DIR = os.path.join(COCO_DIR, "train2017")
VAL_DIR = os.path.join(COCO_DIR, "val2017")
# ===========================================


def download_and_unzip(url, save_dir):
    """使用 wget 下载并解压 zip 文件"""
    os.makedirs(save_dir, exist_ok=True)
    zip_path = os.path.join(save_dir, os.path.basename(url))

    if not os.path.exists(zip_path):
        print(f"使用 wget 下载 {url} ...")
        # 调用 wget 下载
        cmd = [
            "wget",
            "-c",                        # 支持断点续传
            "-O", zip_path,              # 输出文件路径
            url
        ]
        subprocess.run(cmd, check=True)
    else:
        print(f"已存在: {zip_path}")

    print(f"解压 {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(save_dir)

def prepare_dataset():
    # 1. 下载并解压 COCO 图片
    download_and_unzip(TRAIN_URL, TRAIN_DIR)
    #download_and_unzip(VAL_URL, VAL_DIR)

    # 2. 创建输出目录
    os.makedirs(IMAGE_DIR, exist_ok=True)

    print(f"开始准备标准数据集，目标数量: {TARGET_SAMPLES} 条")

    # 3. 加载 HuggingFace 数据集
    dataset = load_dataset("phiyodr/coco2017", split="train")

    final_data = []
    count = 0

    # 4. 遍历样本
    for sample in tqdm(dataset, total=TARGET_SAMPLES, desc="Processing"):
        if count >= TARGET_SAMPLES:
            break

        try:
            # 构造图片路径
            image_path_src = os.path.join(TRAIN_DIR, sample["file_name"])
            if not os.path.exists(image_path_src):
                continue

            # 打开并保存到目标目录
            image_obj = Image.open(image_path_src).convert("RGB")
            image_name = f"{count:05d}.jpg"
            image_path_dst = os.path.join(IMAGE_DIR, image_name)
            image_obj.save(image_path_dst)

            # 取第一条 caption
            if sample["captions"] and len(sample["captions"]) > 0:
                caption = sample["captions"][0]
            else:
                continue

            # 构造 LLaMA-Factory 格式
            entry = {
                "images": [image_path_dst],
                "conversations": [
                    {"from": "user", "value": "<image>Describe this image."},
                    {"from": "assistant", "value": caption},
                ],
            }

            final_data.append(entry)
            count += 1

        except Exception as e:
            print(f"跳过一条: {e}")
            continue

    # 5. 保存 JSON 文件
    with open(JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(final_data, f, indent=2, ensure_ascii=False)

    print(f"\n成功！生成 {len(final_data)} 条数据")
    print(f"图片位置: {IMAGE_DIR}")
    print(f"JSON位置: {JSON_FILE}")


if __name__ == "__main__":
    prepare_dataset()
