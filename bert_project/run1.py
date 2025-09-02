print(">>> ENTER run1.py")
import sys, os
print("python exe:", sys.executable)
print("this file:", __file__)
import time
import torch
import numpy as np
from bert_project.train_eval import train, test
from importlib import import_module
import argparse
from bert_project.utils import build_dataset, build_iterator, get_time_dif

parser = argparse.ArgumentParser(description="Chinese Text Classification")
parser.add_argument("--model", type=str, required=True, help="choose a model: bert")
args = parser.parse_args()

if __name__ == '__main__':
    dataset = 'toutiao'
    assert args.model == 'bert','本脚本仅示例bert'
    x = import_module('bert_project.models.' + args.model)
    config = x.Config(dataset)
    # —— 确保在 CPU 上 ——（很关键：你的 utils 会按 config.device 把张量搬到 CPU）
    assert str(config.device) == "cpu" or config.device == "cpu", "量化请把 config.device 设为 'cpu'"
    np.random.seed(1)
    torch.manual_seed(1)
    print("Loading data for Bert Model (CPU)...")
    t0 = time.time()
    train_data, dev_data, test_data = build_dataset(config)
    train_iter = build_iterator(train_data, config)  # 虽然不训练，但为了接口统一
    dev_iter   = build_iterator(dev_data,   config)
    test_iter  = build_iterator(test_data,  config)
    print("Data ready:", get_time_dif(t0))
    # 1) 构建模型（不要 .to(config.device)，保持 CPU）
    model = x.Model(config)
    # 加载你训练好的权重（map 到 CPU）
    state = torch.load(config.save_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    # 2) 动态量化（只量化 Linear，dtype=int8）
    quantized_model = torch.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype = torch.qint8)
    print(quantized_model)
    # 测试量化后的模型在测试集上的表现
    test(config, quantized_model, test_iter)
    # 保存量化后的模型
    torch.save(quantized_model, config.save_path2)
    
    #python -u D:\python\run1.py --model bert