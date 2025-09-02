# coding: UTF-8
import torch
import torch.nn as nn
import os
from transformers import BertModel, BertTokenizer, BertConfig
#config：定义用什么模型、多少类、学习率等等
class Config(object):
    def __init__(self,dataset):
        self.model_name = 'bert'

        BASE_DIR = os.path.dirname(os.path.abspath(__file__))

        # 数据路径（假设 data 文件夹和 models 文件夹是并列的）
        self.data_path = os.path.join(BASE_DIR, "..", "data")
        self.train_path = os.path.join(self.data_path, "train.txt")
        self.dev_path   = os.path.join(self.data_path, "dev.txt")
        self.test_path  = os.path.join(self.data_path, "test.txt")
        class_file      = os.path.join(self.data_path, "class.txt")

        with open(class_file, "r", encoding="utf-8") as f:
            self.class_list = [x.strip() for x in f if x.strip()]
        save_dir = os.path.join(BASE_DIR, "..", "saved_dict")
        os.makedirs(save_dir, exist_ok=True)
        self.save_path = os.path.join(save_dir, f"{self.model_name}.pt")
        self.save_path2 = os.path.join(save_dir, f"{self.model_name}_int8.pt")   

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        #self.device = 'cpu'
        self.require_improvement = 1000 # 若超过1000batch效果还没提升，则提前结束训练
        self.num_classes = len(self.class_list) # 类别数
        self.num_epochs = 3 # epoch数
        self.batch_size = 128 # mini-batch⼤⼩
        self.pad_size = 32 # 每句话处理成的⻓度(短填⻓切)
        self.learning_rate = 5e-5 # 学习率
        self.bert_path = "bert-base-chinese"
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
        self.bert_config = BertConfig.from_pretrained(self.bert_path)
        self.hidden_size = 768

#model：模型的结构定义与微调策略
class Model(nn.Module):
    def __init__(self,config):
        super(Model,self).__init__()
        self.bert = BertModel.from_pretrained(config.bert_path, config=config.bert_config)
        
        for name,param in self.bert.named_parameters():
            print(name)
            param.requires_grad = False


        self.fc = nn.Linear(config.hidden_size,config.num_classes)

    def forward(self,x):
        context = x[0]
        mask = x[2]
        out = self.bert(context,attention_mask = mask)
        out = self.fc(out.pooler_output)

        return out
if __name__ == '__main__':
    dataset = 'toutiao'
    cfg = Config(dataset)
    model = Model(cfg)