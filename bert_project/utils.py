# utils/time_utils.py
import time
from datetime import datetime, timedelta
import torch
from tqdm import tqdm
UNK, PAD = "<UNK>", "<PAD>"
CLS = '<CLS>'

def build_vocab(file_path, tokenizer, max_size, min_freq):
    vocab_dic = {}
    with open(file_path, "r", encoding="UTF-8") as f:
        for line in tqdm(f):
            lin = line.strip()
            if not lin:
                continue
            content = lin.split("\t")[0]
            for word in tokenizer(content):
                vocab_dic[word] = vocab_dic.get(word, 0) + 1
        vocab_list = sorted(
                 [_ for _ in vocab_dic.items() if _[1]>=min_freq],key=lambda
            x:x[1],reverse=True)[:max_size]
        vocab_dic = {word_count[0]: idx for idx, word_count in enumerate(vocab_list)}
        vocab_dic.update({UNK: len(vocab_dic), PAD: len(vocab_dic) + 1})
    return vocab_dic

def build_dataset(config):
    def load_dataset(path, pad_size=32):
        contents = []
        with open(path, "r", encoding="UTF-8") as f:
            for line in tqdm(f):
                line = line.strip()
                if not line:
                    continue
                content, label = line.split("\t")
                token = config.tokenizer.tokenize(content)
                token = [CLS] + token
                seq_len = len(token)
                mask = []
                token_ids = config.tokenizer.convert_tokens_to_ids(token)

                if pad_size:
                    if len(token) < pad_size:
                        mask = [1] * len(token_ids) + [0] * (pad_size - len(token))
                        token_ids += [0] * (pad_size - len(token))
                    else:
                        mask = [1] * pad_size
                        token_ids = token_ids[:pad_size]
                        seq_len = pad_size
                contents.append((token_ids, int(label), seq_len, mask))
        return contents
    train = load_dataset(config.train_path, config.pad_size)
    dev = load_dataset(config.dev_path, config.pad_size)
    test = load_dataset(config.test_path, config.pad_size)
    return train, dev, test

#数据迭代器
class DatasetIterater(object):
    def __init__(self, batches, batch_size, device, model_name):
        self.batches = batches                    # list of (token_ids, label, seq_len, mask)
        self.batch_size = batch_size
        self.device = device
        self.model_name = model_name

        total = len(batches)
        self.n_batches = total // batch_size      # 完整批次数
        self.residue = (total % batch_size != 0)  # 是否有残余批
        self.index = 0                            # 当前批索引（按批计）

    def _to_tensor(self, datas):
        # datas: list of tuples (token_ids, label, seq_len, mask)
        x = torch.LongTensor([d[0] for d in datas]).to(self.device)       # [B, L]
        y = torch.LongTensor([d[1] for d in datas]).to(self.device)       # [B]
        seq_len = torch.LongTensor([d[2] for d in datas]).to(self.device) # [B]

        if self.model_name in ("bert", "multi_task_bert"):
            mask = torch.LongTensor([d[3] for d in datas]).to(self.device)  # [B, L]
            return (x, seq_len, mask), y
        else:
            # 非 BERT 模型时按需返回
            return (x, seq_len), y

    def __iter__(self):
        # 让对象本身就是迭代器
        return self

    def __next__(self):
        # 残余批：只在最后一批时触发
        if self.residue and self.index == self.n_batches:
            start = self.index * self.batch_size
            batch_datas = self.batches[start: len(self.batches)]
            self.index += 1
            return self._to_tensor(batch_datas)

        # 所有批都取完 -> 重置并停止
        if self.index >= self.n_batches:
            self.index = 0
            raise StopIteration

        # 正常整批
        start = self.index * self.batch_size
        end = (self.index + 1) * self.batch_size
        batch_datas = self.batches[start: end]
        self.index += 1
        return self._to_tensor(batch_datas)

    def __len__(self):
        # 供 tqdm 估计总长度用
        return self.n_batches + (1 if self.residue else 0)

def build_iterator(dataset, config):
    # 注意函数在模块顶层，不能缩进到类或别的函数里
    return DatasetIterater(dataset, config.batch_size, config.device, config.model_name)
    
def get_time_dif(start_time):
    end_time  = time.time()
    time_dif = end_time - start_time
    return timedelta(seconds=int(round(time_dif)))