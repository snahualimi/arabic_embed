import mteb
from sentence_transformers import SentenceTransformer
import os
os.environ["HF_ENDPOINT"] = "https://hf.hk-dev2.dataarc.cloud"
# export HF_ENDPOINT="https://hf.hk-dev2.dataarc.cloud"
import json
import gc, torch
from openai import OpenAI
import numpy as np
from tqdm import tqdm
import pandas as pd
import tiktoken
import time

os.environ["OPENAI_API_BASE"] = "https://api.gptsapi.net/v1"
os.environ['OPENAI_API_KEY'] = 'sk-2T06b7c7f9c3870049fbf8fada596b0f8ef908d1e233KLY2'

# client = OpenAI(
#     api_key="sk-2T06b7c7f9c3870049fbf8fada596b0f8ef908d1e233KLY2",
#     base_url="https://api.gptsapi.net/v1"
# )


def eval_mteb(model_name):
    # Select model

    # model = mteb.get_model(model_name) # if the model is not implemented in MTEB it will be eq. to SentenceTransformer(model_name)
    model = SentenceTransformer(model_name,  local_files_only=True, trust_remote_code=True)

    # 使用本地模型需要额外指定model_name为  公司/模型  格式
    model.model_card_data.model_name = model_name.replace("/data1/dataarc/arabic_embed/model/",'')
    # print(model.model_card_data)
    
    tasks = mteb.get_tasks(tasks=["STS22.v2",'STS22','STS17'])
    for task in tasks: # hf无法访问时，更改为本地数据集地址
        if task.metadata.name == "STS17":
            task.metadata.dataset['path'] = '/data1/dataarc/arabic_embed/dataset/mteb___sts17-crosslingual-sts'
        elif task.metadata.name == "STS22":
            task.metadata.dataset['path'] = '/data1/dataarc/arabic_embed/dataset/mteb___mteb-human-sts22-sts'
        elif task.metadata.name == "STS22.v2":
            task.metadata.dataset['path'] = '/data1/dataarc/arabic_embed/dataset/mteb___sts22-crosslingual-sts'
        # print(task.hf_subsets)
    # evaluate
    results = mteb.evaluate(model=model, tasks=tasks)
    # print(results)
    temp_results = []
    for res in results.task_results:
        # print(res.task_name)
        for r in res.scores['test']:
            if 'ar' in r['hf_subset']:
                temp_results.append({
                    "task_name":res.task_name,
                    'main_score':f"{r['main_score'] :.4f}",
                    "languages": r['hf_subset']
                })

    return temp_results

class MTEBTest:
    def __init__(self):   
        self.tasks = mteb.get_tasks(tasks=["MLQARetrieval","BelebeleRetrieval","MIRACLRetrievalHardNegatives"], languages=["ara"])
        for task in self.tasks:
            if task.metadata.name == "STS17":
                task.metadata.dataset['path'] = '/data1/dataarc/arabic_embed/dataset/mteb___sts17-crosslingual-sts'
            elif task.metadata.name == "STS22":
                task.metadata.dataset['path'] = '/data1/dataarc/arabic_embed/dataset/mteb___mteb-human-sts22-sts'
            elif task.metadata.name == "STS22.v2":
                task.metadata.dataset['path'] = '/data1/dataarc/arabic_embed/dataset/mteb___sts22-crosslingual-sts'
    
    def eval_mteb(self, model_name):
        self.model = SentenceTransformer(model_name,  trust_remote_code=True)
        self.model.model_card_data.model_name = model_name.replace("/data1/dataarc/arabic_embed/model/",'test')
        results = mteb.evaluate(model=self.model, tasks=self.tasks, encode_kwargs={"batch_size": 4})
        temp_results = []
        for res in results.task_results:

            for r in res.scores['test']:
                if 'ara' in r['hf_subset']:
                    # print(r)
                    temp_results.append({
                        "task_name":res.task_name,
                        'main_score':f"{r['main_score'] :.4f}",
                        "languages": r['hf_subset']
                    })

        return temp_results
    
    def openai_eval(self):
        self.model = mteb.get_model('openai/text-embedding-3-large')
        results = mteb.evaluate(model=self.model, tasks=self.tasks)
        temp_results = []
        for res in results.task_results:

            for r in res.scores['test']:
                if 'ar' in r['hf_subset']:
                    # print(r)
                    temp_results.append({
                        "task_name":res.task_name,
                        'main_score':f"{r['main_score'] :.4f}",
                        "languages": r['hf_subset']
                    })

        return temp_results


    

if __name__ == '__main__':
    model_list = [
        '/data1/dataarc/arabic_embed/model/Omartificial-Intelligence-Space/Arabic-Triplet-Matryoshka-V2',
        '/data1/dataarc/arabic_embed/model/Omartificial-Intelligence-Space/GATE-AraBert-v1',
        '/data1/dataarc/arabic_embed/model/intfloat/multilingual-e5-large-instruct',
        '/data1/dataarc/arabic_embed/model/intfloat/multilingual-e5-small',
        '/data1/dataarc/arabic_embed/model/google/embeddinggemma-300m',
        '/data1/dataarc/arabic_embed/model/Snowflake/snowflake-arctic-embed-l-v2.0',
        # '/data1/dataarc/arabic_embed/model/Qwen/Qwen3-Embedding-0.6B',
        '/data1/dataarc/arabic_embed/model/Alibaba-NLP/gte-multilingual-base',
        '/data1/dataarc/arabic_embed/model/jinaai/jina-embeddings-v3',
        # '/data1/dataarc/arabic_embed/model/Qwen/Qwen3-Embedding-8B',
        '/data1/dataarc/arabic_embed/model/KaLM-Embedding/KaLM-embedding-multilingual-mini-instruct-v2.5',
                  ]
    res = {}
    
    for model_name in model_list:
        mteb_test = MTEBTest()
        print(f"----------------{model_name}----------------")
        r = mteb_test.eval_mteb(model_name)
        res[model_name.replace("/data1/dataarc/arabic_embed/model/",'')] = r
        del mteb_test
        gc.collect()
        torch.cuda.empty_cache()
    # mteb_test = MTEBTest()
    # res['openai/text-embedding-3-large'] = mteb_test.openai_eval()


    with open('/data1/dataarc/arabic_embed/benchmark_result/mteb_rr.json', 'w') as f:
        json.dump(res, f, ensure_ascii=False, indent=4)