# from modelscope import snapshot_download
# # model_dir = snapshot_download('AI-ModelScope/xlm-roberta-large', local_dir='/home/yangcehao/doc_analysis/src/model/bert')
# model_dir = snapshot_download('Snowflake/snowflake-arctic-embed-l-v2.0', local_dir='/data1/dataarc/arabic_embed/model/Snowflake/snowflake-arctic-embed-l-v2.0')


from huggingface_hub import snapshot_download
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 下载整个模型仓库
model_name = 'BAAI/bge-m3'
snapshot_download(
    repo_id=model_name ,
    local_dir=f"/data1/dataarc/arabic_embed/model/{model_name}",
    # local_dir_use_symlinks=False
)