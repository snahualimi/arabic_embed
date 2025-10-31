from datasets import load_dataset

dataset = load_dataset("mteb/sts17-crosslingual-sts")
dataset.save_to_disk("./sts17-crosslingual-sts")