from datasets import load_dataset
from collections import defaultdict
import json

## fetch dataset from huggingface
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")

## prepare dataset into dict
data = defaultdict(list)
last_category = ''
for example in ds:
    text = example["text"].strip()
    if text:
        if text.startswith('='):
            ## extract last category
            last_category = text.strip('= ')
            print(f"Working on category {last_category}")
        else:
            ## append data to dataset
            data[last_category].append(text)

## dump to json file on disk
with open("wikitext103_raw.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4)

print("D O N E !")
