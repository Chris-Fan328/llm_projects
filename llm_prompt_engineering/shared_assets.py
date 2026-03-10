'''
global-variables,datasets,model
'''
import os
import random
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM
from transformers import AutoTokenizer
from transformers import GenerationConfig
import shared_assets
import evaluate
import json

rouge = evaluate.load("rouge")
bertscore = evaluate.load("bertscore")

#####Part1:
#datasets
huggingface_dataset_name = "knkarthick/dialogsum"
dataset = load_dataset(huggingface_dataset_name)
dash_line = '-'.join('' for x in range(100))

#mdel&tokenizer
model_name = 'google/flan-t5-base'
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)




#####Part2:Prompt making functions
#Prompt making function for one-shot & few shot.


def make_prompt(example_indices_full, example_index_to_summarize, cot=""):
    prompt = ''
    if example_indices_full == []:
        dialogue = shared_assets.dataset['test'][example_index_to_summarize]['dialogue']
        prompt = f'''
Dialogue:
{dialogue}
What was going on?
'''
    else:
        for index in example_indices_full:
            dialogue= dataset['test'][index]['dialogue']
            summary = dataset['test'][index]['summary']

            prompt += f"""
Dialogue:
{dialogue}
What was going on?
{summary}
"""
        dialogue = dataset['test'][example_index_to_summarize]['dialogue']
        prompt += f"""
Dialogue:
{dialogue}
What as going on?
{cot}
"""
    return prompt

# ##set the seed
# seeds = [42, 43, 44]
# def set_seed(seed):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)



#####Part3:documents to store the inputs and outputs
#get the path and initialize then txt


def get_output_paths(base_dir):
    out_dir = os.path.join(base_dir, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    return(
        os.path.join(out_dir, "PROMPT_LIST.txt"),
        os.path.join(out_dir, "CONFIGURATION_LIST.txt"),
        os.path.join(out_dir, "RES"),
        os.path.join(out_dir, "RES_SCORE")
    )

def init_output_files(base_dir, clear=False):
    prompt_path, config_path, res_path, res_score_path = get_output_paths(base_dir)

    #incase that clear the outputs
    if clear:
        open(prompt_path, "w", encoding="utf-8").close()
        open(config_path, "w", encoding="utf-8").close()
        open(res_path, "w", encoding="utf-8").close()
        open(res_score_path, "w", encoding="utf-8").close()
    return prompt_path, config_path, res_path, res_score_path

#add the new output
def append_prompt(prompt_path, shot_type, shot_num, prompt):
    with open(prompt_path, "a", encoding="utf-8") as f:
        f.write(shared_assets.dash_line+"\n")
        f.write(f"{shot_type}:SHOT_NUM{shot_num}\n")
        f.write(prompt+"\n")

def append_config(config_path, shot_type, shot_num, config):
    with open(config_path, "a", encoding="utf-8") as f:
        f.write(shared_assets.dash_line+"\n")
        f.write(f"{shot_type}:SHOT_NUM{shot_num}\n")
        f.write(f"MODEL GENERATION:\n{config}\n")

def append_res(res_path, res):
    with open(res_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")


def compute_score(summary, output):
    rouge_score = rouge.compute(
        predictions=[output],
        references=[summary],
    )
    return {
        "rougeL": rouge_score["rougeL"]
    }


def score_res_file(res_path, res_score_path):
    with open(res_path, "r", encoding="utf-8") as fin, \
         open(res_score_path, "w", encoding="utf-8") as fout:

        for line in fin:
            if not line.strip():
                continue
            res = json.loads(line)
            summary = res["summary"]
            output = res["output"]

            rouge_score = compute_score(summary, output)
            res["score"] = rouge_score

            fout.write(json.dumps(res, ensure_ascii=False) + "\n")



#
# def make_prompt_new(example_indices_full, example_index_to_summarize, cot=""):
#     prompt = ''
#     if example_indices_full == []:
#         dialogue = shared_assets.dataset['test'][example_index_to_summarize]['dialogue']
#         prompt = f'''
#         Summarize then following conversation.
#         {dialogue}
#         Summary:
#         '''
#     else:
#         for i, index in enumerate(example_indices_full):
#             if i == 0:
#                 dialogue= dataset['test'][index]['dialogue']
#                 summary = dataset['test'][index]['summary']
#
#                 prompt += f"""
# Dialogue:
# {dialogue}
# What was going on?
# {summary}
# """
#             else:
#                 summary = dataset['test'][index]['summary']
#                 prompt += f"""
# Other summaries of other dialogues:
# {summary}
#                 """
#
#         dialogue = dataset['test'][example_index_to_summarize]['dialogue']
#         prompt += f"""
# Dialogue:
# {dialogue}
# What as going on?
# {cot}
# """
#     return prompt
