import os
import shared_assets
from shared_assets import dataset
from shared_assets import tokenizer
from shared_assets import model
from shared_assets import dataset
from shared_assets import make_prompt
from shared_assets import dash_line
from shared_assets import init_output_files, append_prompt, append_config, append_res
from transformers import GenerationConfig
import numpy as np
import random
'''

'''
# print(type(dataset)) #DatasetDict
# print(type(dataset['test'])) #Dataset
# print(type(dataset['test'][1])) #dict
# print(len(dataset['test'])) ##1500
# total_sample = [index['dialogue'] for index in dataset['test']]
# print(len(total_sample))
# print(len(set(total_sample))) #500
# for i in range(0,200):
#     print(i)
#     print(dataset['test'][i]['dialogue'])
#     print(dataset['test'][i]['summary'])

# selected = []
#
# for orig_idx, example in enumerate(dataset['test']):
#     if orig_idx % 3 == 0:
#         ex_new = dict(example)
#         ex_new['orig_test_idx'] = orig_idx
#         selected.append(ex_new)
#
# new_test = dataset['test'].from_list(selected)
#
# print(len(new_test))  # 500
# print(type(new_test))
# print(new_test[1])







#####count tokens
# def shot_token_counter(index):
#     dialogue = tokenizer(dataset['test'][index]['dialogue'], return_tensors='pt')
#     summary = tokenizer(dataset['test'][index]['summary'], return_tensors='pt')
#     dia_turn = dataset['test'][index]['dialogue'].count('\n')
#     len_dia_token = len(dialogue["input_ids"][0])
#     len_sum_token = len(summary["input_ids"][0])
#     len_all_token = len_dia_token + len_sum_token
#     return len_dia_token, len_sum_token, len_all_token, dia_turn

# example_indices_full = [20, 40, 80, 100, 120, 140, 160, 180, 200]
# for i in example_indices_full:
#     len_dia_token, len_sum_token, len_all_token = shot_token_counter(i)
#     print(f'TEST{i}:DIALOGUE:{len_dia_token}--ALL:{len_all_token}')

''''
So Let's  choose sample40 as the test dialogue,
test dialogue -> 125 tokens
we should choose max 4 other shot,total len <=
'''
# max_tokens = 512
# buffer_tokens = 20
# few_shot_tokens = max_tokens - 125 - buffer_tokens #367
# ##choose max 4 shots, total tokens <= few_shot_tokens

# candidates_shot = {}

# for index in range(len(dataset['test'])):
#     len_dia_token, len_sum_token, len_all_token, dia_turn = shot_token_counter(index)
#     candidates_shot[index] = {
#         "dialogue": len_dia_token,
#         "summary": len_sum_token,
#         "total": len_all_token,
#         "dia_turn": dia_turn,
#     }

# totals = np.array([index['total'] for index in candidates_shot.values()])
# print("avg:", totals.mean())#263
# print("min:", totals.min())#76
# print("max:", totals.max())#1574
# print("p90:", np.percentile(totals, 90))
#print(type(candidates_shot))
# candidates_sort = sorted(candidates_shot.items(), key=lambda x: x[1]["total"])
#print(type(candidates_sort))

# for index, tokens in candidates_shot.items():
#     print(f"{index}\t{tokens}")


def prompt_token_counter(prompt):
    return len(tokenizer(prompt, return_tensors='pt')["input_ids"][0])

example_indices_full = [40]
init_example = 200

def choose_random_indices(example_indices_full, init_example, k, cot):
    n = len(dataset["test"])

    candidates = [i for i in range(n) if i != init_example and i not in example_indices_full]
    random.seed(123)
    random.shuffle(candidates)
    chosen = []

    for index in candidates:
        prompt = make_prompt(example_indices_full, index, cot=cot)
        L = prompt_token_counter(prompt)

        if L < 512:
            chosen.append(index)
            if len(chosen) == k:
                break

    return chosen

chosen = choose_random_indices(example_indices_full, init_example, 10, cot='')

print(chosen)