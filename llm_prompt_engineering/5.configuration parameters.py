from transformers import GenerationConfig
import os
import shared_assets
from shared_assets import tokenizer, rouge, bertscore
from shared_assets import model
from shared_assets import dataset
from shared_assets import make_prompt
from shared_assets import dash_line
from shared_assets import init_output_files, append_prompt, append_config, append_res

##sample 29,172,183,178,169,142,135
#define the prompt
example_indices_full = [40]
example_index_to_summarize = 200
# cot = (
#     "Think internally about:"
#     "Consider who is involved, what is discussed,"
#     "and what outcome is reached. Then write a summary."
# )
cot = ''
dialogue = dataset['test'][example_index_to_summarize]['dialogue']
summary = dataset['test'][example_index_to_summarize]['summary']

print(f'DIALOGUE:\n{dialogue}\n')
print(f'BASELINE HUMAN SUMMARY:\n{summary}\n')


temp_list = [0.1, 0.2, 0.3, 0.4, 0.5,0.6, 0.7, 0.8, 0.9, 1.0]
top_p_list = [0.5, 0.8, 0.85, 0.9, 0.95]

base_dir = os.path.dirname(os.path.abspath(__file__))
prompt_path, config_path, res_path, res_score_path = shared_assets.init_output_files(base_dir, clear=False)


#Set different configuration parameters for inference

##Let's try different
#shot = 2 try different types of cot
for temp in temp_list:
    # 1-Update prompt
    cot_shot_prompt = make_prompt(example_indices_full, example_index_to_summarize, cot=cot)

    # 2-Update the configuration
    generation_config = GenerationConfig(max_new_tokens=50, do_sample=True, temperature=temp, top_p = 1.0)

    inputs = tokenizer(cot_shot_prompt, return_tensors='pt')
    output = tokenizer.decode(
        model.generate(
            inputs["input_ids"],
            generation_config=generation_config,
        )[0],
        skip_special_tokens=True
    )
    res = {
        "experiment": "few_shot_cot_temp",
        "shot_num": 1,
        "shot_index": example_indices_full,
        "curr_index": example_index_to_summarize,
        "cot_type": "0_NONE",
        "cot": "",
        "prompt": cot_shot_prompt,
        "summary": summary,
        "output": output,
        "generation_config": generation_config.to_dict(),
    }
    append_res(res_path, res)

    # 3-Store and print the prompt and configuration separately
    shared_assets.append_prompt(prompt_path, shot_type=f'1SHOT&COT&TEMP{temp}', shot_num=1, prompt=cot_shot_prompt)
    shared_assets.append_config(config_path, shot_type=f'1SHOT&COT&TEMP{temp}', shot_num=1, config=output)
    print(dash_line)
    print(f'MODEL GENERATION - 1SHOTS&COT&TEMP{temp}:\n{output}\n')

#0.5the best
for top_p in top_p_list:
    # 1-Update prompt
    cot_shot_prompt = make_prompt(example_indices_full, example_index_to_summarize, cot=cot)

    # 2-Update the configuration
    generation_config = GenerationConfig(max_new_tokens=50, do_sample=True, temperature=0.3, top_p=top_p)

    inputs = tokenizer(cot_shot_prompt, return_tensors='pt')
    output = tokenizer.decode(
        model.generate(
            inputs["input_ids"],
            generation_config=generation_config,
        )[0],
        skip_special_tokens=True
    )

    res = {
        "experiment": "few_shot_cot_temp_topp",
        "shot_num": 1,
        "shot_index": example_indices_full,
        "curr_index": example_index_to_summarize,
        "cot_type": "0_NONE",
        "cot": "",
        "prompt": cot_shot_prompt,
        "summary": summary,
        "output": output,
        "generation_config": generation_config.to_dict(),
    }
    append_res(res_path, res)
    # 3-Store and print the prompt and configuration separately
    shared_assets.append_prompt(prompt_path, shot_type=f'1SHOTS&COT&[TEMP0.2]&TOP_P{top_p}', shot_num=1, prompt=cot_shot_prompt)
    shared_assets.append_config(config_path, shot_type=f'1SHOTS&COT&[TEMP0.2]&TOP_P{top_p}', shot_num=1, config=output)
    print(dash_line)
    print(f'MODEL GENERATION - 1SHOTS&COT&[TEMP0.4]&TOP_P{top_p}:\n{output}\n')


