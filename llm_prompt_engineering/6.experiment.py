import os
import shared_assets
from shared_assets import tokenizer, rouge, bertscore
from shared_assets import model
from shared_assets import dataset
from shared_assets import make_prompt
from shared_assets import dash_line
from shared_assets import init_output_files, append_prompt, append_config, append_res
from transformers import GenerationConfig
from choose_sample import choose_random_indices


example_indices_full = [40]
init_example = 200
chosen = choose_random_indices(example_indices_full, init_example, 20, cot='')

generation_config = GenerationConfig(max_new_tokens=50, do_sample=True, temperature=0.3, top_p=0.9)

base_dir = os.path.dirname(os.path.abspath(__file__))
prompt_path, config_path, res_path, res_score_path = init_output_files(base_dir, clear=False)


for example in chosen:
    #2-Update prompt
    dialogue = dataset['test'][example]['dialogue']
    summary = dataset['test'][example]['summary']

    prompt = make_prompt(example_indices_full, chosen, cot='')
    #3-Update the inputs and output
    inputs = tokenizer(prompt, return_tensors='pt')
    output = tokenizer.decode(
        model.generate(
            inputs["input_ids"],
            generation_config=generation_config,
        )[0],
        skip_special_tokens=True
    )
    ##4-results record
    res = {
        "experiment": "sy_1shot_cotnull_temp02_toop09",
        "shot_num": 1,
        "shot_index": example_indices_full,
        "curr_index":example,
        "cot_type": "0_NONE",
        "cot": "",
        "prompt": prompt,
        "summary": summary,  ##refer summary
        "output": output,   ##outout summary
        "generation_config": generation_config.to_dict(),
    }

    append_res(res_path, res)
    # rouge_score = rouge.compute(predictions=[output], references=[summary])
    #4-Store and print the prompt and configuration separately
    print(dash_line)
    print(f'DIALOGUE: \n{dialogue}\n')
    print(f'BASE HUMAN SUMMARY: \n{summary}\n')
    print(f'MODEL SUMMARY: \n{output}\n')





generation_config = GenerationConfig(max_new_tokens=50, do_sample=True, temperature=0.5, top_p=0.9)

for example in chosen:
    #2-Update prompt
    dialogue = dataset['test'][example]['dialogue']
    summary = dataset['test'][example]['summary']

    prompt = make_prompt(example_indices_full, chosen, cot='')
    #3-Update the inputs and output
    inputs = tokenizer(prompt, return_tensors='pt')
    output = tokenizer.decode(
        model.generate(
            inputs["input_ids"],
            generation_config=generation_config,
        )[0],
        skip_special_tokens=True
    )
    ##4-results record
    res = {
        "experiment": "sy_1shot_cotnull_temp05_toop09",
        "shot_num": 1,
        "shot_index": example_indices_full,
        "curr_index":example,
        "cot_type": "0_NONE",
        "cot": "",
        "prompt": prompt,
        "summary": summary,
        "output": output,
        "generation_config": generation_config.to_dict(),
    }

    append_res(res_path, res)
    # rouge_score = rouge.compute(predictions=[output], references=[summary])
    #4-Store and print the prompt and configuration separately
    print(dash_line)
    print(f'DIALOGUE: \n{dialogue}\n')
    print(f'BASE HUMAN SUMMARY: \n{summary}\n')
    print(f'MODEL SUMMARY: \n{output}\n')






