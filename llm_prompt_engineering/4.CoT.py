
import os
import shared_assets
import numpy as np

from shared_assets import dataset
from transformers import GenerationConfig
from shared_assets import init_output_files, append_prompt, append_config, append_res

example_indices_full = [40]
example_index_to_summarize = 200

summary = dataset['test'][example_index_to_summarize]['summary']
generation_config = GenerationConfig(max_new_tokens=50)

base_dir = os.path.dirname(os.path.abspath(__file__))
prompt_path, config_path, res_path, res_score_path = init_output_files(base_dir, clear=False)


cot_list = {
    "0_NONE": "",
    "1_IMPLICIT": (
        "Write a concise summary of the dialogue, clearly attributing key points "
        "to the correct speaker when necessary (e.g., who proposed what, who agreed). "
        "Only output the summary."
    ),
    "2_STRUCTURED": (
        "Organize the dialogue into phases, then write the final summary."
        "1) Context / background:"
        "2) Main discussion points:"
        "3) Decision / resolution:"
        "4) Next steps / follow-ups:"
        "Summary (2-3 sentences): ..."
    ),
    "3_EXPLICIT": (
        "Let’s think step by step."
        "1) Identify the main topic of the dialogue."
        "2) List the key facts and who said them."
        "3) Identify any decisions, agreements, or action items."
        "4) Write a concise summary based on the above."
        "Output your steps and then the final summary."
    ),
}

#shot = 2 try different types of cot
for cot_type, cot in cot_list.items():
    # 1-Update prompt
    cot_shot_prompt = shared_assets.make_prompt(example_indices_full, example_index_to_summarize, cot=cot)

    # 2-Update the configuration
    inputs = shared_assets.tokenizer(cot_shot_prompt, return_tensors='pt')
    output = shared_assets.tokenizer.decode(
        shared_assets.model.generate(
            inputs["input_ids"],
            generation_config=generation_config,
        )[0],
        skip_special_tokens=True
    )
    res = {
        "experiment": "few_shot_cot",
        "shot_num": 1,
        "shot_index": example_indices_full,
        "curr_index": example_index_to_summarize,
        "cot_type": cot_type,
        "cot": cot,
        "prompt": cot_shot_prompt,
        "summary": summary,
        "output": output,
        "generation_config": generation_config.to_dict(),
    }
    append_res(res_path, res)
    # 3-Store and print the prompt and configuration separately
    shared_assets.append_prompt(prompt_path, shot_type=f'1FEW SHOT&COT:{cot_type}', shot_num=1, prompt=cot_shot_prompt)
    shared_assets.append_config(config_path, shot_type=f'1FEW SHOT&COT:{cot_type}', shot_num=1, config=output)
    print(shared_assets.dash_line)
    print(f'MODEL GENERATION - 1 SHOTS&COT:{cot_type}\n{output}\n')
    print(shared_assets.dash_line)
