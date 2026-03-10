import os
import shared_assets
from shared_assets import tokenizer, rouge, bertscore
from shared_assets import model
from shared_assets import dataset
from shared_assets import make_prompt
from shared_assets import dash_line
from shared_assets import init_output_files, append_prompt, append_config, append_res
from transformers import GenerationConfig
''''
In this part,I'll try different shots:from 2-4
1-pay attention to the limit of context window
'''
'''
example_indices_full = [88, 197, 58]
example_index_to_summarize = 40
conclusion:0<1<2=3 [88, 58, 197] 0<1=2<3

[51, 57, 111]，200
0<1<2>3
[40, 57, 195] 111--to short
0<1<2=3
'''

#[57, 87, 195, 111, 53, 161, 56]
# example_indices_full = [42,57]
# example_index_to_summarize = 200
##sample 29,172,183,178,169,135
example_indices_full = [40,57]
example_index_to_summarize = 200

dialogue = dataset['test'][example_index_to_summarize]['dialogue']
summary = dataset['test'][example_index_to_summarize]['summary']

generation_config = GenerationConfig(max_new_tokens=50)

print(f'DIALOGUE:\n{dialogue}\n')
print(f'BASELINE HUMAN SUMMARY:\n{summary}\n')

base_dir = os.path.dirname(os.path.abspath(__file__))
prompt_path, config_path, res_path, res_score_path = init_output_files(base_dir, clear=True)


for shot_num in range(0,len(example_indices_full) + 1):
    #1-Update data
    if shot_num == 0:
        example_indices_full_new = []
    else:
        example_indices_full_new = example_indices_full[:shot_num]
    #2-Update prompt
    few_shot_prompt = make_prompt(example_indices_full_new, example_index_to_summarize)
    #3-Update the inputs and output
    inputs = tokenizer(few_shot_prompt, return_tensors='pt')
    output = tokenizer.decode(
        model.generate(
            inputs["input_ids"],
            generation_config=generation_config,
        )[0],
        skip_special_tokens=True
    )
    ##4-results record
    res = {
        "experiment": "few_shot",
        "shot_num": shot_num,
        "shot_index": example_indices_full_new,
        "curr_index":example_index_to_summarize,
        "cot_type": "0_NONE",
        "cot": "",
        "prompt": few_shot_prompt,
        "summary": summary,
        "output": output,
        "generation_config": generation_config.to_dict(),
    }

    append_res(res_path, res)
    # rouge_score = rouge.compute(predictions=[output], references=[summary])
    # bert_score = bertscore.compute(predictions=[output], references=[summary], lang="en")["f1"]
    #4-Store and print the prompt and configuration separately
    append_prompt(prompt_path, shot_type=f'{shot_num}FEW SHOT', shot_num=shot_num, prompt=few_shot_prompt)
    append_config(config_path, shot_type=f'{shot_num}FEW SHOT', shot_num=shot_num, config=output)
    print(dash_line)
    print(f'MODEL GENERATION - {shot_num} SHOT: \n{output}\n')
print(few_shot_prompt)









