import os
import shared_assets
#2.1Zero-shot with an instruction prompt
example_indices = [200]
# base_dir = os.path.dirname(os.path.abspath(__file__))
# prompt_path, config_path = shared_assets.init_output_files(base_dir, clear=False)

#show dialogue&summary
for i,index in enumerate(example_indices):
    dialogue = shared_assets.dataset['test'][index]['dialogue']
    summary = shared_assets.dataset['test'][index]['summary']

    prompt = f'''
Summarize then following conversation.
{dialogue}
Summary:
'''

    #Input constructed prompt instead of then dialogue
    inputs = shared_assets.tokenizer(prompt, return_tensors='pt')
    output = shared_assets.tokenizer.decode(
        shared_assets.model.generate(
            inputs["input_ids"],
            max_new_tokens=50,
        )[0],
        skip_special_tokens=True
    )
    # shared_assets.append_prompt(prompt_path, shot_type='2.1ZERO SHOT', shot_num=0, prompt=prompt)
    # shared_assets.append_config(config_path, shot_type='2.1ZERO SHOT', shot_num=0, config=output)
    print(shared_assets.dash_line)
    print('Example', i+1)
    print(shared_assets.dash_line)
    print(f'INPUT PROMPT:\n{prompt}')
    print(shared_assets.dash_line)
    print(f'BASELINE HUMAN SUMMARY:\n{summary}')
    print(shared_assets.dash_line)
    print(f'MODEL GENERATION - ZERO SHOT :\n{output}\n')


##2.2Zero-shot with then prompt template from FLAN-T5
for  i, index in enumerate(example_indices):
    dialogue = shared_assets.dataset['test'][index]['dialogue']
    summary = shared_assets.dataset['test'][index]['summary']
    prompt = f'''
Dialogue:
{dialogue}
What was going on?
    '''
    inputs = shared_assets.tokenizer(prompt, return_tensors='pt')
    output = shared_assets.tokenizer.decode(
        shared_assets.model.generate(
            inputs["input_ids"],
            max_new_tokens=50,
        )[0],
        skip_special_tokens=True
    )
    # shared_assets.append_prompt(prompt_path, shot_type='2.1ZERO SHOT:FLAN-T5 TEMPLATE', shot_num=0, prompt=prompt)
    # shared_assets.append_config(config_path, shot_type='2.1ZERO SHOT:FLAN-T5 TEMPLATE', shot_num=0, config=output)
    # print(shared_assets.dash_line)
    print('Example', i+1)
    print(shared_assets.dash_line)
    print(f'INPUT PROMPT:\n{prompt}')
    print(shared_assets.dash_line)
    print(f'BASELINE HUMAN SUMMARY:\n{summary}\n')
    print(shared_assets.dash_line)
    print(f'MODEL GENERATION - ZERO SHOT:\n{output}\n')