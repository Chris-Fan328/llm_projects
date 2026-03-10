import os
import shared_assets
print(type(shared_assets.dataset))
print(len(shared_assets.dataset))

#####Part1:Learn about the datasets and tokenizer(encode&decode)
#Let's see the datasets!
example_indices = [40,200]

#show dialogue&summary
for i,index in enumerate(example_indices):
    print(shared_assets.dash_line)
    print('Example', i + 1)
    print(shared_assets.dash_line)
    print('INPUT DIALOGUE:')
    print(shared_assets.dataset['test'][index]['dialogue'])
    print(shared_assets.dash_line)
    print('BASELINE HUMAN SUMMARY:')
    print(shared_assets.dataset['test'][index]['summary'])
    print(shared_assets.dash_line)
    print()

##Let's test the tokenizer encoding and decoding!
sentence = 'What time is it, Tom?'

sentence_encoded = shared_assets.tokenizer(sentence, return_tensors='pt')
sentence_decoded = shared_assets.tokenizer.decode(
    sentence_encoded["input_ids"][0],
    skip_special_tokens=True
)

print("ENCODED SENTENCE:")
print(sentence_encoded["input_ids"][0])
print('\nDECODED SENETNCE:')
print(sentence_decoded)


#####Part2:Let's try no prompt to see the configuration
# base_dir = os.path.dirname(os.path.abspath(__file__))
# prompt_path, config_path = shared_assets.init_output_files(base_dir, clear=True)

##without prompt
for i, index in enumerate(example_indices):
    dialogue = shared_assets.dataset['test'][index]['dialogue']
    summary = shared_assets.dataset['test'][index]['summary']

    #add the HUMAN SUMMARY
    # with open(config_path, "a", encoding="utf-8") as f:
    #     f.write(f"{shared_assets.dash_line}\nBASELINE HUMAN SUMMARY:{summary}\n{shared_assets.dash_line}\n")
    inputs = shared_assets.tokenizer(dialogue, return_tensors='pt')
    output = shared_assets.tokenizer.decode(
        shared_assets.model.generate(
            inputs["input_ids"],
            max_new_tokens=50,
        )[0],
        skip_special_tokens=True
    )
    # shared_assets.append_prompt(prompt_path, shot_type='1.NO SHOT', shot_num=0, prompt='')
    # shared_assets.append_config(config_path, shot_type='1.NO SHOT', shot_num=0, config=output)
    print(shared_assets.dash_line)
    print('Example', i+1)
    print(shared_assets.dash_line)
    print(f'INPUT PROMPT:\n{dialogue}')
    print(shared_assets.dash_line)
    print(f'BASELINE HUMAN SUMMARY:\n{summary}')
    print(shared_assets.dash_line)
    print(f'Model GENERATION - WITHOUT PROMPY ENGINEERING:\n{output}\n')




