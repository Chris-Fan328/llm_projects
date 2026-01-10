import shared_assets
#2.1Zero-shot with an instruction prompt
#show dialogue&summary
for i,index in enumerate(shared_assets.example_indices):
    dialogue = shared_assets.dataset['test'][index]['dialogue']
    summary = shared_assets.dataset['test'][index]['summary']

    prompt = f'''
Summarixe then following conversation.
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

print(shared_assets.dash_line)
print('Example', i+1)
print(shared_assets.dash_line)
print(f'INPUT PROMPT:\n{prompt}')
print(shared_assets.dash_line)
print(f'BASELINE HUMSN SUMMSRY:\n{summary}')
print(shared_assets.dash_line)
print(f'MODEL GENERATION - ZERO SHOT :\n{output}\n')


##2.2Zero-shot with then prompt template from FLAN-T5
for  i, index in enumerate(shared_assets.example_indices):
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
    print(shared_assets.dash_line)
    print('Example', i+1)
    print(shared_assets.dash_line)
    print(f'INPUT PROMPT:\n{prompt}')
    print(shared_assets.dash_line)
    print(f'BASELINE HUMAN SUMMARY:\n{summary}\n')
    print(shared_assets.dash_line)
    print(f'MODEL GENERATION - ZERO SHOT:\n{output}\n')