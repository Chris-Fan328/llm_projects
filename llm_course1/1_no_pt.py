import shared_assets
##show dialogue&summary
# for i,index in enumerate(shared_assets.example_indices):
#     print(shared_assets.dash_line)
#     print('Example', i + 1)
#     print(shared_assets.dash_line)
#     print('INPUT DIALOUGE:')
#     print(shared_assets.dataset['test'][index]['dialogue'])
#     print(shared_assets.dash_line)
#     print('BASELINE HUMAN SUMMARY:')
#     print(shared_assets.dataset['test'][index]['summary'])
#     print(shared_assets.dash_line)
#     print()
#
# ## test the tokenizer encoding and decodeing
# sentence = 'What time is it, Tom?'
#
# sentence_encoded = shared_assets.tokenizer(sentence, return_tensors='pt')
# sentence_decoded = shared_assets.tokenizer.decode(
#     sentence_encoded["input_ids"][0],
#     skip_special_tokens=True
# )
#
# print("ENCODED SENTENCE:")
# print(sentence_encoded["input_ids"][0])
# print('\nDECODED SENETNCE:')
# print(sentence_decoded)

##without prompt
for i, index in enumerate(shared_assets.example_indices):
    dialogue = shared_assets.dataset['test'][index]['dialogue']
    summary = shared_assets.dataset['test'][index]['summary']

    inputs = shared_assets.tokenizer(dialogue, return_tensors='pt')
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
print(f'INPUT PROMPT:\n{dialogue}')
print(shared_assets.dash_line)
print(f'BASELINE HUMAN SUMMARY:\n{summary}')
print(shared_assets.dash_line)
print(f'Model GENERATION - WITHOUT PROMPY ENGINEERING:\n{output}\n')




