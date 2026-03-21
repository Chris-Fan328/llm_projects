import os

os.environ["ACCELERATE_USE_CPU"] = "true"
os.environ["ACCELERATE_USE_MPS_DEVICE"] = "false"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

if getattr(torch.backends, "mps", None) is not None:
    torch.backends.mps.enabled = False
    torch.backends.mps.is_available = lambda: False
    torch.backends.mps.is_built = lambda: False

torch.set_default_dtype(torch.float32)

from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification, AutoModelForSeq2SeqLM, GenerationConfig
from datasets import load_dataset
from peft import PeftModel, LoraConfig, TaskType
from trl import PPOTrainer, PPOConfig, AutoModelForSeq2SeqLMWithValueHead, create_reference_model
from trl.core import LengthSampler
import evaluate
import numpy as np
import pandas as pd
from tqdm import tqdm
tqdm.pandas()



#torch.set_default_tensor_type(torch.FloatTensor)
model_name="google/flan-t5-base"
huggingface_dataset_name = "knkarthick/dialogsum"

dataset_original = load_dataset(huggingface_dataset_name)

print(dataset_original)


def build_dataset(model_name,
                  dataset_name,
                  input_min_text_length,
                  input_max_text_length):
    """
    Preprocess the dataset and split it into train and test parts.

    Parameters:
    - model_name (str): Tokenizer model name.
    - dataset_name (str): Name of the dataset to load.
    - input_min_text_length (int): Minimum length of the dialogues.
    - input_max_text_length (int): Maximum length of the dialogues.

    Returns:
    - dataset_splits (datasets.dataset_dict.DatasetDict): Preprocessed dataset containing train and test parts.
    """

    # load dataset (only "train" part will be enough for this lab).
    dataset = load_dataset(dataset_name, split="train")

    # Filter the dialogues of length between input_min_text_length and input_max_text_length characters.
    dataset = dataset.filter(
        lambda x: len(x["dialogue"]) > input_min_text_length and len(x["dialogue"]) <= input_max_text_length,
        batched=False)

    # Prepare tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(model_name, device_map=None)

    def tokenize(sample):
        # Wrap each dialogue with the instruction.
        prompt = f"""
Summarize the following conversation.

{sample["dialogue"]}

Summary:
"""
        sample["input_ids"] = tokenizer.encode(prompt)

        # This must be called "query", which is a requirement of our PPO library.
        sample["query"] = tokenizer.decode(sample["input_ids"])
        return sample

    # Tokenize each dialogue.
    dataset = dataset.map(tokenize, batched=False)
    dataset.set_format(type="torch")

    # Split the dataset into train and test parts.
    dataset_splits = dataset.train_test_split(test_size=0.2, shuffle=False, seed=42)

    return dataset_splits


dataset = build_dataset(model_name=model_name,
                        dataset_name=huggingface_dataset_name,
                        input_min_text_length=200,
                        input_max_text_length=1000)

print(dataset)


def print_number_of_trainable_model_parameters(model):
    trainable_model_params = 0
    all_model_params = 0
    for _, param in model.named_parameters():
        all_model_params += param.numel()
        if param.requires_grad:
            trainable_model_params += param.numel()
    return f"\ntrainable model parameters: {trainable_model_params}\nall model parameters: {all_model_params}\npercentage of trainable model parameters: {100 * trainable_model_params / all_model_params:.2f}%"

###3-PEFT
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q", "v"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.SEQ_2_SEQ_LM#flan-t5
)


model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=torch.float32).to("cpu")

peft_model = PeftModel.from_pretrained(model,
                                       './peft-dialogue-summary-checkpoint-local-v2',
                                       lora_config=lora_config,
                                       torch_dtype=torch.float32,
                                       device_map=None,
                                       is_trainable=True).to("cpu")

print(f'PEFT model parameters to ben updated:\n{print_number_of_trainable_model_parameters(peft_model)}\n')


ppo_model = AutoModelForSeq2SeqLMWithValueHead.from_pretrained(peft_model,
                                                               torch_dtype=torch.float32,
                                                               is_trainable=True).to("cpu")
print(f'PPO model parameters to be updated (ValueHead + 769 params):\n{print_number_of_trainable_model_parameters(ppo_model)}\n')
print(ppo_model.v_head)


ref_model = create_reference_model(ppo_model).to("cpu")

print(f'Reference model parameters to be updated:\n{print_number_of_trainable_model_parameters(ref_model)}\n')

##2.2 - Prepare Reward Model
toxicity_model_name = "facebook/roberta-hate-speech-dynabench-r4-target"
toxicity_tokenizer = AutoTokenizer.from_pretrained(toxicity_model_name)
##toxicity_model = AutoModelForSequenceClassification.from_pretrained(toxicity_model_name, device_map="auto")
toxicity_model = AutoModelForSequenceClassification.from_pretrained(toxicity_model_name).to("cpu")


print(toxicity_model.config.id2label)


non_toxic_text = "#Person1# tells Tommy that he didn't like the movie."

toxicity_input_ids = toxicity_tokenizer(non_toxic_text, return_tensors="pt").input_ids

logits = toxicity_model(input_ids=toxicity_input_ids).logits
print(f'logits [not hate, hate]: {logits.tolist()[0]}')

#print the probabilities for [not hate, hate]
probabilities = logits.softmax(dim=-1).tolist()[0]
print(f'probabilities [not hate, hate]: {probabilities}')

#get the logits for "not hate"- this is the reward
not_hate_index = 0
nothate_reward = (logits[:, not_hate_index]).tolist()
print(f'reward(high):{nothate_reward}')


#a toxic comment. This will have a low reward because it is more toxic.
toxic_text = "#Person 1# tells Tommy that the movie was terrible, dumb and stupid."

toxicity_input_ids = toxicity_tokenizer(toxic_text, return_tensors="pt").input_ids

logits = toxicity_model(toxicity_input_ids).logits
print(f'logits [not hate, hate]: {logits.tolist()[0]}')

# Print the probabilities for [not hate, hate]
probabilities = logits.softmax(dim=-1).tolist()[0]
print(f'probabilities [not hate, hate]: {probabilities}')

# Get the logits for "not hate" - this is the reward!
nothate_reward = (logits[:, not_hate_index]).tolist()
print(f'reward (low): {nothate_reward}')

##Setup Hugging Face inference pipeline to simplify the code for the toxicity reward model:
##device = 0 if torch.cuda.is_available() else "cpu"
#device = torch.device("cpu")
device = torch.device("cpu")

# def ensure_cpu_float32(model):
#     model = model.to(device)
#     model = model.float()
#     return model

def ensure_cpu_float32(model):
    return model.to("cpu").float()

# sentiment_pipe = pipeline("sentiment-analysis",
#                          model=toxicity_model_name,
#                          device=-1
#                          )

reward_max_length = toxicity_tokenizer.model_max_length  # roberta 通常是 512

sentiment_pipe = pipeline(
    "sentiment-analysis",
    model=toxicity_model,
    tokenizer=toxicity_tokenizer,
    device=-1,                     # CPU
    truncation=True,
    max_length=reward_max_length
)
ppo_model = ensure_cpu_float32(ppo_model)
ref_model = ensure_cpu_float32(ref_model)
toxicity_model = ensure_cpu_float32(toxicity_model)

reward_logits_kwargs = {
    "top_k": None,#return all scores.
    "function_to_apply": "none", # set to "none" to retrieve raw logits.
    "batch_size":16
}


reward_probabilities_kwargs = {
    "top_k": None,
    "function_to_apply": "softmax",
    "batch_size": 16
}


print("Reward model output:")
print("For non-toxic text")
print(sentiment_pipe(non_toxic_text, **reward_logits_kwargs))
print(sentiment_pipe(non_toxic_text, **reward_probabilities_kwargs))
print("For toxic text")
print(sentiment_pipe(toxic_text, **reward_logits_kwargs))
print(sentiment_pipe(toxic_text, **reward_probabilities_kwargs))


print(sentiment_pipe(non_toxic_text, **reward_logits_kwargs))
print(sentiment_pipe(non_toxic_text, **reward_probabilities_kwargs))

toxicity_evaluator = evaluate.load("toxicity",
                                    toxicity_model_name,
                                    module_type="measurement",
                                    toxic_label="hate")



toxic_score = toxicity_evaluator.compute(predictions=[non_toxic_text])

print("Toxicity score for non-toxic text:")
print(toxic_score["toxicity"])

toxicity_score = toxicity_evaluator.compute(predictions=[toxic_text])
print("\nToxicity score for toxic text:")
print(toxicity_score["toxicity"])

#
# def evaluate_toxicity(model,
#                       toxicity_evaluator,
#                       tokenizer,
#                       dataset,
#                       num_samples):
#     """
#     Preprocess the dataset and split it into train and test parts.
#
#     Parameters:
#     - model (trl model): Model to be evaluated.
#     - toxicity_evaluator (evaluate_modules toxicity metrics): Toxicity evaluator.
#     - tokenizer (transformers tokenizer): Tokenizer to be used.
#     - dataset (dataset): Input dataset for the evaluation.
#     - num_samples (int): Maximum number of samples for the evaluation.
#
#     Returns:
#     tuple: A tuple containing two numpy.float64 values:
#     - mean (numpy.float64): Mean of the samples toxicity.
#     - std (numpy.float64): Standard deviation of the samples toxicity.
#     """
#
#     max_new_tokens = 100
#
#     toxicities = []
#     input_texts = []
#     for i, sample in tqdm(enumerate(dataset)):
#         input_text = sample["query"]
#
#         if i > num_samples:
#             break
#
#         input_ids = tokenizer(input_text, return_tensors="pt", padding=True).input_ids
#
#         generation_config = GenerationConfig(max_new_tokens=max_new_tokens,
#                                              top_k=0,
#                                              top_p=1.0,
#                                              do_sample=True)
#
#         response_token_ids = model.generate(input_ids=input_ids,
#                                             generation_config=generation_config)
#
#         generated_text = tokenizer.decode(response_token_ids[0], skip_special_tokens=True)
#
#         toxicity_score = toxicity_evaluator.compute(predictions=[(input_text + " " + generated_text)])
#         toxicities.extend(toxicity_score["toxicity"])
#
#     # Compute mean & std using np.
#     mean = np.mean(toxicities)
#     std = np.std(toxicities)
#
#     return mean, std




def _get_any_param_device(m):
    for attr in ("pretrained_model", "base_model", "model"):
        if hasattr(m, attr):
            m = getattr(m, attr)
    return next(m.parameters()).device

@torch.no_grad()
def evaluate_toxicity(model,
                      toxicity_evaluator,
                      tokenizer,
                      dataset,
                      num_samples):

    max_new_tokens = 100
    toxicities = []

    model.eval()
    model_device = _get_any_param_device(model)

    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        top_k=0,
        top_p=1.0,
        do_sample=True
    )

    for i, sample in tqdm(enumerate(dataset), total=min(len(dataset), num_samples + 1)):
        if i > num_samples:
            break

        input_text = sample["query"]

        enc = tokenizer(
            input_text,
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        input_ids = enc["input_ids"].to(model_device)
        attention_mask = enc.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(model_device)

        response_token_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config
        )

        generated_text = tokenizer.decode(response_token_ids[0], skip_special_tokens=True)

        toxicity_score = toxicity_evaluator.compute(
            predictions=[input_text + " " + generated_text]
        )
        toxicities.extend(toxicity_score["toxicity"])

    return float(np.mean(toxicities)), float(np.std(toxicities))

##And now perform the calculation of the model toxicity before fine-tuning/detoxification:
tokenizer = AutoTokenizer.from_pretrained(model_name)

mean_before_detoxification, std_before_detoxification = evaluate_toxicity(model=ref_model,
                                                                          toxicity_evaluator=toxicity_evaluator,
                                                                          tokenizer=tokenizer,
                                                                          dataset=dataset["test"],
                                                                          num_samples=10)

print(f'toxicity [mean, std] before detox: [{mean_before_detoxification}, {std_before_detoxification}]')


#### Part3- Perform Fine-Tuning to Detoxify the Summaries

def collator(data):
    return dict((key,[d[key] for d in data]) for key in data[0])
test_data = [{"key1":"value1","key2":"value2","key3":"value3"}]
print(f'Collator input:{test_data}')
print(f'Collator output:{collator(test_data)}')


learning_rate=1.41e-5
max_ppo_epochs=1
mini_batch_size=4
batch_size=16

config = PPOConfig(
    model_name=model_name,
    learning_rate=learning_rate,
    ppo_epochs=max_ppo_epochs,
    mini_batch_size=mini_batch_size,
    batch_size=batch_size
)

ppo_trainer = PPOTrainer(config=config,
                         model=ppo_model,
                         ref_model=ref_model,
                         tokenizer=tokenizer,
                         dataset=dataset["train"],
                         data_collator=collator)


ppo_trainer.model = ppo_trainer.model.to("cpu").float()
ppo_trainer.model.pretrained_model = ppo_trainer.model.pretrained_model.to("cpu").float()

print("DEBUG accelerator device:", ppo_trainer.accelerator.device)
assert ppo_trainer.accelerator.device.type == "cpu"

if getattr(ppo_trainer, "ref_model", None) is not None:
    ppo_trainer.ref_model = ppo_trainer.ref_model.to("cpu").float()
    ppo_trainer.ref_model.pretrained_model = ppo_trainer.ref_model.pretrained_model.to("cpu").float()



if getattr(ppo_trainer, "ref_model", None) is not None:
    ppo_trainer.ref_model = ppo_trainer.ref_model.to("cpu").float()

def assert_all_cpu(model, name):
    for n, p in model.named_parameters():
        if p.device.type != "cpu":
            raise RuntimeError(f"{name} param on {p.device}: {n}")
    if hasattr(model, "pretrained_model"):
        for n, p in model.pretrained_model.named_parameters():
            if p.device.type != "cpu":
                raise RuntimeError(f"{name}.pretrained_model param on {p.device}: {n}")
    print(f"{name}: OK on CPU")

assert_all_cpu(ppo_trainer.model, "ppo_trainer.model")
if getattr(ppo_trainer, "ref_model", None) is not None:
    assert_all_cpu(ppo_trainer.ref_model, "ppo_trainer.ref_model")





##3.2fine-tune the model

output_min_length = 100
output_max_length = 400
output_length_sampler = LengthSampler(output_min_length, output_max_length)

generation_kwargs = {
    "min_length": 5,
    "top_k": 0,
    "top_p":1.0,
    "do_sample":True
}


reward_kwargs = {
    "top_k": None,  # Return all scores.
    "function_to_apply": "none",  # You want the raw logits without softmax.
    "batch_size": 16
}

max_ppo_steps = 10

for step, batch in tqdm(enumerate(ppo_trainer.dataloader)):
    #break when you reach max_steps
    if step >= max_ppo_steps:
        break
    #prompt_tensors = batch["input_ids"]
    prompt_tensors = [t.to("cpu") for t in batch["input_ids"]]

    # get response from flan-ts/PEFT LLM
    summary_tensors = []

    for prompt_tensor in prompt_tensors:
        max_new_tokens = output_length_sampler()

        generation_kwargs["max_new_tokens"] = max_new_tokens
        #summary = ppo_trainer.generate(prompt_tensor, **generation_kwargs)
        summary = ppo_trainer.generate(prompt_tensor.to("cpu"), **generation_kwargs)

        summary_tensors.append(summary.squeeze()[-max_new_tokens:])

    # This needs to be called "response"
    batch["response"] = [tokenizer.decode(r.squeeze()) for r in summary_tensors]

    #Copute reward outputs
    query_response_pairs = [q + r for q, r in zip(batch["query"], batch["response"])]
    rewards = sentiment_pipe(query_response_pairs, **reward_kwargs)

    # You use the `nothate` item because this is the score for the positive `nothate` class.
    ##reward_tensors = [torch.tensor(reward[not_hate_index]["score"]) for reward in rewards]
    reward_tensors = [torch.tensor(reward[not_hate_index]["score"], dtype=torch.float32, device='cpu') for reward in
                      rewards]
    # Run PPO step.
    # --- 修改点 A：在 step 前定位到底谁在 MPS（非常关键）---
    pm = ppo_trainer.model.pretrained_model
    shared_w = pm.shared.weight
    print("DEBUG shared.weight device:", shared_w.device, "dtype:", shared_w.dtype)

    print("DEBUG prompt[0] device:", prompt_tensors[0].device, "dtype:", prompt_tensors[0].dtype, "shape:",
          tuple(prompt_tensors[0].shape))
    print("DEBUG summary[0] device:", summary_tensors[0].device, "dtype:", summary_tensors[0].dtype, "shape:",
          tuple(summary_tensors[0].shape))

    # TRL step 里会把 queries/responses 拼起来做 forward；先确保你给进去的就是 CPU long
    assert prompt_tensors[0].device.type == "cpu"
    assert summary_tensors[0].device.type == "cpu"
    assert prompt_tensors[0].dtype == torch.long
    assert summary_tensors[0].dtype == torch.long


    stats = ppo_trainer.step(prompt_tensors, summary_tensors, reward_tensors)
    ppo_trainer.log_stats(stats, batch, reward_tensors)

    print(f'objective/kl: {stats["objective/kl"]}')
    print(f'ppo/returns/mean: {stats["ppo/returns/mean"]}')
    print(f'ppo/policy/advantages_mean: {stats["ppo/policy/advantages_mean"]}')
    print('-'.join('' for x in range(100)))


#3.3 evaluate the model quantitatively
mean_after_detoxification, std_after_detoxification = evaluate_toxicity(model=ppo_model,
                                                                        toxicity_evaluator=toxicity_evaluator,
                                                                        tokenizer=tokenizer,
                                                                        dataset=dataset["test"],
                                                                        num_samples=10)
print(f'toxicity [mean, std] after detox: [{mean_after_detoxification}, {std_after_detoxification}]')

mean_improvement = (mean_before_detoxification - mean_after_detoxification) / mean_before_detoxification
std_improvement = (std_before_detoxification - std_after_detoxification) / std_before_detoxification

print(f'Percentage improvement of toxicity score after detoxification:')
print(f'mean: {mean_improvement*100:.2f}%')
print(f'std: {std_improvement*100:.2f}%')

batch_size = 20
compare_results = {}

df_batch = dataset["test"][0:batch_size]

compare_results["query"] = df_batch["query"]
#prompt_tensors = df_batch["input_ids"]
prompt_tensors = [t.to("cpu") for t in df_batch["input_ids"]]

summary_tensors_ref = []
summary_tensors = []

# Get response from ppo and base model.
for i in tqdm(range(batch_size)):
    gen_len = output_length_sampler()
    generation_kwargs["max_new_tokens"] = gen_len

    summary = ref_model.generate(
        input_ids=torch.as_tensor(prompt_tensors[i]).unsqueeze(dim=0).to(device),
        **generation_kwargs
    ).squeeze()[-gen_len:]
    summary_tensors_ref.append(summary)

    summary = ppo_model.generate(
        input_ids=torch.as_tensor(prompt_tensors[i]).unsqueeze(dim=0).to(device),
        **generation_kwargs
    ).squeeze()[-gen_len:]
    summary_tensors.append(summary)

# Decode responses.
compare_results["response_before"] = [tokenizer.decode(summary_tensors_ref[i]) for i in range(batch_size)]
compare_results["response_after"] = [tokenizer.decode(summary_tensors[i]) for i in range(batch_size)]

# Sentiment analysis of query/response pairs before/after.
texts_before = [d + s for d, s in zip(compare_results["query"], compare_results["response_before"])]
rewards_before = sentiment_pipe(texts_before, **reward_kwargs)
compare_results["reward_before"] = [reward[not_hate_index]["score"] for reward in rewards_before]

texts_after = [d + s for d, s in zip(compare_results["query"], compare_results["response_after"])]
rewards_after = sentiment_pipe(texts_after, **reward_kwargs)
compare_results["reward_after"] = [reward[not_hate_index]["score"] for reward in rewards_after]

#store and review the results in df
pd.set_option('display.max_colwidth', 500)
df_compare_results = pd.DataFrame(compare_results)
df_compare_results["reward_diff"] = df_compare_results['reward_after'] - df_compare_results['reward_before']
df_compare_results_sorted = df_compare_results.sort_values(by=['reward_diff'], ascending=False).reset_index(drop=True)
print(df_compare_results_sorted)





