import os, yaml
import torch 
from trl import GRPOConfig, GRPOTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig

import re

import sys
sys.path.append("../../results_per_model")
from models_formatting import hf_token, formatting_question
sys.path.append("../")
from finetuning_utils import *

import logging
import pandas as pd
from datetime import datetime
os.environ["WANDB_MODE"]="offline"

config = {'model_path': '/lustre/fsmisc/dataset/HuggingFace_Models/meta-llama/Llama-3.2-1B-Instruct', 'first_dir': 'results_per_model/Llama-3.1-8B-Instruct/rl/yesno_in_generation/exp1', 'dataset': '../../datasets/yes_or_no/simple2/train_yes_or_no_simple2.json', 'quantization': 'None', 'peft_method': 'Lora', 'lora_config': {'lora_alpha': 16, 'lora_dropout': 0.1, 'r': 12, 'task_type': 'CAUSAL_LM'}, 'grpo_config': {'per_device_train_batch_size': 16, 'gradient_accumulation_steps': 1, 'learning_rate': float('1e-5'), 'max_prompt_length': 336, 'max_completion_length': 522, 'num_generations': 16, 'temperature': 0.001, 'top_k': 50}}

def get_peft_config(config):
    name = config["peft_method"]
    if name is None or name=="None":
        return None
    elif name == "Lora":
        return LoraConfig(**config["lora_config"])
    else:
        raise NotImplementedError



def reward_func(completions, ground_truth, **kwargs):
    return [1.0 if gt in c else 0.0 for c, gt in zip(completions, ground_truth)]
    # Regular expression to capture content inside \boxed{}
    matches = [re.search(r"\\boxed\{(.*?)\}", completion) for completion in completions]
    contents = [match.group(1) if match else "" for match in matches]
    # Reward 1 if the content is the same as the ground truth, 0 otherwise
    return [1.0 if c == gt else 0.0 for c, gt in zip(contents, ground_truth)]


def format_masked_dataset(datasetfile, format_func):
    df = pd.read_json(datasetfile, lines=True)
    df["prompt"] = df.apply(lambda row: format_func(row), axis=1)
    df["ground_truth"] = df["output"]
    ds = Dataset.from_pandas(df)
    return ds
    

ft_dir = "../../results_per_model/Llama-3.2-1B-Instruct/rl/yesno_in_generation/exp1"
start_date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
output_dir = os.path.join(os.path.join(ft_dir, start_date))
os.makedirs(output_dir, exist_ok=True)
setup_logger(os.path.join(output_dir, "training_logs.log"))
with open(os.path.join(ft_dir, "training_config.yaml")) as f:
    config = yaml.load(f, Loader=yaml.FullLoader)
print(config)

# Begining of the train function 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.info(f"Using device: {device}")
# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(config["model_path"], token=hf_token)
tokenizer.pad_token = tokenizer.eos_token

#bnb_config=get_quantization_config(config["quantization"])
model = AutoModelForCausalLM.from_pretrained(config["model_path"])#, token=hf_token, quantization_config=bnb_config)

format_func = formatting_question(config['model_path'])
dataset = format_masked_dataset(config["dataset"], format_func)

logging.info("Datasets prepared")

training_args = GRPOConfig(
    output_dir=os.path.join(output_dir, "checkpoints"),
    logging_dir = os.path.join(output_dir, "logs"),
    use_vllm =True, # True, 
    vllm_device = "cuda:1",
    **config["grpo_config"],
    logging_steps=1, 
)

trainer = GRPOTrainer(
    model=model, 
    reward_funcs=reward_func,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=get_peft_config(config)
)

logging.info("Trainer initialized. Starting training...")
trainer.train()
logging.info("Training completed successfully")

trainer.save_model(os.path.join(output_dir, "model"))
logging.info(f"Model saved to {output_dir}")
logging.info(trainer.state.log_history)
with open(os.path.join(output_dir, "trainer_log_history.json"), "w+") as f:
    json.dump(trainer.state.log_history, f)

