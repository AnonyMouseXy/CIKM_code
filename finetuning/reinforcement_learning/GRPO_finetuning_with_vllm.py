import os, yaml, argparse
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


import Levenshtein
tokenizer = None

def get_peft_config(config):
    name = config["peft_method"]
    if name is None or name=="None":
        return None
    elif name == "Lora":
        return LoraConfig(**config["lora_config"])
    else:
        raise NotImplementedError





def reward_yesno(completions, ground_truth, **kwargs):
    return [1.0 if gt in c else 0.0 for c, gt in zip(completions, ground_truth)]
    

def reward_graphedit_distance_char(completions, ground_truth, **kwargs):
    return [1-Levenshtein.ratio(c, gt) for c, gt in zip(completions, ground_truth)]

def reward_graphedit_distance_tokens(completions, ground_truth, **kwargs):
    raise NotImplementedError
    return [1-Levenshtein.distance(c, gt) for c, gt in zip(completions, ground_truth)]

def get_reward_func(reward_name):
    match reward_name:
        case "yesno":
            return reward_yesno
        case "graphedit_distance_token": 
            return reward_graphedit_distance_tokens 


def format_masked_dataset(datasetfile, format_func):
    df = pd.read_json(datasetfile, lines=True)
    df["prompt"] = df.apply(lambda row: format_func(row), axis=1)
    df["ground_truth"] = df["output"]
    ds = Dataset.from_pandas(df)
    return ds
    

def train(config, output_dir, vllm_server_host):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    # Load tokenizer and model
    global tokenizer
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
        use_vllm = True, 
        vllm_server_host=vllm_server_host.replace("ip-", "").replace("-", "."),  # from ip-X-X-X-X to X.X.X.X
        **config["grpo_config"],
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
    pd.DataFrame(trainer.state.log_history).to_json(os.path.join(output_dir, "rl_trainer_log_history.jsonl"), lines=True)
    return 


if __name__=="__main__":
    #ft_dir = "../../results_per_model/Llama-3.1-8B-Instruct/rl/yesno_in_generation/exp1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--ft_dir", type=str, help="the finetuning directory")
    parser.add_argument("--vllm_server_host", type=str, default="", help="The server IP")
    args = parser.parse_args()

    ft_dir = args.ft_dir
    start_date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join(os.path.join(ft_dir, start_date))
    os.mkdir(output_dir)
    setup_logger(os.path.join(output_dir, "training_logs.log"))
    with open(os.path.join(ft_dir, "training_config.yaml")) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        config['grpo_config']["learning_rate"] = float(config['grpo_config']["learning_rate"])
    print(config)
    train(config, output_dir, args.vllm_server_host)
