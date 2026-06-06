import os, yaml, argparse
import time
import logging
from datetime import datetime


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

import pandas as pd
os.environ["WANDB_MODE"]="offline"

def get_peft_config(config):
    name = config["peft_method"]
    if name is None or name=="None":
        return None
    elif name == "Lora":
        return LoraConfig(**config["lora_config"])
    else:
        raise NotImplementedError

def get_dataset_df(dataset_dir):
    files = sorted(os.listdir(dataset_dir))
    assert files[1].split("/")[-1][:5]=="train"
    df_train = pd.read_json(os.path.join(dataset_dir, files[1]), lines=True)
    assert files[0].split("/")[-1][:4]=="test"
    df_test = pd.read_json(os.path.join(dataset_dir, files[0]), lines=True)
    return df_train, df_test

def update_config(config, updates):
    for update in updates:
        if '=' not in update:
            print(f"Invalid update format: {update}. Use key=value.", file=sys.stderr)
            continue
        key, value = update.split('=', 1)
        # Try to parse value as int, float, bool, or keep as str
        if value.lower() == 'true':
            value = True
        elif value.lower() == 'false':
            value = False
        else:
            try:
                value = int(value)
            except ValueError:
                try:
                    value = float(value)
                except ValueError:
                    pass
        keys = key.split('.')
        if len(keys) == 1:
            print(f"Updated config: {keys[0]} from {config[keys[0]]} to {value}")
            config[keys[0]] = value
        elif len(keys) ==2:
            print(f"Updated config: {keys[0]}.{keys[1]} from {config[keys[0]][keys[1]]} to {value}")
            if keys[0] not in config:
                config[keys[0]] = {}
            config[keys[0]][keys[1]] = value
            
        else:
            raise NotImplementedError(f"Cannot update config with key {key}. Only 1 or 2 keys are allowed.")

def reward_func(completions, ground_truth, **kwargs):
    print(completions)
    return [1.0 if gt in c else 0.0 for c, gt in zip(completions, ground_truth)]
    # Regular expression to capture content inside \boxed{}
    matches = [re.search(r"\\boxed\{(.*?)\}", completion) for completion in completions]
    contents = [match.group(1) if match else "" for match in matches]
    # Reward 1 if the content is the same as the ground truth, 0 otherwise
    return [1.0 if c == gt else 0.0 for c, gt in zip(contents, ground_truth)]


def format_masked_dataset(datasetfile, format_func, nb_samples):
    df = pd.read_json(datasetfile, lines=True).head(nb_samples)
    df["prompt"] = df.apply(lambda row: format_func(row), axis=1)
    df["ground_truth"] = df["output"]
    ds = Dataset.from_pandas(df)
    return ds
    

def train(config, output_dir, vllm_server_host, batches):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(config["model_path"], token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token

    #bnb_config=get_quantization_config(config["quantization"])
    model = AutoModelForCausalLM.from_pretrained(config["model_path"])#, token=hf_token, quantization_config=bnb_config)

    format_func = formatting_question(config['model_path'])
    nb_samples = config["grpo_config"]["per_device_train_batch_size"]*config["grpo_config"]["gradient_accumulation_steps"] *batches
    dataset = format_masked_dataset(config["dataset"], format_func, nb_samples)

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
    pd.DataFrame(trainer.state.log_history).to_json(os.path.join(output_dir, "rl_trainer_log_history.jsonl"), lines=True, orient="records")
    return 


if __name__=="__main__":
    #ft_dir = "../../results_per_model/Llama-3.1-8B-Instruct/rl/yesno_in_generation/exp1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--ft_dir", type=str, help="the finetuning directory")
    parser.add_argument("--vllm_server_host", type=str, default="", help="The server IP")
    parser.add_argument("--set", nargs="+", help="Key-value pairs to set, e.g., key=value or nested.key=value", default=[])
    parser.add_argument("--batches", type=int, help="Number of batches to train on", default=1)
    args = parser.parse_args()

    ft_dir = args.ft_dir
    start_date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join(os.path.join(ft_dir, start_date))
    os.mkdir(output_dir)
    setup_logger(os.path.join(output_dir, "training_logs.log"))
    with open(os.path.join(ft_dir, "training_config.yaml")) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        config['grpo_config']["learning_rate"] = float(config['grpo_config']["learning_rate"])
    update_config(config, args.set)
    logging.info(args)
    logging.info(config)
    start_time = time.time()
    train(config, output_dir, args.vllm_server_host, args.batches)
    total_time = time.time()- start_time
    with open("qlora_recap.json", "a+") as f:
        recap = {
            "model": config["model_path"],
            "output_dir": output_dir, 
            "training_method": f"test_{args.batches}batches_"+config["training_name"], 
            "datetime": start_date, 
            "machine":  identify_machine(),
            "runtime": total_time/3600, #run time in hours
            "config": config,
        }
        json.dump(recap, f)
        f.write("\n")
        
