import torch
import sys, os
from omegaconf import OmegaConf
from datetime import datetime
import json
import time 
import sys
sys.path.append("..")
from finetuning_utils import *
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM, SFTConfig


sys.path.append("../../results_per_model")
from models_formatting import hf_token, from_model_to_formatting
import logging
import pandas as pd
os.environ["WANDB_MODE"]="offline"

def get_finetuning_config(path, access_to_git_root=".."):
    config_path = os.path.join(access_to_git_root, path)
    return OmegaConf.to_container(OmegaConf.load(config_path))

def get_peft_config(config):
    name = config["peft_method"]
    if name == "Lora":
        return LoraConfig(**config["lora_config"])
    else:
        raise NotImplementedError


def mix_all_tasks_randomly(dataset_dir, split, uspsampling_of_task={}):
    """in this version we randomly shuffle the tasks together but we bias the end in order to have every tasks represented equally at the end of the training
    upsampling_of_task is a dictionary with the task id as key and the number of times we want to upsample it as value"""
    # on récupère les json correspondants au split demandé
    files = []
    for f in sorted(os.listdir(dataset_dir)): 
        if f.split("/")[-1][:len(split)] == split:
            files.append(f)
    dfs = {f.split("/")[-1].split("_")[1]:pd.read_json(os.path.join(dataset_dir, f), lines=True) for f in files}

    # on upsample certains datasets
    for task, nb in uspsampling_of_task.items():
        dfs[task] = dfs[task].sample(frac=nb, replace=True)
    
    # on n'équilibre pas la fin 

    df = pd.concat([df for df in dfs.values()]).sample(frac=1) # peut être trop de random
    return df 


def mix_all_tasks_to_be_balanced(dataset_dir, split, uspsampling_of_task={}):
    """in this version we keep only the min length of the tasks 
    upsampling_of_task is a dictionary with the task id as key and the number of times we want to upsample it as value"""
    # on récupère les json correspondants au split demandé
    files = []
    for f in sorted(os.listdir(dataset_dir)): 
        if f.split("/")[-1][:len(split)] == split:
            files.append(f)
    dfs = {f.split("/")[-1].split("_")[1]:pd.read_json(os.path.join(dataset_dir, f), lines=True) for f in files}

    # on upsample certains datasets
    for task, nb in uspsampling_of_task.items():
        dfs[task] = dfs[task].sample(frac=nb, replace=True)
    
    # on prend le même nombre de samples pour tous les datasets 
    min_length = min([len(df) for df in dfs.values()])
    df = pd.concat([df.sample(min_length) for df in dfs.values()]).sample(frac=1) # peut être trop de random 
    return df 

def get_train_dataset(dataset_dir, sampling_config):
    if "upsampling_train" in sampling_config.keys():
        upsampling = sampling_config["upsampling_train"]
    else:
        upsampling = {}
    match sampling_config["sampling_method"]:
        case "randomly_shuffled":
            return mix_all_tasks_randomly(dataset_dir, "train", upsampling)
        case _:
            raise NotImplementedError(f"Sampling method {sampling_config['sampling_method']} is not implemented")


def train_lora(config, output_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(config["model_path"], token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.apply_chat_template = False
    #tokenizer.chat_template= None
    bnb_config=get_quantization_config(config["quantization"])
    model = AutoModelForCausalLM.from_pretrained(config["model_path"], token=hf_token, quantization_config=bnb_config)

    # Choose formatting
    format_func, response_template = from_model_to_formatting(config['model_path'])

    df_train = get_train_dataset(config["dataset"], config["sampling"]).drop(columns="answer")
    df_test = mix_all_tasks_to_be_balanced(config["dataset"], "test", {}).drop(columns="answer")

     # Prepare datasets
    train_dataset = format_masked_dataset(
        dataset_df=df_train,
        tokenizer=tokenizer,
        format_func=format_func,
        max_seq_length=config["max_seq_length"]
    )
    eval_dataset = format_masked_dataset(
        dataset_df=df_test.head(5*config["training_arguments"]["per_device_train_batch_size"]),
        tokenizer=tokenizer,
        format_func=format_func,
        max_seq_length=config["max_seq_length"]
    )
    logging.info("Datasets prepared")

    # Data collator
    data_collator = DataCollatorForCompletionOnlyLM(response_template=response_template, tokenizer=tokenizer, mlm=False)
    
    #Training arguments
    training_args = SFTConfig(
        **config["training_arguments"],
        output_dir= os.path.join(output_dir, "checkpoints"), 
        logging_dir=  os.path.join(output_dir, "logs"),
        report_to="wandb", 
        fp16=torch.cuda.is_available(),  # Enable mixed precision if GPU is available
        #max_steps=2,
        dataset_text_field="formatted",
        max_seq_length=config["max_seq_length"]
    )

    trainer = SFTTrainer(
            model=model,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            peft_config=get_peft_config(config),
            # formatting_func=format_func,
            #tokenizer=tokenizer,
            args=training_args,
            #compute_metrics=lambda eval_prediction: compute_metrics(eval_prediction, tokenizer),
            data_collator=data_collator,
        )
    logging.info("Trainer initialized. Starting training...")
    trainer.train()
    logging.info("Training completed successfully")

    trainer.save_model(os.path.join(output_dir, "model"))
    logging.info(f"Model saved to {output_dir}")
    logging.info(trainer.state.log_history)
    with open(os.path.join(output_dir, "trainer_log_history.json"), "w+") as f:
        json.dump(trainer.state.log_history, f)
    return 






if __name__ == "__main__":
    # pourrait être modifié avec hydra
    ft_dir = sys.argv[1]
    config = OmegaConf.to_container(OmegaConf.load(os.path.join(ft_dir, "training_config.yaml")))
    start_date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join(os.path.join(ft_dir, start_date))
    os.mkdir(output_dir)
    setup_logger(os.path.join(output_dir, "training_logs.log"))
    start_time = time.time()
    train_lora(config, output_dir)
    try: 
        #train_lora(config, output_dir)
        finished = True
        error = None
    except Exception as e:
        finished = False
        error=e
    total_time = time.time()- start_time
    with open("multitask_recap.json", "a+") as f:
        recap = {
            "model": config["model_path"],
            "output_dir": output_dir, 
            "training_method": config["training_name"], 
            "datetime": start_date, 
            "finished": finished, 
            "machine":  identify_machine(),
            "runtime": total_time/3600, #run time in hours
        }
        if not (error is None):
            recap["error"] = str(error) #it doesn't save the whole error but then we have the logs to save the whole thing
        json.dump(recap, f)
        f.write("\n")
        
