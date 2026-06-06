print("Starting")
import torch
import sys, os
from omegaconf import OmegaConf
from datetime import datetime
import json
import time 
from finetuning_utils import *
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from trl import SFTTrainer,  SFTConfig
from trl.trainer import DataCollatorForCompletionOnlyLM

import sys
sys.path.append("../results_per_model")
from models_formatting import hf_token, from_model_to_formatting
import logging
import pandas as pd
os.environ["WANDB_MODE"]="offline"

print("module imported")
def get_finetuning_config(path, access_to_git_root=".."):
    config_path = os.path.join(access_to_git_root, path)
    return OmegaConf.to_container(OmegaConf.load(config_path))

def get_peft_config(config):
    name = config["peft_method"]
    if name == "Lora":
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

def train_lora(config, output_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(config["model_path"], token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token

    bnb_config=get_quantization_config(config["quantization"])
    model = AutoModelForCausalLM.from_pretrained(config["model_path"], token=hf_token, quantization_config=bnb_config)

    # Choose formatting
    format_func, response_template = from_model_to_formatting(config['model_path'])

    df_train, df_test = get_dataset_df(config["dataset"])
     # Prepare datasets

    if "train_samples" in config:
        df_train = df_train.head(config["train_samples"])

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
            # tokenizer=tokenizer,
            args=training_args,
            # compute_metrics=lambda eval_prediction: compute_metrics(eval_prediction, tokenizer),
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
    print("Entering main")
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
    with open("qlora_recap.json", "a+") as f:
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
        
