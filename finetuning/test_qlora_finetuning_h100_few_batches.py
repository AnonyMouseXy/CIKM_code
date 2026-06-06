import torch
import sys, os
from omegaconf import OmegaConf
from datetime import datetime
import json
import time 
from finetuning_utils import *
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM, SFTConfig

import numpy as np 
import argparse
import sys
sys.path.append("../results_per_model")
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
                



def get_dataset_df(dataset_dir, nbsamples, are_similar=False):
    files = sorted(os.listdir(dataset_dir))
    assert files[1].split("/")[-1][:5]=="train"
    df_train = pd.read_json(os.path.join(dataset_dir, files[1]), lines=True).head(nbsamples)
    if are_similar:
        return df_train, df_train
    assert files[0].split("/")[-1][:4]=="test"
    df_test = pd.read_json(os.path.join(dataset_dir, files[0]), lines=True).head(nbsamples)
    return df_train, df_test



def compute_metrics(eval_prediction, tokenizer):
    predictions = eval_prediction.predictions
    labels = eval_prediction.label_ids
    # Assume predictions are logits; apply softmax if necessary
    predicted_ids = predictions.argmax(axis=-1)

    # Mask out invalid labels (-100) padding and prompt tokens
    valid_indices = labels != -100

    # Shift valid indices to align predictions with labels
    valid_indices_shifted = np.roll(valid_indices, shift=-1, axis=1) # because of teacher-forcing, the predictions are shifted by 1 compared to labels
    valid_indices_shifted[:, -1] = False  # Last token predictions are invalid

    # Use NumPy arrays for efficient filtering
    filtered_predictions = [pred[valid_mask] for pred, valid_mask in zip(predicted_ids, valid_indices_shifted)]
    filtered_labels = [label[valid_mask] for label, valid_mask in zip(labels, valid_indices)]

    detokenized_predictions = [tokenizer.decode(pred, skip_special_tokens=True) for pred in filtered_predictions]
    detokenized_labels = [tokenizer.decode(label, skip_special_tokens=True) for label in filtered_labels]

    logging.info(f"Predictions: {detokenized_predictions}")
    logging.info(f"Labels: {detokenized_labels}")

    # Compute accuracy using element-wise comparison
    accuracy = np.mean([
        (np.array(pred) == np.array(label)).mean()
        for pred, label in zip(filtered_predictions, filtered_labels)
    ])

    return {"accuracy": accuracy}

def train_lora(config, output_dir, batches):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(config["model_path"], token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token

    bnb_config=get_quantization_config(config["quantization"])
    model = AutoModelForCausalLM.from_pretrained(config["model_path"], token=hf_token, quantization_config=bnb_config)

    # Choose formatting
    format_func, response_template = from_model_to_formatting(config['model_path'])

    nb_samples = config["training_arguments"]["per_device_train_batch_size"]*config["training_arguments"]["gradient_accumulation_steps"] *batches
    df_train, df_test = get_dataset_df(config["dataset"], nb_samples, True)
    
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
            compute_metrics=lambda eval_prediction: compute_metrics(eval_prediction, tokenizer),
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
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=str, help="Directory containing the training_config.yaml")
    parser.add_argument("--set", nargs="+", help="Key-value pairs to set, e.g., key=value or nested.key=value", default=[])
    parser.add_argument("--batches", type=int, help="Number of batches to train on", default=1)
    args = parser.parse_args()
    ft_dir = args.directory 
    config = OmegaConf.to_container(OmegaConf.load(os.path.join(ft_dir, "training_config.yaml")))
    #config = get_hydra_config(config)
    update_config(config, args.set)

    start_date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join(ft_dir, f"{args.batches}_batches_"+ start_date)
    os.mkdir(output_dir)
    setup_logger(os.path.join(output_dir, "training_logs.log"))
    logging.info(args)
    logging.info(OmegaConf.to_yaml(config))
    start_time = time.time()
    train_lora(config, output_dir, args.batches)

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
        
