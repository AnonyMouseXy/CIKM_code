import torch
import sys, os
from omegaconf import OmegaConf
from datetime import datetime
import json
import time 
sys.path.append("..")
from finetuning_utils import *
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM, SFTConfig

import sys
sys.path.append("../../results_per_model")
from models_formatting import hf_token, from_model_to_formatting
import logging
import pandas as pd
os.environ["WANDB_MODE"]="offline"

keys_to_mask = ["background", "given_info", "question"]

##### Get the dataset 
the_background_sentence = "Imagine a self-contained, hypothetical world with only the following conditions, and without any unmentioned factors or causal relationships:"

def get_meta_dataset(datasetpath):
    df = pd.read_json(datasetpath, lines=True)
    df = df.merge(pd.read_json("../../build_datasets/data_from_Cladder/questions_with_meta.json")[["question_id"]+keys_to_mask], left_on="source_id", right_on="question_id")
    df["background"]=df["background"].apply(lambda x: x[len(the_background_sentence+" "):])
    df["groundtruth_len"] = df["output"].apply(len)
    return df

def get_dataset_df(dataset_dir):
    files = sorted(os.listdir(dataset_dir))
    assert files[1].split("/")[-1][:5]=="train"
    df_train = get_meta_dataset(os.path.join(dataset_dir, files[1]))
    assert files[0].split("/")[-1][:4]=="test"
    df_test = get_meta_dataset(os.path.join(dataset_dir, files[0]))
    return df_train, df_test


def get_masked_tokens_indices(row, tokenizer, len_introduction_sentence): 
    """returns the values and the mask for each data in the list format"""  
    my_input = tokenizer(row["input"])
    res = {"input_ids": my_input["input_ids"]}
    #total_len = len(res["input_ids"])
    #len_of_each_part = [len_introduction_sentence]
    tokens_to_mask = {}
    previous_end = len_introduction_sentence +1 # +1 pour le token de départ
    for val in keys_to_mask:
        val_tokenized = tokenizer.encode(" " +row[val])
        #print("tokenized: ", tokenizer.decode(val_tokenized)[1:])
        current_len = len(val_tokenized) -1
        tokens_to_mask[val] = {"begin": previous_end, "end": previous_end+current_len}
        #res[val] = [1]*previous_end + [0]* current_len + [1] * (total_len-previous_end-current_len)
        previous_end+= current_len
    return tokens_to_mask

def format_masked_dataset(dataset_df, tokenizer, format_func ,max_seq_length, key_masking):
    try:
        logging.info(f"Loaded dataset, rows: {len(dataset_df)}")
        dataset_df["formatted"] = dataset_df.apply(lambda row: format_func(row), axis=1)
        ds = Dataset.from_pandas(dataset_df)
        ds = ds.map(
            lambda x: tokenizer(
                x["formatted"], truncation=True, max_length=max_seq_length, padding="max_length"
            ),
            batched=True,
        )
        def change_values(attention_mask, tokens_to_mask_for_key):
            attention_mask[tokens_to_mask_for_key["begin"]:tokens_to_mask_for_key["end"]] = torch.zeros(tokens_to_mask_for_key["end"] - tokens_to_mask_for_key["begin"])
            return attention_mask
        ds2 = ds.map(
            lambda x: {"attention_mask": change_values(x["attention_mask"], x["tokens_to_mask"][key_masking])}
        )
        # on rajoute la partie formatting
        return ds
    except Exception as e:
        logging.error(f"Error in dataset formatting: {e}")
        raise

def get_finetuning_config(path, access_to_git_root=".."):
    config_path = os.path.join(access_to_git_root, path)
    return OmegaConf.to_container(OmegaConf.load(config_path))

def get_peft_config(config):
    name = config["peft_method"]
    if name == "Lora":
        return LoraConfig(**config["lora_config"])
    else:
        raise NotImplementedError



def train_lora(config, output_dir):
    if "key_masking" not in config:
        raise ValueError("You need to specify the key to mask in the config file")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(config["model_path"], token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token

    bnb_config=get_quantization_config(config["quantization"])
    model = AutoModelForCausalLM.from_pretrained(config["model_path"], token=hf_token, quantization_config=bnb_config)

    # Choose formatting
    format_func, response_template = from_model_to_formatting(config['model_path'])
    len_decalage_introduction = len(tokenizer.encode(response_template+" "+the_background_sentence))
    df_train, df_test = get_dataset_df(config["dataset"])
    df_train["tokens_to_mask"] = df_train.apply(lambda row: get_masked_tokens_indices(row, tokenizer, len_decalage_introduction), axis=1)
    df_test["tokens_to_mask"] = df_test.apply(lambda row: get_masked_tokens_indices(row, tokenizer, len_decalage_introduction), axis=1)
     # Prepare datasets

    if "train_samples" in config:
        df_train = df_train.head(config["train_samples"])

    train_dataset = format_masked_dataset(
        dataset_df=df_train,
        tokenizer=tokenizer,
        format_func=format_func,
        max_seq_length=config["max_seq_length"], 
        key_masking=config["key_masking"]
    )
    eval_dataset = format_masked_dataset(
        dataset_df=df_test.head(5*config["training_arguments"]["per_device_train_batch_size"]),
        tokenizer=tokenizer,
        format_func=format_func,
        max_seq_length=config["max_seq_length"], 
        key_masking=config["key_masking"]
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
    with open("qlora_recap.json", "a+") as f:
        recap = {
            "model": config["model_path"],
            "output_dir": output_dir, 
            "training_method": config["training_name"], 
            "datetime": start_date, 
            "finished": finished, 
            "machine":  identify_machine(),
            "runtime": total_time/3600, #run time in hours, 
            "key_to_mask": config["key_masking"]
        }
        if not (error is None):
            recap["error"] = str(error) #it doesn't save the whole error but then we have the logs to save the whole thing
        json.dump(recap, f)
        f.write("\n")
        
