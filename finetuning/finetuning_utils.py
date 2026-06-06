import logging
from datasets import Dataset
import json
import socket
from transformers import BitsAndBytesConfig
import torch
def identify_machine():
    machine = socket.gethostname()
    if "jean-zay" in machine:
        return "jz"
    elif "lig-gpu7" in machine:
        return "lig-gpu7"
    elif "lig-gpu8" in machine or "lig-gpu9" in machine:
        return "aker"
    elif machine=="aptikal-unite": 
        return "hf"
    else :
        print("The machine identified is adastra by default. Check it. ")
        return "adastra"


def setup_logger(log_path, level=logging.INFO):
    logging.basicConfig(
        filename=log_path,
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console = logging.StreamHandler()
    console.setLevel(level)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    console.setFormatter(formatter)
    logging.getLogger().addHandler(console)


def format_masked_dataset(dataset_df, tokenizer, format_func ,max_seq_length):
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
        return ds
    except Exception as e:
        logging.error(f"Error in dataset formatting: {e}")
        raise


def print_trainable_parameters(model):
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )


def get_quantization_config(name):
    if name is None or name=="None":
        return None
    elif name == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    elif name=="8bit":
        raise NotImplementedError("the 8bit config hasn't been found yet")
        return BitsAndBytesConfig(
            load_in_8bit=True,
            bnb_8bit_quant_type="nf8",
            bnb_8bit_compute_dtype=torch.float16,
            bnb_8bit_use_double_quant=True,
        )
    else:
        raise NotImplementedError
