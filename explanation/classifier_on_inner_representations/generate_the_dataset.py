import pandas as pd 
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorWithPadding
import torch
import sys
sys.path.append("../../results_per_model")
from models_formatting import formatting_question
from torch.utils.data import DataLoader
import os
import numpy as np

def flatten_the_result(batched_result):
    #keys = list(batched_result[0])
    result = []
    for batch in batched_result:
        for i in range(len(batch)):
            result.append(batch[i].tolist())
    return result 

def generate_batches(model, dataloader, numlayer):
    results = []
    for batch in dataloader:
        #print(batch["input_ids"])
        input_ids = batch["input_ids"].to(model.device)  # Move to GPU/CPU
        attention_mask = batch["attention_mask"].to(model.device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hidden_states = outputs.hidden_states[numlayer]  # Get the hidden states from the specified layer
        results.append(hidden_states.cpu())  # Move to CPU and store
        print(hidden_states.shape)
        del input_ids
        del hidden_states
        del attention_mask
        torch.cuda.empty_cache()
        #break
    return flatten_the_result(results) #torch.cat(results, dim=0)  # Concatenate all batches

def get_pad_token(row):
    len_input = len(row["input_ids"])
    len_hidden_state = len(row["hidden_state"])
    if len_hidden_state > len_input:
        return row["hidden_state"][0].tolist()
    
    len_input = len(row["input_ids"])
    len_hidden_state = len(row["hidden_state"])
    return row["hidden_state"][len_hidden_state-len_input:].tolist()


def save_the_tensor_version(df, outputdir):
    MAX_LEN = 150
    HIDDEN_DIM = 2048
    processed = []
    orig_lengths = []
    for hs in df["hidden_state"]:
        arr = np.array(hs, dtype=np.float32)   # shape: (seq_len, 2048)
        seq_len = arr.shape[0]
        orig_lengths.append(seq_len)
        if seq_len > MAX_LEN:
            arr = arr[-MAX_LEN:]  # truncate to last 150 steps
        elif seq_len < MAX_LEN:
            pad = np.zeros((MAX_LEN - seq_len, HIDDEN_DIM), dtype=np.float32)
            arr = np.vstack([pad, arr])  # pad at front (use [arr, pad] to pad at end)
        processed.append(arr)
    tensor = torch.tensor(np.stack(processed))  # shape: (num_samples, 150, 2048)
    torch.save(tensor, outputdir.replace(".json", ".pt"))

def main(modeldir, dataset, numlayer, batchsize):
    model = AutoModelForCausalLM.from_pretrained(modeldir, return_dict_in_generate=True, output_hidden_states=True)
    tokenizer = AutoTokenizer.from_pretrained(modeldir, padding=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    df = pd.read_json(dataset, lines=True)
    df["input_ids"] = df.apply(formatting_question(modeldir), axis=1)
    df["input_ids"] = df["input_ids"].apply(lambda x: tokenizer(x, return_tensors="pt")["input_ids"][0])
    df["attention_mask"] = df["input_ids"].apply(lambda x: torch.ones(len(x)))

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt", padding=True)
    dataloader = DataLoader(df[["input_ids", "attention_mask"]].to_dict("records"), batch_size=batchsize, collate_fn=data_collator)
    
    df["hidden_state"] = pd.Series(generate_batches(model, dataloader, numlayer))
    #df["hidden_state"] = df["hidden_state"].apply(lambda x: x.tolist())
    df.drop(columns=["attention_mask"], inplace=True)
    df["input_ids"] = df["input_ids"].apply(lambda x: x.tolist())
    os.makedirs(f"{modeldir}/explanations", exist_ok=True)
    output_dir = f"{modeldir}/explanations/{os.path.basename(dataset)[:-len('.json')]}_hiddenstates_layer{numlayer}.json"
    print("gonna save")
    print("saving the tensor")
    save_the_tensor_version(df, output_dir)
    print("saving the json")
    df["pad_token"] = df.apply(get_pad_token, axis=1)
    df["hidden_state"] = df.apply(get_optimized_hidstate_size, axis=1)
    chunksize=batchsize
    with open(output_dir, "w") as f:
        for i in range(0, len(df), chunksize):
            df.iloc[i:min(i+chunksize, len(df))].to_json(f, orient="records", lines=True)
            f.write("\n") 
    #df.to_json(output_dir, orient="records", lines=True)
    return 


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--model", type=str, required=True, help="path to the model directory, (model only, not the checkpoint, do not include /model)")
    parser.add_argument("--numlayer", type=int, default=-1)
    parser.add_argument("--batchsize", type=int, default=1)
    args = parser.parse_args()
    main(modeldir=args.model, dataset=args.dataset, numlayer=args.numlayer, batchsize=args.batchsize)
