import sys, os
sys.path.append("../results_per_model")
from models_formatting import hf_token
sys.path.append("../finetuning")
from finetuning_utils import get_quantization_config
import argparse 
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorWithPadding
from evaluate_utils import *
import pandas as pd 
import torch
from torch.utils.data import DataLoader
import logging
import time

def from_list_to_infer_format(input_ids):
    return torch.tensor([input_ids])

def infer_on_model_greedy_batched(input_ids, model, generation_config, max_new_tokens):
    """example of configuration """
    output = model.generate(input_ids, attention_mask=torch.ones(input_ids.shape, dtype=int).to(model.device),  **generation_config, return_dict_in_generate=True, output_scores=True, max_new_tokens=max_new_tokens)
    output_tokens = output["sequences"][:,input_ids.shape[1]:]# correct according to help(model.compute_transition_scores)
    logging.debug(f"{output_tokens=}")
    estimated_proba = estimate_proba_of_output(output, model)
    logging.debug(f"{estimated_proba}")
    #other_possibles = get_other_greedy_possibilities(output)
    #logging.debug(f"{other_possibles=}")
    return {
        "generated_tokens": output_tokens, 
        "proba_of_generation": estimated_proba,
        #"other_candidates": make_other_possible_serializable(other_possibles)
    }

def flatten_the_result(batched_result):
    keys = list(batched_result[0].keys())
    result = []
    for batch in batched_result:
        for i in range(len(batch[keys[0]])):
             result.append({k: batch[k][i].tolist() for k in keys})
    return result 

def generate_all_dataset(dataloader, model, generation_config, margintokens, key_input_ids="input_ids", key_attention_mask="attention_mask", key_max_new_token="groundtruth_len"):
    results = []
    for batch in dataloader:
        start = time.time()
        input_ids = batch[key_input_ids].to(model.device)  # Move to GPU/CPU
        attention_mask = batch[key_attention_mask]#.to(model.device)
        max_new_tokens = (batch[key_max_new_token].max()+margintokens).to(model.device)
        res = infer_on_model_greedy_batched(input_ids, model, generation_config, max_new_tokens)
        results.append(res)
        print(f"batch was generated in {time.time()-start}")
    return flatten_the_result(results)
    

def generate(model,tokenizer, dataset_path, output_file,  max_token_generation, max_samples, margintokens, batchsize):
    # Getting the data
    df = pd.read_json(dataset_path, lines=True)
    print(df.info())
    if not max_samples is None and max_samples < len(df) :
        df = df.head(max_samples)
    df["input_ids"] = df["input_ids"].apply(lambda x: torch.tensor(x))
    df["attention_mask"] = df["input_ids"].apply(lambda x: torch.ones(len(x)))
    if not max_token_generation is None:
        df["max_new_tokens"] = max_token_generation
    else :
        df["max_new_tokens"] = 0
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt", padding=True)

    dataloader = DataLoader(df[["input_ids", "attention_mask", "groundtruth_len", "max_new_tokens"]].to_dict("records"), batch_size=batchsize, collate_fn=data_collator)

    # Generation
    greedy_config = {
        "num_beams":1, 
        "do_sample":False,
        "use_cache":True,
        #"cache_implementation": "quantized"
        "temperature":None, 
        "top_p":None,
    }
    df["greedy_for_accuracy"] = pd.Series(generate_all_dataset(dataloader, model, greedy_config, margintokens, "input_ids", "attention_mask", "groundtruth_len"))


    if not max_token_generation is None:
        df[f"greedy_{max_token_generation}"] = pd.Series(generate_all_dataset(dataloader, model, greedy_config, 0, "input_ids", "attention_mask", "max_new_tokens"))

    df["input_ids"] = df["input_ids"].apply(lambda x: x.tolist())
    df.drop(columns=["max_new_tokens", "attention_mask"], inplace=True)
    df.to_json(output_file, orient="records", lines=True)
    



if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modeldir", type=str)
    parser.add_argument("--outputdir", type=str)
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--maxnewtokens", type=int, default=None)
    parser.add_argument("--margintokens", type=int, default=0, help="number of tokens to add to the groundtruth length in order to be sure to generate the full answer")
    parser.add_argument('--maxsamples', type=int, default=None)
    parser.add_argument("--batchsize", type=int, default=1)
    parser.add_argument("--quantized", default=None, type=str)
    args = parser.parse_args()

    bnb_config=get_quantization_config(args.quantized)
    model = AutoModelForCausalLM.from_pretrained(args.modeldir, token=hf_token, quantization_config=bnb_config)
    tokenizer = AutoTokenizer.from_pretrained(args.modeldir, token=hf_token, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    os.makedirs(args.outputdir, exist_ok=True)
    if os.path.isdir(args.dataset):
        for f in os.listdir(args.dataset):
            print(f"generating for {os.path.join(args.dataset, f)}")
            generate(model, tokenizer, os.path.join(args.dataset, f), os.path.join(args.outputdir, f), args.maxnewtokens, args.maxsamples, args.margintokens, args.batchsize)
    elif os.path.isfile(args.dataset):
        start_time = time.time()
        generate(model, tokenizer, args.dataset, os.path.join(args.outputdir, args.dataset.split("/")[-1]), args.maxnewtokens, args.maxsamples, args.margintokens, args.batchsize)
        print(f"generation took {(time.time()-start_time)/60} minutes")
