import sys, os
sys.path.append("../../results_per_model")
from models_formatting import hf_token
sys.path.append("../../finetuning")
from finetuning_utils import get_quantization_config
import argparse 
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorWithPadding
sys.path.append("..")
from evaluate_utils import *
import pandas as pd 
import torch
from torch.utils.data import DataLoader
import logging
import time

keys_to_mask = ["background", "given_info", "question"]

##### Get the dataset 
the_background_sentence = "Imagine a self-contained, hypothetical world with only the following conditions, and without any unmentioned factors or causal relationships:"

def get_meta_dataset(datasetpath):
    df = pd.read_json(datasetpath, lines=True)
    df = df.merge(pd.read_json("../../build_datasets/data_from_Cladder/questions_with_meta.json")[["question_id"]+keys_to_mask], left_on="source_id", right_on="question_id")
    df["background"]=df["background"].apply(lambda x: x[len(the_background_sentence+" "):])
    df["groundtruth_len"] = df["output"].apply(len)
    return df

def get_masked_tokens(row, tokenizer, len_introduction_sentence): 
    """returns the values and the mask for each data in the list format"""  
    my_input = tokenizer(row["input"])
    res = {"input_ids": my_input["input_ids"]}
    total_len = len(res["input_ids"])
    #len_of_each_part = [len_introduction_sentence]
    previous_end = len_introduction_sentence +1 # +1 pour le token de départ
    for val in keys_to_mask:
    
        val_tokenized = tokenizer.encode(" " +row[val])
        #print("tokenized: ", tokenizer.decode(val_tokenized)[1:])
        current_len = len(val_tokenized) -1
        res[val] = [1]*previous_end + [0]* current_len + [1] * (total_len-previous_end-current_len)
        previous_end+= current_len
    return res

def get_masked_tokens_Cot_steps_v4(row, tokenizer, len_introduction_sentence):
    my_input = tokenizer(row["input"])
    res = {"input_ids": my_input["input_ids"]}
    total_len = len(res["input_ids"])
    #len_of_each_part = [len_introduction_sentence]
    previous_end = len_introduction_sentence # +1 pour le token de départ
    for key_to_mask, prefix in [("background", "\n Background:") , ("given_info", "\n Given information:"), ("question", "\n Question:")]:
        val_tokenized = tokenizer.encode(" " +row[key_to_mask])
        #print("tokenized: ", tokenizer.decode(val_tokenized)[1:])
        prefix_tokenized = tokenizer.encode(prefix)
        previous_end += len(prefix_tokenized)-2
        current_len = len(val_tokenized) -1
        res[key_to_mask] = [1]*previous_end + [0]* current_len + [1] * (total_len-previous_end-current_len)
        previous_end+= current_len
    return res


def get_generation_function_sentence(dataset_name):
    if "CoT_steps_v4" in dataset_name:
        return get_masked_tokens_Cot_steps_v4, "Considering the background story, the given informations and the question, please answer the question by yes or no. "+ the_background_sentence
    else:
        return get_masked_tokens, the_background_sentence

def from_list_to_infer_format(input_ids):
    return torch.tensor([input_ids])

def infer_on_model_greedy_batched(input_ids, model, generation_config, max_new_tokens, attention_masks):
    #ok
    """example of configuration """
    output = model.generate(input_ids, attention_mask=attention_masks,  **generation_config, return_dict_in_generate=True, output_scores=True, max_new_tokens=max_new_tokens)
    output_tokens = output["sequences"][:,input_ids.shape[1]:]# correct according to help(model.compute_transition_scores)
    logging.debug(f"{output_tokens=}")
    estimated_proba = estimate_proba_of_output(output, model)
    logging.debug(f"{estimated_proba}")
    #other_possibles = get_other_greedy_possibilities(output)
    #logging.debug(f"{other_possibles=}")
    res =  {
        "generated_tokens": output_tokens, 
        "proba_of_generation": estimated_proba,
        #"other_candidates": make_other_possible_serializable(other_possibles)
    }
    return res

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
        print("input_ids")
        attention_mask = batch[key_attention_mask].to(model.device)
        max_new_tokens = (batch[key_max_new_token].max()+margintokens).to(model.device)
        print("getting to the batch")
        res = infer_on_model_greedy_batched(input_ids, model, generation_config, max_new_tokens, attention_mask)
        results.append(res)
        print(f"batch was generated in {time.time()-start}")
    return flatten_the_result(results)
    

def generate(model,tokenizer, dataset_path, output_file, max_samples, margintokens, batchsize):
    # Getting the data

    # TO DO: get df 
    df = get_meta_dataset(dataset_path)
    generate_masks_function, introduction_sentence = get_generation_function_sentence(dataset_path)
    len_introduction_sentence = len(tokenizer.encode(introduction_sentence))-1
    df["input_and_mask"] = df.apply((lambda row: generate_masks_function(row, tokenizer, len_introduction_sentence)), axis=1)

    df["input_ids"] = df["input_and_mask"].apply(lambda x: torch.tensor(x["input_ids"]))
    for key in keys_to_mask:
        df["attention_mask_"+key] = df["input_and_mask"].apply(lambda x:torch.tensor(x[key]))
    print(df.info())    
    print(df.iloc[0])
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt", padding="longest")

    # Generation
    greedy_config = {
        "num_beams":1, 
        "do_sample":False,
        "use_cache":True,
        #"cache_implementation": "quantized"
        "temperature":None, 
        "top_p":None,
    }


    for key in keys_to_mask:
        # TODO 
        df["attention_mask"] = df[f"attention_mask_{key}"]
        dataloader = DataLoader(df[["input_ids", f"attention_mask", "groundtruth_len"]].to_dict("records"), batch_size=batchsize, collate_fn=data_collator)
        df[key+"_masked"] = pd.Series(generate_all_dataset(dataloader, model, greedy_config, margintokens, "input_ids", f"attention_mask", "groundtruth_len"))

    df.drop(columns=["input_and_mask", "input_ids", "attention_mask"]+[f'attention_mask_{key}' for key in keys_to_mask], inplace=True)
    df.to_json(output_file, orient="records", lines=True)
    



if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modeldir", type=str)
    parser.add_argument("--outputdir", type=str)
    parser.add_argument("--dataset", type=str)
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
            generate(model, tokenizer, os.path.join(args.dataset, f), os.path.join(args.outputdir, f), args.maxsamples, args.margintokens, args.batchsize)
    elif os.path.isfile(args.dataset):
        start_time = time.time()
        generate(model, tokenizer, args.dataset, os.path.join(args.outputdir, args.dataset.split("/")[-1]), args.maxsamples, args.margintokens, args.batchsize)
        print(f"generation took {(time.time()-start_time)/60} minutes")
