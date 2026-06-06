import logging 
import pandas as pd
import os
from datetime import datetime
import json
from tqdm import tqdm
import torch
import numpy as np
import logging 


def is_file_available(filename):
    if os.path.isfile(filename):
        l = filename.split(".")
        l[-2] += f'_{datetime.now().strftime("%m-%d-%H-%m")}'
        newfname = ".".join(l)
        logging.info(f"The file {filename} exists already. The data will therefore be stored in {newfname}. Please change the name for better comprehension.")
        return newfname
    else:
        return filename


def save_file(df, output_name):
    try: 
        df.to_json(output_name, orient="records", lines=True)
    except:
        with open(output_name, "w+", encoding="utf-8") as f:
            for i, row in tqdm(df.iterrows()):
                logging.debug(f"Row: {row.to_dict()}")
                json.dump(row.to_dict(), f)
                f.write("\n")
    logging.info("Generation has been save in "+output_name)

def save_results(df, output_name):
    row = df.iloc[0]
    for k in row.keys():
        if torch.is_tensor(row[k]):
            print(f"Transforming column {k} into list")
            df[k] = df[k].apply(lambda x: x.tolist())
    save_file(df, output_name)
###### Data preparation ##########

def make_tensors_serializable_rec(dico):
    logging.debug(type(dico))
    if isinstance(dico, dict):
        return {k: make_tensors_serializable_rec(dico[k]) for k in dico.keys()}
    elif isinstance(dico, list) or isinstance(dico, tuple):
        return [make_tensors_serializable_rec(d) for d in list(dico)]
    elif isinstance(dico, torch.Tensor):
        return "torch", dico.tolist()
    elif isinstance(dico, np.ndarray):
        return "numpy", dico.tolist()
    else: 
        return dico
    
def from_tensor_to_float(t):
    if t.shape == (1, 1):
        return t.tolist()[0][0]
    elif t.shape == torch.Size([1]):
        return t.tolist()[0]
    else :
        raise ValueError(f"The tensor {t} cannot be transformed into float")
    
def make_other_possible_serializable(t):
    return [[k[0] for k in l.tolist()] for l in t]

def prepare_the_data(df_data, tokenizer, formatting_func):
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    df_data["my_formatting"] = df_data.apply(formatting_func, axis=1)
    df_data["input_ids"] = df_data["my_formatting"].apply(lambda x: tokenizer([x], return_tensors="pt", return_attention_mask=False)["input_ids"])
    return df_data



######### Measure perplexity #############
def estimate_proba_of_output(outputs, model, return_log_proba=False):
    """output is the output pf model.generate including logits
    The probability will """
    transition_scores = model.compute_transition_scores(
        outputs.sequences, outputs.scores, normalize_logits=True    
    ) # the scores are expressed in log-probability
    if return_log_proba:
        return transition_scores.sum(dim=-1)
    else:
        return transition_scores.sum(dim=-1).exp()

def get_other_greedy_possibilities(outputs):
    """returns all the tokens that could have been chosen for each branch
    the assertion cannot be removed until we find a way to consider each line individually for max_indices line"""
    res = []
    assert outputs["scores"][0].shape[0] == 1
    for s in outputs["scores"]:
        max_value = s[0].max()
        max_indices = (s[0]==max_value).nonzero()
        res.append(max_indices)
    return res


######### Inference ############

def infer_on_model_greedy(input_ids, model, generation_config, max_new_tokens):
    """example of configuration """
    output = model.generate(input_ids, attention_mask=torch.ones(input_ids.shape, dtype=int),  **generation_config, return_dict_in_generate=True, output_scores=True, max_new_tokens=max_new_tokens)
    output_tokens = output["sequences"][:,input_ids.shape[1]:]# correct according to help(model.compute_transition_scores)
    logging.debug(f"{output_tokens=}")
    estimated_proba = estimate_proba_of_output(output, model)
    logging.debug(f"{estimated_proba}")
    #other_possibles = get_other_greedy_possibilities(output)
    #logging.debug(f"{other_possibles=}")
    return {
        "generated_tokens": output_tokens.tolist()[0], 
        "proba_of_generation": from_tensor_to_float(estimated_proba),
        #"other_candidates": make_other_possible_serializable(other_possibles)
    }

def add_information(res, tokenizer):
    res["average_proba"] = float(np.root(res["proba_of_generation"], 1/len(res["generated_tokens"])))
    res["generated_output"] = tokenizer.decode(res["generated_tokens"])
    return res

def get_forbidden_tokens_from_text(authorized_text, tokenizer):
    """Authorized text as a string or a list of string"""
    if type(authorized_text) == str:
        authorized_tokens = set(tokenizer(authorized_text)["input_ids"])
    elif type(authorized_text) == list:
        authorized_tokens  = set()
        for i in authorized_text:
            authorized_tokens = authorized_tokens.union(set(tokenizer(i)["input_ids"]))
    else: 
        raise TypeError("Authorized_text should be a list of str or a str")
    authorized_tokens.add(tokenizer.eos_token_id)
    return list(set(range(tokenizer.vocab_size)).difference(authorized_tokens))

def infer_on_model_greedy_limitedvoc(input_ids, model, generation_config, max_new_tokens, authorized_text, tokenizer):
    """this function is not optimized as it does compute at each time the vocabulary"""
    generation_config["suppress_tokens"] = get_forbidden_tokens_from_text(authorized_text, tokenizer)
    return add_information(infer_on_model_greedy(input_ids, model, generation_config, max_new_tokens))

def generate_raw_output_df(model, tokenizer, df, infer_func, generation_config):
    """returns the df with the output from the generation in a df form, with the added keys
    model: the model to be used
    df: DataFrame containing the following keys "formatted_input", "tokenized_input", "maxlength"
    infer_func is an inference function
    """
    df["results"] = df.apply((lambda x: infer_func(x["tokenized_input"], model, generation_config, x["maxlength"])), axis=1)
    keys = df["results"].iloc[0]
    for k in keys:
        df[k] = df["results"].apply(lambda x: x[k])
    df["generated_output"] = df["generated_tokens"].apply(lambda x: tokenizer.decode(x))
    return df, keys