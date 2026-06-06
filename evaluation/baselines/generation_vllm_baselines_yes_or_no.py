import argparse, os
#from omegaconf import OmegaConf
import yaml
from vllm import LLM, SamplingParams
#from vllm.lora.request import LoRARequest

import sys
sys.path.append("../../results_per_model")
from models_formatting import formatting_question
import pandas as pd
from math import exp

import torch 
torch.cuda.empty_cache()
from time import time

def get_dataset(dataset, modelname, maxsamples):
    df = pd.read_json(dataset, lines=True)
    if not (maxsamples is None) and maxsamples < len(df):
        df = df.head(maxsamples)
    format_question = formatting_question(modelname)
    df["formatted"] = df.apply(format_question, axis=1)
    return df


def get_sampling_params(sampling):
    match sampling:
        case "greedy":
            return SamplingParams(
                n=1, 
                temperature=0,
            )
        case _:
            raise NotImplementedError()

def get_serializable_logprob(log_prob_list):
    """log_prob_list is of type List[Dict[int: vllm.outputs.LogProb]] it is obtained when doing llm.generate()[0].outputs[0].logprobs"""
    return [{k: {
        "logprob": v.logprob,
        "rank": v.rank,
        "decoded_token": v.decoded_token,
    } for k, v in val.items()} for val in log_prob_list]
    #risk de problème de dimension dans le cas où il n'y a qu'un token stocké


def get_serializable_output_one_beam(output):
    """output is of type vllm.outputs.RequestOutput"""
    return {
        "text": output.outputs[0].text,
        "generated_tokens": list(output.outputs[0].token_ids),
        "proba_of_generation": exp(output.outputs[0].cumulative_logprob),
        #"prompt": output.prompt,
        #"prompt_logprobs": get_serializable_logprob(output.prompt_logprobs),
        "logprobs": get_serializable_logprob(output.outputs[0].logprobs),
    }


def generate(modelname, df, outputfile, maxtokens, sampling_method):
    llm = LLM(
         model=modelname, 
         #enable_lora=True, 
         enforce_eager=False, 
         #max_seq_len_to_capture=1800,
         #task="generate",
         trust_remote_code=True,
         enable_chunked_prefill=False,#for Phi3
    )

    sampling_params = get_sampling_params(sampling_method)
    sampling_params.max_tokens = maxtokens
    sampling_params.logprobs = 1
    
    res = llm.generate(
        list(df["formatted"]),
        sampling_params=sampling_params,
    )
    print('generation done successfully')
    df["vllm_result"]= res

    df["formatted_question"] = df["vllm_result"].apply(lambda x: x.prompt)
    #df["prompt_logprobs"] = df["vllm_result"].apply(lambda x: get_serializable_logprob(x.prompt_logprobs))
    df[sampling_method] = df["vllm_result"].apply(lambda x: get_serializable_output_one_beam(x))

    final_df = df[["input", "output", "system_prompt", "source_id", "formatted_question", sampling_method]]# "prompt_logprobs",
    final_df.to_json(outputfile, lines=True, orient="records")


def main(modelname, maxnewtokens):
    datasetpath = "../../datasets/yes_or_no/simple2/validation_yes_or_no_simple2.json"
    dataset = get_dataset(datasetpath, modelname, None)
    os.makedirs(os.path.join("../../results_per_model/baselines/yes_or_no", os.path.dirname(modelname)), exist_ok=True)
    outputfile = os.path.join("../../results_per_model/baselines/yes_or_no", os.path.dirname(modelname), f"{os.path.basename(modelname)}.json")
    generate(os.path.join("/lustre/fsmisc/dataset/HuggingFace_Models/", modelname), dataset, outputfile, maxnewtokens, "greedy")

if __name__=="__main__":
    DSDIR="/lustre/fsmisc/dataset/HuggingFace_Models/"
    max_new_tokens = 1500

    models = [
        # "mistralai/Mistral-7B-v0.3",
        "mistralai/Mistral-7B-v0.1",
        #"mistralai/Mixtral-8x7B-Instruct-v0.1",# not implemented by vllm
        "mistralai/Mixtral-8x7B-v0.1",
        #"google/gemma-3-1b-it",
        #"google/gemma-3-4b-it",
        #"google/gemma-4-E2B-it",
        #d"microsoft/Phi-3-mini-128k-instruct",
        #d"microsoft/Phi-3-mini-4k-instruct",
        #"microsoft/Phi-3-small-128k-instruct", 
       #"microsoft/Phi-4-mini-reasoning",
       # "HuggingFaceTB/SmolLM-135M-Instruct",
       # "HuggingFaceTB/SmolLM-360M-Instruct",
       # "HuggingFaceTB/SmolLM-1.7B-Instruct",
        "tiiuae/falcon-7b-instruct", # failed
        #None, # The following make the system crash
        "deepseek-ai/DeepSeek-R1",
        "deepseek-ai/DeepSeek-V3",
        "microsoft/phi-2",
        "google-t5/t5-3b",
        "bigscience/bloom-7b1",
        "microsoft/Phi-3.5-mini-instruct",# failed not available
        "meta-llama/Llama-3.3-70B-Instruct",
        None, #The following are done
        "deepseek-ai/deepseek-math-7b-instruct",
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "meta-llama/Llama-3.1-8B-Instruct",
        "meta-llama/Llama-3.2-1B-Instruct",
        "meta-llama/Llama-3.2-3B-Instruct",
        "meta-llama/Llama-2-13b-chat-hf",
        "Qwen/Qwen2-7B-Instruct", 
        "Qwen/Qwen2-1.5B-Instruct",
        "Qwen/Qwen2.5-14B-Instruct",
        "mistralai/Mistral-7B-Instruct-v0.3",
    ]

    for model in models:
        print(model, "starting")
        start = time()
        main(model, max_new_tokens)
        print(f"finished {model} in {(time()-start)/60} minutes")    
