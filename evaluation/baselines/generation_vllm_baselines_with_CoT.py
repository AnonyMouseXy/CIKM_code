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

CoT = """

Guidance: Address the question by following the steps below:

Step 1) Extract the causal graph: Identify the causal graph that depicts the relationships in the scenario. Use "X" to represent "rixq". Use "V2" to represent "zuph". Use "Y" to represent "xevu". The diagram should simply consist of edges denoted in "var1 -> var2" format, separated by commas.

Step 2) Determine the query type: Identify the type of query implied by the main question. Choices include "marginal probability", "conditional probability", "explaining away effect", "backdoor adjustment set", "average treatment effect", "collider bias", "normal counterfactual question", "average treatment effect on treated", "natural direct effect" or "natural indirect effect". Your answer should only be a term from the list above, enclosed in quotation marks.

Step 3) Formalize the query: Translate the query into its formal mathematical expression based on its type, utilizing the "do(·)" notation or counterfactual notations as needed.

Step 4) Gather all relevant data: Extract all the available data. Your answer should contain nothing but marginal probabilities and conditional probabilities in the form "P(...)=..." or "P(...|...)=...", each probability being separated by a semicolon. Stick to the previously mentioned denotations for the variables.

Step 5) Deduce the estimand using causal inference: Given all the information above, deduce the estimand using skills such as do-calculus, counterfactual prediction, and the basics of probabilities. Answer step by step.

Step 6) Calculate the estimand: Insert the relevant data in Step 4 into the estimand, perform basic arithmetic calculations, and derive the final answer. There is an identifiable answer. Answer step by step."""

CoT2 = CoT + """

Step 7) Conclude by "Yes" or "No". """


def get_dataset(dataset, modelname, maxsamples, cot):
    df = pd.read_json(dataset, lines=True)
    if not (maxsamples is None) and maxsamples < len(df):
        df = df.head(maxsamples)
    format_question = formatting_question(modelname)
    df["input"] = df["input"].apply(lambda x: x + cot)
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
         enable_lora=True, 
         enforce_eager=False, 
         max_seq_len_to_capture=2200,
         task="generate"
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


def main(modelname, maxnewtokens, cot):
    datasetpath = "../../datasets/yes_or_no/simple2/validation_yes_or_no_simple2.json"
    dataset = get_dataset(datasetpath, modelname, None, cot)
    if cot == CoT:
        suffix = ""
    elif cot == CoT2:
        suffix = "2"
    os.makedirs(os.path.join("../../results_per_model/baselines/with_CoT"+suffix, os.path.dirname(modelname)), exist_ok=True)
    outputfile = os.path.join("../../results_per_model/baselines/with_CoT"+suffix, os.path.dirname(modelname), f"{os.path.basename(modelname)}.json")
    generate(os.path.join("/lustre/fsmisc/dataset/HuggingFace_Models/", modelname), dataset, outputfile, maxnewtokens, "greedy")

if __name__=="__main__":
    DSDIR="/lustre/fsmisc/dataset/HuggingFace_Models/"
    max_new_tokens = 3000

    models = [
        "meta-llama/Llama-3.1-8B-Instruct",
        "meta-llama/Llama-3.2-1B-Instruct",
        "meta-llama/Llama-3.2-3B-Instruct",
        # "meta-llama/Llama-2-13b-chat-hf",
        # "Qwen/Qwen2-7B-Instruct", 
        # "Qwen/Qwen2-1.5B-Instruct",
        # "Qwen/Qwen2.5-14B-Instruct",
        # "mistralai/Mistral-7B-Instruct-v0.3",
    ]

    for model in models:
        print(model, "starting")
        start = time()
        main(model, max_new_tokens, CoT2)
        print(f"finished {model} in {(time()-start)/60} minutes")    
