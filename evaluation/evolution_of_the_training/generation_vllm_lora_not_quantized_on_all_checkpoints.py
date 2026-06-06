import argparse, os, re
#from omegaconf import OmegaConf
import yaml
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

import sys
sys.path.append("../../results_per_model")
from models_formatting import formatting_question
import pandas as pd
from math import exp

import torch 
torch.cuda.empty_cache()


modelname = "/lustre/fsmisc/dataset/HuggingFace_Models/meta-llama/Llama-3.1-8B-Instruct"
dataset_validation = "../../datasets/CoT/steps_v2/validation_CoT_steps_v2.json"
dataset_train = "../../datasets/CoT/steps_v2/train_CoT_steps_v2.json"

models_L8 = [
    #'results_per_model/Llama-3.1-8B-Instruct/ft_CoT_steps_v2/qlora_12_limited_samples/20_samples/2025-05-04_17-10-55',
    #"results_per_model/Llama-3.1-8B-Instruct/ft_CoT_steps_v2/qlora_12_limited_samples/100_samples/2025-05-04_17-12-11",
    #"results_per_model/Llama-3.1-8B-Instruct/ft_CoT_steps_v2/qlora_12_limited_samples/500_samples/2025-05-04_17-17-04",
    "results_per_model/Llama-3.1-8B-Instruct/ft_CoT_steps_v2/qlora_12_limited_samples/1000_samples/2025-05-04_17-24-11",
    "results_per_model/Llama-3.1-8B-Instruct/ft_CoT_steps_v2/qlora_12_limited_samples/3500_samples/2025-05-04_17-14-03"
]

modeldirs = models_L8


def get_dataset(dataset, modelname, maxsamples):
    df = pd.read_json(dataset, lines=True)
    if not (maxsamples is None) and maxsamples < len(df):
        df = df.head(maxsamples)
    format_question = formatting_question(modelname)
    df["formatted"] = df.apply(format_question, axis=1)
    return df

def get_nb_samples(modeldir):
    # Extract the folder name that matches the pattern "<number>_samples"
    match = re.search(r'/(\d+)_samples/', modeldir)
    if match:
        num_samples = int(match.group(1))
        return num_samples
    else:
        print("Could not extract number of samples.")
        return 1000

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
        #"logprobs": get_serializable_logprob(output.outputs[0].logprobs),
    }


def generate(llm, lora_request, df, sampling_params, sampling_method, outputfile):
    res = llm.generate(
        list(df["formatted"]),
        sampling_params=sampling_params,
        lora_request=lora_request
    )
    print('generation done successfully')
    df["vllm_result"]= res

    df["formatted_question"] = df["vllm_result"].apply(lambda x: x.prompt)
    #df["prompt_logprobs"] = df["vllm_result"].apply(lambda x: get_serializable_logprob(x.prompt_logprobs))
    df[sampling_method] = df["vllm_result"].apply(lambda x: get_serializable_output_one_beam(x))

    final_df = df[["input", "output", "system_prompt", "source_id", "formatted_question", sampling_method]]# "prompt_logprobs",
    final_df.to_json(outputfile, lines=True, orient="records")

def generate_highlevel(llm, dataset_path, maxsamples, modeldir, model_or_checkpt, sampling_params, sampling_method):
    df = get_dataset(dataset_path, modelname, maxsamples)
    lorapath = os.path.join(modeldir, model_or_checkpt)
    lora_request = LoRARequest("ft", 1, lorapath)
    outputdir =  os.path.join(modeldir, "evaluation", model_or_checkpt)
    os.makedirs(outputdir, exist_ok=True)
    outputfile = os.path.join(outputdir, f"{os.path.basename(dataset_path)[:-len(".json")]}_{sampling_method}.json")
    generate(llm, lora_request, df, sampling_params, sampling_method, outputfile)

def main(modelname, modeldirs, maxtokens, sampling_method, maxsamples):
    llm = LLM(
         model=modelname, 
         enable_lora=True, 
         enforce_eager=False, 
         max_seq_len_to_capture=1024,
         task="generate"
    )

    sampling_params = get_sampling_params(sampling_method)
    sampling_params.max_tokens = maxtokens
    sampling_params.logprobs = 1
    
    
    for modeldir_rel in modeldirs:
        #generate for the model
        modeldir="../../"+modeldir_rel
        print("generating for model", modeldir)
        for dataset_path, maxsam in [
            (dataset_validation, maxsamples),
            (dataset_train, max(maxsamples, get_nb_samples(modeldir)))]:
            
            generate_highlevel(llm, dataset_path, maxsam, modeldir, "model", sampling_params, sampling_method)
            #generate for the checkpoints
            #ckpt_path = os.path.join(modeldir, "checkpoints")
            #for c in os.listdir(ckpt_path):
            #    print("generating for checkpoint", c)
            #    generate_highlevel(llm, dataset_path, maxsam, modeldir, "checkpoints/"+c, sampling_params, sampling_method)
            

if __name__=="__main__":

    #os.environ["VLLM_ATTENTION_BACKEND"] = "XFORMERS"
    os.environ["CUDA_LAUNCH_BLOCKING"]="1"
    
    main(modelname, modeldirs, maxtokens=1000, sampling_method="greedy", maxsamples=1000)
