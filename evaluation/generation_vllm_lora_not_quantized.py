import argparse, os
#from omegaconf import OmegaConf
import yaml
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

import sys
sys.path.append("../results_per_model")
from models_formatting import formatting_question
import pandas as pd
from math import exp

import torch 
torch.cuda.empty_cache()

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


def main(modelname, lorapath, dataset, outputdir, maxtokens, sampling_method, maxsamples):
    # vllm 0.7.1 expects all_special_tokens_extended; patch if missing due to transformers version mismatch
    from transformers import PreTrainedTokenizerBase
    if not hasattr(PreTrainedTokenizerBase, 'all_special_tokens_extended'):
        PreTrainedTokenizerBase.all_special_tokens_extended = property(
            lambda self: self.all_special_tokens
        )

    llm = LLM(
         model=modelname, 
         enable_lora=True, 
         enforce_eager=False, 
         max_seq_len_to_capture=1024,
         task="generate"
    )
    lora_request = LoRARequest("ft", 1, lorapath)

    sampling_params = get_sampling_params(sampling_method)
    sampling_params.max_tokens = maxtokens
    sampling_params.logprobs = 1
    
    if os.path.isdir(dataset):
        for file in os.listdir(dataset):
            df = get_dataset(os.path.join(dataset, file), modelname, maxsamples)
            outputfile = os.path.join(outputdir, f"{os.path.basename(file)[:-len('.json')]}_{sampling_method}.json")
            generate(llm, lora_request, df, sampling_params, sampling_method, outputfile)
    else:
        df = get_dataset(args.dataset, args.modeldir, maxsamples)
        outputfile = os.path.join(outputdir, f"{os.path.basename(args.dataset)[:-len(".json")]}_{sampling_method}.json")
        generate(llm, lora_request, df, sampling_params, sampling_method, outputfile)



if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modeldir", type=str, )
    parser.add_argument("--dataset", type=str, help="the dataset not formatted")
    parser.add_argument("--margintokens", type=int, default=0, help="number of tokens to add to the groundtruth length in order to be sure to generate the full answer")
    parser.add_argument('--maxsamples', type=int, default=None)
    parser.add_argument("--sampling", type=str, default="greedy")
    parser.add_argument("--maxnewtokens", type=int, default=None)     
    args = parser.parse_args()
    #os.environ["VLLM_ATTENTION_BACKEND"] = "XFORMERS"
    os.environ["CUDA_LAUNCH_BLOCKING"]="1"
    if os.path.basename(args.modeldir) == "model":
        # case we are in model
        training_config = yaml.load(open(os.path.join(args.modeldir, "../..", "training_config.yaml"), "r"), Loader=yaml.FullLoader)
        print(training_config)
        outputdir = os.path.join(args.modeldir, "../evaluation", os.path.basename(args.modeldir))
    else: # case we are generating from checkpoints
        training_config = yaml.load(open(os.path.join(args.modeldir, "../../..", "training_config.yaml"), "r"), Loader=yaml.FullLoader)
        outputdir = os.path.join(args.modeldir, "../../evaluation/checkpoint", os.path.basename(args.modeldir))
    os.makedirs(outputdir, exist_ok=True)
    if not args.maxnewtokens is None:
        training_config["max_seq_length"]=args.maxnewtokens
    modelname = training_config["model_path"]

    
    main(modelname, args.modeldir, args.dataset, outputdir, maxtokens=training_config["max_seq_length"] + args.margintokens, sampling_method=args.sampling, maxsamples=args.maxsamples)
