import argparse, os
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

len_answer_by_yes_or_no = len("Answer the question by \"Yes.\" or \"No.\".")

def get_dataset(dataset, modelname, maxsamples):
    df = pd.read_json(dataset, lines=True)
    if not (maxsamples is None) and maxsamples < len(df):
        df = df.head(maxsamples)
    if "Answer the question by \"Yes.\" or \"No.\"."    in df["input"].iloc[0]:
        df["input"] = df["input"].apply(lambda x: x[:-len_answer_by_yes_or_no])
    format_question = formatting_question(modelname)
    df["formatted"] = df.apply(format_question, axis=1)
    if "Question: " in df["formatted"].iloc[0]:
        df["formatted_missing_question"] = df["formatted"].apply(lambda x: x.split("Question: ")[0]+"Question:")
    else:
        df["formatted_missing_question"] = df["formatted"].apply(lambda x: ". ".join(x.split(".")[:-1])+". ")
    print(df["formatted_missing_question"].iloc[0])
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
        #"generated_tokens": list(output.outputs[0].token_ids),
        "proba_of_generation": exp(output.outputs[0].cumulative_logprob),
        #"prompt": output.prompt,
        #"prompt_logprobs": get_serializable_logprob(output.prompt_logprobs),
        #"logprobs": get_serializable_logprob(output.outputs[0].logprobs),
    }


def generate(llm, lora_request, df, sampling_params, sampling_method, outputfile):
    res = llm.generate(
        list(df["formatted_missing_question"]),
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


def main(modelname, modeldir, dataset_path, maxtokens, sampling_method, maxsamples):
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
    
    
    df = get_dataset(dataset_path, modelname, maxsamples)
    lorapath = os.path.join(modeldir, "model")
    lora_request = LoRARequest("ft", 1, lorapath)
    outputdir =  os.path.join(modeldir, "evaluation/model")
    outputfile = os.path.join(outputdir, f"{os.path.basename(dataset_path)[:-len(".json")]}_missingquestion_{sampling_method}.json")
    generate(llm, lora_request, df, sampling_params, sampling_method, outputfile)
    


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modeldir", type=str, help='the modeldir ending in the date')
    parser.add_argument("--dataset", type=str, help="the dataset not formatted")
    parser.add_argument("--margintokens", type=int, default=0, help="number of tokens to add to the groundtruth length in order to be sure to generate the full answer")
    parser.add_argument('--maxsamples', type=int, default=None)
    parser.add_argument("--sampling", type=str, default="greedy")
    parser.add_argument("--maxnewtokens", type=int, default=None, help="Set the value of max_seq_length if it doesn't exists")     
    args = parser.parse_args()
    #os.environ["VLLM_ATTENTION_BACKEND"] = "XFORMERS"
    os.environ["CUDA_LAUNCH_BLOCKING"]="1"
    training_config = yaml.load(open(os.path.join(args.modeldir, "..", "training_config.yaml"), "r"), Loader=yaml.FullLoader)
    print(training_config)
    
    if not args.maxnewtokens is None:
        training_config["max_seq_length"]=args.maxnewtokens
    modelname = training_config["model_path"]

    
    main(modelname, args.modeldir, args.dataset, maxtokens=training_config["max_seq_length"] + args.margintokens, sampling_method=args.sampling, maxsamples=args.maxsamples)
