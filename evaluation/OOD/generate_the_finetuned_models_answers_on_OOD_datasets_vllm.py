import os, sys
import yaml
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
import pandas as pd
from math import exp
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), "../../results_per_model"))
from models_formatting import formatting_question


root_dir = "../.."
modelfiles = {
    "Llama-3.1-8B ft_yes_or_no_simple2": "results_per_model/Llama-3.1-8B-Instruct/ft_yes_or_no_simple2/qlora_12/exp1/2025-04-02_09-41-07",
    "Llama-3.1-8B ft_CoT_steps_v2": "results_per_model/Llama-3.1-8B-Instruct/ft_CoT_steps_v2/qlora_12/exp1/2025-04-10_19-24-47",
    "Llama-3.2-1B ft_yes_or_no_simple2 ": "results_per_model/Llama-3.2-1B-Instruct/ft_yes_or_no_simple2/qlora_12/exp1/2025-04-29_11-19-58",
    "Llama-3.2-1B ft_CoT_steps_v2": "results_per_model/Llama-3.2-1B-Instruct/ft_CoT_steps_v2/qlora_12/exp1/2025-04-28_14-41-25",
    "Llama-3.2-3B ft_yes_or_no_simple2": "results_per_model/Llama-3.2-3B-Instruct/ft_yes_or_no_simple2/qlora_12/exp1/2025-04-29_11-20-56",
    "Llama-3.2-3B ft_CoT_steps_v2": "results_per_model/Llama-3.2-3B-Instruct/ft_CoT_steps_v2/qlora_12/exp1/2025-04-28_14-51-22",
}


def get_dataset(dataset, modelname, maxsamples=None):
    df = pd.read_json(dataset, lines=True)
    if not (maxsamples is None) and maxsamples < len(df):
        df = df.head(maxsamples)
    format_question = formatting_question(modelname)
    df["formatted"] = df.apply(format_question, axis=1)
    return df


def get_sampling_params(sampling):
    match sampling:
        case "greedy":
            return SamplingParams(n=1, temperature=0)
        case _:
            raise NotImplementedError()


def get_serializable_logprob(log_prob_list):
    return [{k: {
        "logprob": v.logprob,
        "rank": v.rank,
        "decoded_token": v.decoded_token,
    } for k, v in val.items()} for val in log_prob_list]


def get_serializable_output_one_beam(output):
    return {
        "text": output.outputs[0].text,
        "generated_tokens": list(output.outputs[0].token_ids),
        "proba_of_generation": exp(output.outputs[0].cumulative_logprob),
        "logprobs": get_serializable_logprob(output.outputs[0].logprobs),
    }


def generate(llm, lora_request, df, sampling_params, sampling_method, outputfile):
    res = llm.generate(
        list(df["formatted"]),
        sampling_params=sampling_params,
        lora_request=lora_request,
    )
    print("generation done successfully")
    df["vllm_result"] = res
    df["formatted_question"] = df["vllm_result"].apply(lambda x: x.prompt)
    df[sampling_method] = df["vllm_result"].apply(lambda x: get_serializable_output_one_beam(x))
    final_df = df[["input", "output", "system_prompt", "id", "formatted_question", sampling_method]]
    final_df.to_json(outputfile, lines=True, orient="records")


def run_generation(modelname, model_path, datapath, sampling_method="greedy", maxsamples=None):
    training_config = yaml.load(
        open(os.path.join(model_path, "..", "training_config.yaml"), "r"),
        Loader=yaml.FullLoader,
    )
    base_modelname = training_config["model_path"]
    maxtokens = training_config["max_seq_length"]

    llm = LLM(
        model=base_modelname,
        enable_lora=True,
        enforce_eager=False,
        max_seq_len_to_capture=1024,
        task="generate",
    )
    lora_request = LoRARequest("ft", 1, os.path.join(model_path, "model"))

    sampling_params = get_sampling_params(sampling_method)
    sampling_params.max_tokens = maxtokens
    sampling_params.logprobs = 1

    safe_modelname = modelname.replace(" ", "_").replace("/", "_")
    outputdir = os.path.join(os.path.dirname(__file__), "results", safe_modelname)
    os.makedirs(outputdir, exist_ok=True)

    if os.path.isdir(datapath):
        for file in os.listdir(datapath):
            df = get_dataset(os.path.join(datapath, file), base_modelname, maxsamples)
            outputfile = os.path.join(outputdir, f"{os.path.basename(file)[:-len('.json')]}_{sampling_method}.json")
            generate(llm, lora_request, df, sampling_params, sampling_method, outputfile)
    else:
        df = get_dataset(datapath, base_modelname, maxsamples)
        outputfile = os.path.join(model_path,"evaluation", "model", f"{os.basename(datapath)[:-len('.jsonl')]}_{sampling_method}.jsonl")
        generate(llm, lora_request, df, sampling_params, sampling_method, outputfile)

    del llm
    torch.cuda.empty_cache()


if __name__ == "__main__":
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    dataset_path = sys.argv[1]
    for modelname, modeldir in modelfiles.items():
        print(f"Running generation for {modelname}")
        run_generation(modelname, os.path.join(root_dir, modeldir), dataset_path)
