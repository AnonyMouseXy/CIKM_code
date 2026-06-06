import sys, os
sys.path.append("../results_per_model")
from models_formatting import hf_token
import argparse 
from transformers import AutoModelForCausalLM
from evaluate_utils import infer_on_model_greedy
import pandas as pd 
import torch

def from_list_to_infer_format(input_ids):
    return torch.tensor([input_ids])

def generate(model,dataset_path, output_file,  max_token_generation, max_samples, margintokens):
    df = pd.read_json(dataset_path, lines=True)
    print(df.info())
    if not max_samples is None and max_samples < len(df) :
        df = df.head(max_samples)
        print(df)
    greedy_config = {
        "num_beams":1, 
        "do_sample":False,
    }
    df["greedy_for_accuracy"] = df.apply((lambda x: infer_on_model_greedy(from_list_to_infer_format(x["input_ids"]), model, greedy_config, x["groundtruth_len"]+margintokens)), axis=1)
    if not max_token_generation is None:
        df[f"greedy_{max_token_generation}"] = df.apply((lambda x: infer_on_model_greedy(from_list_to_infer_format( x["input_ids"]), model, greedy_config, max_token_generation)), axis=1)
    
    df.to_json(output_file, orient="records", lines=True)
    



if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modeldir", type=str)
    parser.add_argument("--outputdir", type=str)
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--maxnewtokens", type=int, default=None)
    parser.add_argument("--margintokens", type=int, default=0, help="number of tokens to add to the groundtruth length in order to be sure to generate the full answer")
    parser.add_argument('--maxsamples', type=int, default=None)
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.modeldir, token=hf_token)
    os.makedirs(args.outputdir, exist_ok=True)
    if os.path.isdir(args.dataset):
        for f in os.listdir(args.dataset):
            print(f"generating for {os.path.join(args.dataset, f)}")
            generate(model, os.path.join(args.dataset, f), os.path.join(args.outputdir, f), args.maxnewtokens, args.maxsamples, args.margintokens)
    elif os.path.isfile(args.dataset):
        generate(model, args.dataset, os.path.join(args.outputdir, args.dataset.split("/")[-1]), args.maxnewtokens, args.maxsamples, args.margintokens)
