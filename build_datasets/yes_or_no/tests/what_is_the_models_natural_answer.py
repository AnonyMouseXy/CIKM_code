import argparse
import sys
import pandas as pd
sys.path.append("..")
from yes_or_no_generate_from_format import get_questions_from_cladder, get_format, from_format_to_func
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.append("../../../evaluation")
from evaluate_utils import infer_on_model_greedy, prepare_the_data, is_file_available, save_results
sys.path.append("../../../results_per_model")
from models_formatting import formatting_question, hf_token, list_of_models
import os 
import numpy as np


def from_format_to_samples(formatname, nbsamples):
    df = pd.read_json("../../data_from_Cladder/questions_with_meta.json").sample(nbsamples)
    df["results"] = df.apply(from_format_to_func(get_format(formatname, "../yes_or_no_formats.json")), axis=1)
    return pd.DataFrame(list(df["results"]))


def test(modelname, format_name, nbsamples, maxlen):
    df = from_format_to_samples(format_name, nbsamples)
    tokenizer = AutoTokenizer.from_pretrained(modelname, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(modelname, token=hf_token)
    greedy_config = {
        "do_sample": False,
        "top_p": None,
        "temperature": None,
    }
    df = prepare_the_data(df, tokenizer, formatting_question(modelname))
    to_save = []
    for i, row in df.head(10).iterrows():
        print(dict(row))
        res = infer_on_model_greedy(row["input_ids"], model, greedy_config, maxlen)
        
        res["generated_output"] = tokenizer.decode(res["generated_tokens"])
        res["average_proba"] = float(np.power(res["proba_of_generation"], 1/len(res["generated_tokens"])))
        print(res)
        print("##############")
        to_save.append({**row, **res})
    output_dir = os.path.join("results_natural_answers", format_name)
    os.makedirs(output_dir, exist_ok=True)
    save_results(pd.DataFrame(to_save), is_file_available(os.path.join(output_dir, modelname.split("/")[-1] + "_yes_or_no_" + format_name + ".json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", type=str)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--nbsamples", type=int, default=10)
    parser.add_argument("--maxlen", type=int, default=100)
    args = parser.parse_args()

    if args.model is None:
        for m in list_of_models: 
            test(m, args.format, args.nbsamples, args.maxlen)
    else: 
        test(args.model, args.format, args.nbsamples, args.maxlen)
