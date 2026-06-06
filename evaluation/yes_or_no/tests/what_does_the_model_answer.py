import argparse
import sys
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.append("../..")
from evaluate_utils import infer_on_model_greedy, prepare_the_data, is_file_available, save_results
sys.path.append("../../../results_per_model")
from models_formatting import formatting_question, hf_token
import os 
import numpy as np
def test(modelname):
    df = pd.read_json("../../../datasets/yes_or_no/simple/test_yes_or_no_simple.json", lines=True)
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
        res = infer_on_model_greedy(row["input_ids"], model, greedy_config, 100)
        
        res["generated_output"] = tokenizer.decode(res["generated_tokens"])
        res["average_proba"] = float(np.power(res["proba_of_generation"], 1/len(res["generated_tokens"])))
        print(res)
        print("##############")
        to_save.append({**row, **res})
    save_results(pd.DataFrame(to_save), is_file_available(os.path.join("results_what_does", "yes_or_no_greedy"+modelname.split("/")[-1]+".json")))
    return 

if __name__ == "__main__":
    test(modelname=sys.argv[1])
