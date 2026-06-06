import argparse
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import sys
sys.path.append("..")
from evaluate_utils import infer_on_model_greedy, is_file_available, prepare_the_data, save_file, generate_raw_output_df
#hf_token = 
sys.path.append("../..")
from CausallyReasoningData import formatting_question

def greedy_yes_or_no_metric(row):
    


def evaluate(modelname, df, outputfile_greedy, outputfile_greedylimited):
    
    # infer on model
    greedy_config = {
        "num_beams":1, 
        "do_sample":False,
    }
    df_eval["greedy"] = df_eval["tokenized"].apply((lambda x: infer_on_model_greedy(x["input_ids"], model, greedy_config, 100)))
    print(df_eval)
    # save results
    df_res, k = generate_raw_output_df(model, tokenizer, df_eval, infer_on_model_greedy, greedy_config)
    save_file(df_res, "test1.json")
    save_file(df_eval, "test2.json")



def generate_text(modelname, data_file, outputfile, generation_func):
    """generates the text
    generation_func: row, model -> res_dict"""
    # prepare data
    tokenizer = AutoTokenizer.from_pretrained(modelname)
    data_df = pd.read_json(data_file, lines=True)
    df_eval = prepare_the_data(data_df, tokenizer, formatting_question(modelname))
    # load model
    model = AutoModelForCausalLM.from_pretrained(modelname)
    df_res = df_eval["tokenized"].apply((lambda row: generation_func(row, model)), axis=1)
    # clean the file in order to make it serializable? 
    
    return df_res 



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modeldir", type=str)
    parser.add_argument("--model", type=str, default=None)
    #parser.add_argument("--split", type=str, default="validation")
    args = parser.parse_args()
    if args.model is None:
        args.model = os.path.join(args.modeldir, "model")
    os.makedirs(os.path.join(args.modeldir, "evaluation"), exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(args.model)
   
    for split in ["test", "train", "validation"]:
        df = pd.read_json(f"../datasets/yes_or_no/simple/{split}_yes_or_no_simple.json", lines=True)

        outputfile_greedy = os.path.join(args.modeldir, "evaluation", "eval_yes_or_no_simple_greedy_{split}.json")

        
        outputfile_greedy_limited = is_file_available(args.modeldir + f"/eval_yes_or_no_simple_greedylimited_{split}.json")
