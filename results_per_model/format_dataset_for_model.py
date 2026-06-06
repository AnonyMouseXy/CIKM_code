import argparse
import os 
from transformers import AutoTokenizer
import sys
sys.path.append("../evaluation")
from evaluate_utils import infer_on_model_greedy, is_file_available, prepare_the_data, save_file, generate_raw_output_df
from models_formatting import formatting_question, hf_token
import pandas as pd

def format(tokenizer, formatting_func, datapath, outputpath):
    df_data = pd.read_json(datapath, lines=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    df_data["formatted_question"] = df_data.apply(formatting_func, axis=1)
    df_data["input_ids"] = df_data["formatted_question"].apply(lambda x: tokenizer([x], return_tensors="pt", return_attention_mask=False)["input_ids"].tolist()[0])
    df_data["groundtruth_output_tokens"] = df_data["output"].apply(lambda x: tokenizer([x], return_tensors="pt", return_attention_mask=False)["input_ids"].tolist()[0])
    df_data["groundtruth_len"] = df_data['groundtruth_output_tokens'].apply(len)
    df_data.to_json(outputpath, orient="records", lines=True)
    return 

if __name__=="__main__": 
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str)

    args = parser.parse_args()
    
    tokenizer = AutoTokenizer.from_pretrained(args.model, token=hf_token)
    formatting_func = formatting_question(args.model)
    outputdir = os.path.join(args.model.split("/")[-1], "datasets_formatted")
    data_path = "../datasets"
    for task in os.listdir(data_path):
        for dataset in os.listdir(os.path.join(data_path, task)):
            if not os.path.isdir(os.path.join(outputdir, task, dataset)): 
                path = os.path.join(data_path, task, dataset)
                if os.path.isdir(path):
                    os.makedirs(os.path.join(outputdir, task, dataset))
                    for f in os.listdir(path):
                        datasetpath = os.path.join(data_path, task, dataset, f)
                        outputpath = os.path.join(outputdir, task, dataset, f)
                        format(tokenizer, formatting_func, datasetpath, outputpath)
            else: 
                print(f"{os.path.join(outputdir, task, dataset)} already exists, check that files were formatted")
