import argparse
import pandas as pd
from transformers import AutoTokenizer
hf_token = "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"

def add_text(dico, key, tokenizer):
    dico["text"] = tokenizer.decode(dico[key], skip_special_tokens=True)
    return dico

def decode_generated_tokens(model, datafile, column="greedy_for_accuracy", output_tokens_key="generated_tokens"):
    tokenizer = AutoTokenizer.from_pretrained(model, token=hf_token)
    df = pd.read_json(datafile, lines=True)
    df[column] = df[column].apply(lambda x: add_text(x, output_tokens_key, tokenizer))
    df.to_json(datafile, orient="records", lines=True)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datafile", type=str)
    parser.add_argument("--model", type=str)
    parser.add_argument("--column", type=str, default="greedy_for_accuracy")
    parser.add_argument("--output_tokens_key", type=str, default="generated_tokens")
    args = parser.parse_args()
    decode_generated_tokens(args.model, args.datafile, args.column, args.output_tokens_key)