import pandas as pd
import sys 
import json
from transformers import AutoTokenizer

"""
Oui et non avec Llama

"""
def decode_generated_tokens(d, tokenizer, key="generated_tokens"):
    if not "text" in d.keys():
        d["text"]=tokenizer.decode(d[key])
    return d

def is_correct(groundtruth, s):
    if "Yes" in s:
        res = "Yes."==groundtruth
    elif "No" in s: 
        res= "No."==groundtruth
    else:
        return "nan"
    if res:
        return "true"
    else : return "false"
def from_correctness_to_accuracy(correct):
    if correct =="nan" or correct=="false":
        return 0
    else: 
        return 1


def evaluate(file, generation_key="generated"):
    df = pd.read_json(file, lines=True).head(891)
    df["gfa_correctness"] = df.apply((lambda row: is_correct(row["output"], row[generation_key]["text"])), axis=1)
    df["gfa_accuracy"]=df["gfa_correctness"].apply(from_correctness_to_accuracy)
    df.to_json(file, orient="records", lines=True)
    print(f"The accuracy is of {df['gfa_accuracy'].mean()}")
    print(df["gfa_correctness"].value_counts())
    vc  = df["gfa_correctness"].value_counts()
    if "nan" in vc.keys():
        nan = vc["nan"]
    else :
        nan=0
    with open("recap_accuracy_yes_or_no.json", "a+") as f:
        json.dump({"file": file, "accuracy": df["gfa_accuracy"].mean(), "notananswer": int(nan)}, f)
        f.write("\n")
    


if __name__ == "__main__":
    evaluate(file=sys.argv[1], generation_key=sys.argv[2])
