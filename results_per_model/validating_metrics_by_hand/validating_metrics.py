import argparse
import pandas as pd
import json

def compare_output_to_groundtruth(row):
    print("#### Original output")
    print(row["output"])
    print("### Generated output")
    print(row["greedy"]["text"])
    correct = ""
    while correct != "y" and correct != "n":
        correct = input(f"Is the answer correct? (y/n): ").strip().lower()
        if correct == "y":
            return True
        elif correct == "n":
            return False
        else:
            print("Please enter 'y' or 'n'.")

def check_validity_of_metric(comparison, gfa_correctness):
    if comparison and gfa_correctness=="true":
        return True
    elif (not comparison) and gfa_correctness=="false":
        return True
    elif gfa_correctness=="nan" and  (not comparison):
        print("nan")
        return True
    input("The metric is not valid in this case")
    return False

def evaluate(file, nbsamples, false_answer_only=False):
    df = pd.read_json(file, lines=True)
    if false_answer_only:
        df = df.loc[df["gfa_correctness"]!="true"]
    res = []
    sum = 0
    cpt=0
    for i, row in df.sample(nbsamples).iterrows():
        print(cpt)
        cpt+=1
        d = {"id": row["source_id"]}
        d["comparison"] = compare_output_to_groundtruth(row)
        d["validity"] = check_validity_of_metric(d["comparison"], row["gfa_correctness"])
        if not d["validity"]:
            print("The metric is not valid. Please redo to check if it is a mistake")
            input("Press enter to continue")
            d["comparison"] = compare_output_to_groundtruth(row)
            d["validity"] = check_validity_of_metric(d["comparison"], row["gfa_correctness"])
        print("validity: ", d["validity"])
        res.append(d.copy())
        if d["validity"]:
            sum += 1
    
    print(f"Validity ratio: {sum/nbsamples}")
    with open("recap_validity.jsonl", "a+") as f:
        json.dump({
            "file": file,
            "validity_ratio": sum/nbsamples,
            "nbsamples": nbsamples,
            "details": res,
        }, f)
        f.write("\n")


    
if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=str)
    parser.add_argument("--nbsamples", type=int)
    args = parser.parse_args()
    evaluate(args.file, args.nbsamples)