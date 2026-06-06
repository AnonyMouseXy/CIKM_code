import argparse
import pandas as pd
from datetime import datetime
import json

"""en fait il fallait juste faire un groupby"""

global_keys = { 'gfa_accuracy',
       'greedy_for_accuracy_step1', 'greedy_for_accuracy_query_type',
       'greedy_for_accuracy_step2', 'greedy_for_accuracy_step3',
       'greedy_for_accuracy_step5', 'greedy_for_accuracy_end',
       'greedy_for_accuracy_answer'}

def prepare_the_cladder_data(df):
    df_questions = df.merge(pd.read_json("../build_datasets/data_from_Cladder/questions_with_meta.json"), left_on="source_id", right_on="question_id")
    df_questions["story_id"] = df_questions["meta"].apply(lambda x: x["story_id"])
    df_questions["query_type"] = df_questions["meta"].apply(lambda x: x["query_type"])
    df_stories = pd.read_csv("../build_datasets/data_from_Cladder/story_distribution.csv")
    df_merge = pd.merge(df_questions, df_stories, on="story_id")
    df_merge["rung"] = df_merge["meta"].apply(lambda x: x["rung"])
    return df_merge

def generate_table_per_rung(df, key):
    """"""
    result = {}
    for rung in range(1, 4):
        print(key, rung)
        df_rung = df.loc[df["rung"]==rung]
        result[rung] = float(df_rung[key].mean())
    return result

def generate_table_per_query_type(df, key):
    result = {}
    for query_type in df["query_type"].unique():
        df_query_type = df.loc[df["query_type"]==query_type]
        result[query_type] = float(df_query_type[key].mean())
    return result

def generate_table_per_story_assignation(df, key):
    result = {}
    for assignation in df["assignation"].unique():
        df_assignation = df.loc[df["assignation"]==assignation]
        result[assignation] = float(df_assignation[key].mean())
    return result

def generate_table(df, keys, function, arg_key):
    """where arg_key corresponds to the key to group by"""
    result = {}
    for k in keys:
        result[k] = function(df, k)
    result["distribution"] = df[arg_key].value_counts().to_dict()
    return result

def analyze(inputfile, resultfile):
    df = pd.read_json(inputfile, lines=True)
    keys = set(df.columns).intersection(global_keys)
    df = prepare_the_cladder_data(df)
    result_rung = generate_table(df, keys, generate_table_per_rung, "rung")
    result_assignation = generate_table(df, keys, generate_table_per_story_assignation, "assignation")
    result_query_type = generate_table(df, keys, generate_table_per_query_type, "query_type")
    result = {
        "file": inputfile,
        "datetime": datetime.now().strftime("%Y-%m-%d"),
        "rung": result_rung,
        "assignation": result_assignation,
        "query_type": result_query_type,
    }
    print(result)
    with open(resultfile, "a+") as f:
        json.dump(result, f, indent=4)
        f.write("\n")

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputfile", type=str)
    parser.add_argument("--outputfile", type=str)

    args = parser.parse_args()
    analyze(args.inputfile, args.outputfile)