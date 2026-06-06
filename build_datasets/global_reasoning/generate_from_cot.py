import argparse
import pandas as pd
import sys
import logging
from sklearn.model_selection import train_test_split
import os

def get_format(format_name):
    df = pd.read_json("templates/CoT.json")
    return df.loc[df["name"]==format_name].iloc[0]

def match_query_type(s):
    match s: 
        case "correlation":
            return "a correlation problem"
        case "exp_away":
            return "an explaining away question"
        case "marginal":
            return "a marginal probabilities question"
        case "ate":
            return "an average treatment effect (ATE) problem"
        case "backadj":
            return "an adjustment set problem"
        case "collider_bias":
            return "a collider bias problem"
        case "det-counterfactual":
            return "a counterfactual query"
        case "ett":
            return "an effect on the treated (ETT) problem" #could be replaced by ATT
        case "nde":
            return "a natural direct effet (NDE) problem"
        case "nie":
            return "a natural indirect effect (NIE) problem"

def modify_query(s, format_dict): 
    if "change_query" in format_dict.keys() and format_dict["change_query"]=="yes":
        return match_query_type(s)
    else:
        return "a " + s
def modifify_answer(s, format_dict):
    if "change_answer" in format_dict.keys() and format_dict["change_answer"]=="Yes.":
        return lambda x: "Yes." if x=="yes" else "No."
    else:
        return lambda x: x
    
def format_to_cot(format_dict, row):
    return {
        "input": format_dict["input"].format(
            background=row["background"],
            given_info=row["given_info"],
            question=row["question"]
        ), 
        "output": format_dict["output"].format(
            step0=row["reasoning"]["step0"],
            step1=row["reasoning"]["step1"],
            step2=row["reasoning"]["step2"],
            step3=row["reasoning"]["step3"],
            step4=row["reasoning"]["step4"],
            step5=row["reasoning"]["step5"],
            query_type=modify_query(row["query_type"], format_dict),
            answer=row["answer"],
            end=row["reasoning"]["end"] # comment this line when needed 
        ), 
        "system_prompt": format_dict["system_prompt"],
        "source_id": row["question_id"],
        
    }

def get_questions_from_cladder():
    df_questions = pd.read_json("../data_from_Cladder/questions_with_meta.json")
    df_questions["story_id"] = df_questions["meta"].apply(lambda x: x["story_id"])
    df_questions["query_type"] = df_questions["meta"].apply(lambda x: x["query_type"])
    df_stories = pd.read_csv("../data_from_Cladder/story_distribution.csv")
    df_merge = pd.merge(df_questions, df_stories, on="story_id")
    return df_merge

def generate_the_split(df_merge):
    """df_merge contains "final_result" """
    prop_split_train = (0.8 - df_merge.value_counts("assignation", normalize=True)["train"])/ df_merge.value_counts("assignation", normalize=True)["split"]
    prop_split_test = (0.1 - df_merge.value_counts("assignation", normalize=True)["test"])/  df_merge.value_counts("assignation", normalize=True)["split"]
    prop_split_validation = (0.1 - df_merge.value_counts("assignation", normalize=True)["validate"]) /  df_merge.value_counts("assignation", normalize=True)["split"]

    assert abs(prop_split_test + prop_split_train + prop_split_validation -1) < 1e-5

    # 4. split the data that was planned to be splitted
    df_split = df_merge.loc[df_merge.assignation=="split"]
    logging.debug(f"{len(df_split)=}, {len(df_split)*(prop_split_test+prop_split_validation)=}")
    logging.debug(df_split["query_type"].value_counts())
    try:
        df_split_train, df_split_tmp = train_test_split(df_split, test_size=prop_split_test+prop_split_validation, stratify=df_split["query_type"])
    except:
        logging.info("If there are problems with the stratifying, then we don't stratify")
        df_split_train, df_split_tmp = train_test_split(df_split, test_size=prop_split_test+prop_split_validation)
    try:
        df_split_test, df_split_validation = train_test_split(df_split_tmp, test_size=prop_split_validation/(prop_split_test+prop_split_validation), stratify=df_split_tmp["query_type"])
    except:
        logging.info("If there are problems with the stratifying, then we don't stratify")
        df_split_test, df_split_validation = train_test_split(df_split_tmp, test_size=prop_split_validation/(prop_split_test+prop_split_validation))
    return df_split_train, df_split_test, df_split_validation

def save_result(filename, df_to_save):
    df_to_save.to_json(filename, orient="records", lines=True)

def create(format_name):
    datasetdir = f"../../datasets/CoT/{format_name}/"
    os.makedirs(datasetdir, exist_ok=True)
    task_name = f"CoT_{format_name}"
    df_merge = get_questions_from_cladder()
    formatting =  get_format(format_name)

    df_merge.dropna(subset="reasoning", axis=0, inplace=True)
    df_merge["final_result"] = df_merge.apply((lambda row: format_to_cot(formatting, row)), axis=1)
    df_merge["final_result_input"] = df_merge["final_result"].apply(lambda x: x["input"])
    df_merge.drop_duplicates(subset="final_result_input", inplace=True)
    print(f"There are {df_merge.final_result_input.nunique()} unique inputs")

    df_split_train, df_split_test, df_split_validation = generate_the_split(df_merge)

    save_result(datasetdir+"/train_"+task_name+".json", pd.concat([df_merge.loc[df_merge.assignation=="train"], df_split_train]).final_result)
    save_result(datasetdir+"/test_"+task_name+".json", pd.concat([df_merge.loc[df_merge.assignation=="test"], df_split_test]).final_result)
    save_result(datasetdir+"/validation_"+task_name+".json", pd.concat([df_merge.loc[df_merge.assignation=="validate"], df_split_validation]).final_result)
    print(f"results saved in {datasetdir}")
    return


if __name__=="__main__":
    create(format_name=sys.argv[1])
