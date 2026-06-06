import pandas as pd
import logging 
from sklearn.model_selection import train_test_split

def recase(answer):
    if answer == "no":
        return "No."
    elif answer == "yes":
        return "Yes."

def instruction_formatting_simple(row):
    return {
        "input": row["background"] + " " + row["given_info"] + " " + row["question"] + " Answer by yes or no.",
        "output": row["answer"],
        "source_id": row["question_id"], 
        "system_prompt": "You are an expert in causality." 
    }

def save_result(filename, df_to_save):
    df_to_save.to_json(filename, orient="records", lines=True)

def create():
    datasetfile = "../../datasets/yes_or_no/simple/"
    task_name = "yes_or_no_simple"
    df_questions = pd.read_json("../data_from_Cladder/questions_with_meta.json")
    df_questions["story_id"] = df_questions["meta"].apply(lambda x: x["story_id"])
    df_questions["query_type"] = df_questions["meta"].apply(lambda x: x["query_type"])
    df_stories = pd.read_csv("../data_from_Cladder/story_distribution.csv")
    df_merge = pd.merge(df_questions, df_stories, on="story_id")
    df_merge["final_result"] = df_merge.apply(instruction_formatting_simple, axis=1)

    df_merge["final_result"] = df_merge.apply(instruction_formatting_simple, axis=1)
    df_merge["final_result_input"] = df_merge["final_result"].apply(lambda x: x["input"])
    df_merge.drop_duplicates(subset="final_result_input", inplace=True)
    print(f"There are {df_merge.final_result_input.nunique()} unique inputs")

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


    save_result(datasetfile+"/train_"+task_name+".json", pd.concat([df_merge.loc[df_merge.assignation=="train"], df_split_train]).final_result)
    save_result(datasetfile+"/test_"+task_name+".json", pd.concat([df_merge.loc[df_merge.assignation=="test"], df_split_test]).final_result)
    save_result(datasetfile+"/validation_"+task_name+".json", pd.concat([df_merge.loc[df_merge.assignation=="validate"], df_split_validation]).final_result)

if __name__ == "__main__":
    create()