import os
import pandas as pd



source_dir  = "data_from_Clear"
output_dir = "../datasets/clear_for_training/super_basic"
os.makedirs(output_dir, exist_ok=True)
train = []
test = []
for f in os.listdir(source_dir):
    df = pd.read_json(os.path.join(source_dir, f), lines=True)
    df["input"] = df.apply(lambda x:  x["description"] + " " + x["question"], axis=1)
    df["output"] = df["answer"].apply(lambda x: str(x))
    df["source_file"] = f
    df["system_prompt"] = "You are an expert in causality."
    df.drop(columns=["description", "question", "answer"], inplace=True)
    taille = len(df)
    train_size = int(0.8 * taille)
    test_size  = taille - train_size
    train.append(df.iloc[:train_size])
    test.append(df.iloc[train_size:])
train_df = pd.concat(train).reset_index(drop=True)
train_df.to_json(os.path.join(output_dir, "train_clear_basic.json"), lines=True, orient="records")
test_df  = pd.concat(test).reset_index(drop=True)
test_df.to_json(os.path.join(output_dir, "test_clear_basic.json"), lines=True, orient="records")
