import os
import pandas as pd

def clean(dico):
    return {"text": dico["text"]}
for fam in os.listdir():
    print(fam)
    if os.path.isdir(fam):
        for mod in os.listdir(fam):
            print(mod)
            df = pd.read_json(os.path.join(fam, mod), lines=True)
            df["greedy"] = df["greedy"].apply(clean)
            print(df.iloc[0]["greedy"])
            df.to_json(os.path.join(fam, mod), orient="records", lines=True)