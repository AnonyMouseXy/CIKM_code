import pandas as pd
import numpy as np

def get_dico_prop_yes(group):
    mean_to_val2 = {}
    for val, frame in group:
        moy = round(abs(frame.output_num.mean()), 3)
        if moy not in mean_to_val2:
            mean_to_val2[moy] = []
        mean_to_val2[moy].append(len(frame))
    return mean_to_val2

def get_group_analysis_dataframe_from_mean_to_val(mean_to_val2):
    group_analysis = []
    for key in mean_to_val2:
        group_analysis.append({
            "proportion of yes": key,
            "nb of pairs (graph, query)": len(mean_to_val2[key]),
            "number_of_single_questions": mean_to_val2[key].count(1), 
            "total nb of questions": np.array(mean_to_val2[key]).sum(),
        })
    return pd.DataFrame(group_analysis).sort_values(by="proportion of yes")

def get_hist_distribution_prop_of_yes(datapath, outputpath, title):
    df = pd.read_json(datapath, lines=True)
    df["output_num"]= df["output"].apply(lambda x: 1 if x == "Yes." else 0)
    group  = df.groupby(["question", "background"])
    mean_to_val = get_dico_prop_yes(group)
    gdf = get_group_analysis_dataframe_from_mean_to_val(mean_to_val)
    gdf.plot(x="proportion of yes", y=["total nb of questions", "nb of pairs (graph, query)"], kind="bar", title=title).get_figure().savefig(outputpath)

if __name__ == "__main__":
    get_hist_distribution_prop_of_yes("/home/aptikal/helmersf/Documents/LLM_projects/CausallyReasoningLLMs/results_per_model/Llama-3.2-3B-Instruct/ft_yes_or_no_simple2/qlora_12/exp1/2025-04-29_11-20-56/evaluation/masked_tokens/train_yes_or_no_simple2.json", "hist_bias_training_yes_or_no_simple2.jpg", "The proportion of yes per pairs (graph, query) in the training set")
    get_hist_distribution_prop_of_yes("/home/aptikal/helmersf/Documents/LLM_projects/CausallyReasoningLLMs/results_per_model/Llama-3.2-3B-Instruct/ft_yes_or_no_simple2/qlora_12/exp1/2025-04-29_11-20-56/evaluation/masked_tokens/validation_yes_or_no_simple2.json", "hist_bias_validation_yes_or_no_simple2.jpg", "The proportion of yes per pairs (graph, query) in the validation set")