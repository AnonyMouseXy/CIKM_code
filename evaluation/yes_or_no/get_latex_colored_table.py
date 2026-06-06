import os, sys
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import matplotlib as mpl

#for f in ../../results_per_model/baselines/yes_or_no/*/* ; do  echo "\"$(basename "$f" .json)\" : \"$f\","; done
nbdigits = 2
print_value_count=False
modelfiles_baselines = {
    "Llama-2-13b-chat-hf" : "../../results_per_model/baselines/yes_or_no/meta-llama/Llama-2-13b-chat-hf.json",
    "Llama-3.1-8B-Instruct" : "../../results_per_model/baselines/yes_or_no/meta-llama/Llama-3.1-8B-Instruct.json",
    "Llama-3.2-1B-Instruct" : "../../results_per_model/baselines/yes_or_no/meta-llama/Llama-3.2-1B-Instruct.json",
    "Llama-3.2-3B-Instruct" : "../../results_per_model/baselines/yes_or_no/meta-llama/Llama-3.2-3B-Instruct.json",
    "Mistral-7B-Instruct-v0.3" : "../../results_per_model/baselines/yes_or_no/mistralai/Mistral-7B-Instruct-v0.3.json",
    "Qwen2-1.5B-Instruct" : "../../results_per_model/baselines/yes_or_no/Qwen/Qwen2-1.5B-Instruct.json",
    "Qwen2-7B-Instruct" : "../../results_per_model/baselines/yes_or_no/Qwen/Qwen2-7B-Instruct.json",
    "Qwen2.5-14B-Instruct" : "../../results_per_model/baselines/yes_or_no/Qwen/Qwen2.5-14B-Instruct.json",
    "gpt4o": "../../results_per_model/baselines/yes_or_no/openai/gpt-4o.json",
    "gpt4o + clever prompting": "../../results_per_model/baselines/yes_or_no/openai/gpt-4o_with_CoT.json",
    "deepseek-math-7b-instruct" : "../../results_per_model/baselines/yes_or_no/deepseek-ai/deepseek-math-7b-instruct.json",
    "DeepSeek-R1-Distill-Llama-8B" : "../../results_per_model/baselines/yes_or_no/deepseek-ai/DeepSeek-R1-Distill-Llama-8B.json",
    "DeepSeek-R1-Distill-Qwen-1.5B" : "../../results_per_model/baselines/yes_or_no/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B.json",
    "DeepSeek-R1": "/home/aptikal/helmersf/Documents/LLM_projects/CausallyReasoningLLMs/results_per_model/baselines/yes_or_no/deepseek-ai/deepseek-reasoner.json",
    "Llama-3.1-8B ft_yes_or_no_simple2": "/home/aptikal/helmersf/Documents/LLM_projects/CausallyReasoningLLMs/results_per_model/Llama-3.1-8B-Instruct/ft_yes_or_no_simple2/qlora_12/exp1/2025-04-02_09-41-07/evaluation/model/validation_yes_or_no_simple2.json",
    "Llama-3.1-8B ft_CoT_steps_v2": "/home/aptikal/helmersf/Documents/LLM_projects/CausallyReasoningLLMs/results_per_model/Llama-3.1-8B-Instruct/ft_CoT_steps_v2/qlora_12/exp1/2025-04-10_19-24-47/evaluation/model/validation_CoT_steps_v2.json",
    "Llama-3.2-1B ft_yes_or_no_simple2 ": "/home/aptikal/helmersf/Documents/LLM_projects/CausallyReasoningLLMs/results_per_model/Llama-3.2-1B-Instruct/ft_yes_or_no_simple2/qlora_12/exp1/2025-04-29_11-19-58/evaluation/model/validation_yes_or_no_simple2_greedy.json",
    "Llama-3.2-1B ft_CoT_steps_v2": "/home/aptikal/helmersf/Documents/LLM_projects/CausallyReasoningLLMs/results_per_model/Llama-3.2-1B-Instruct/ft_CoT_steps_v2/qlora_12/exp1/2025-04-28_14-41-25/evaluation/model/validation_CoT_steps_v2_greedy.json", 
    "Llama-3.2-3B ft_yes_or_no_simple2": "/home/aptikal/helmersf/Documents/LLM_projects/CausallyReasoningLLMs/results_per_model/Llama-3.2-3B-Instruct/ft_yes_or_no_simple2/qlora_12/exp1/2025-04-29_11-20-56/evaluation/model/validation_yes_or_no_simple2_greedy.json", 
    "Llama-3.2-3B ft_CoT_steps_v2": "/home/aptikal/helmersf/Documents/LLM_projects/CausallyReasoningLLMs/results_per_model/Llama-3.2-3B-Instruct/ft_CoT_steps_v2/qlora_12/exp1/2025-04-28_14-51-22/evaluation/model/validation_CoT_steps_v2_greedy.json",
    "o1": "/home/aptikal/helmersf/Documents/LLM_projects/CausallyReasoningLLMs/results_per_model/baselines/yes_or_no/openai/o1.json",
    "o3": "/home/aptikal/helmersf/Documents/LLM_projects/CausallyReasoningLLMs/results_per_model/baselines/yes_or_no/openai/o3-2025-04-16_final.jsonl",
    "Claude opus 4": "/home/aptikal/helmersf/Documents/LLM_projects/CausallyReasoningLLMs/results_per_model/baselines/yes_or_no/anthropic/claude-opus-4-20250514.jsonl",
    "Gemini-2.5-Pro": "/home/aptikal/helmersf/Documents/LLM_projects/CausallyReasoningLLMs/results_per_model/baselines/yes_or_no/google/gemini-2.5-pro.json"
}


modelfiles = modelfiles_baselines

def get_dataname(dirname):
    if "simple2" in dirname:
        return "yes_or_no_simple2"
    elif "CoT_steps_v2" in dirname:
        return "CoT_steps_v2"
    else:
        raise NotImplementedError(f"Unknown dataname for {dirname}")
    
cmap = plt.get_cmap('RdYlGn')
dark_colour = "000000"
light_colour = "F1F1F1"

def is_str_float(s):
    try:
        float(s)
        return True
    except ValueError:
        return False

def get_color(f: float):
    rgb = cmap(f)
    background_color = mpl.colors.rgb2hex(rgb, keep_alpha=False)[1:].upper()
    luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    if luminance > 0.408:
        text_color= dark_colour
    else:
        text_color= light_colour
    return background_color, text_color

def get_latex_cell(f: float):
    backgroundcolor, text_color = get_color(f)
    return "\\coloredroundedbox{"+backgroundcolor+"}{"+str(f)+"}"

def get_line_values_only(datafile):
    df = pd.read_json(datafile, lines=True)
    acc = round(df["gfa_accuracy"].mean(), nbdigits)
    df = df.merge(pd.read_json("../../build_datasets/data_from_Cladder/questions_with_meta.json"), left_on="source_id", right_on="question_id")
    df["rung"] = df["meta"].apply(lambda x: x["rung"])
    df["rung"] = df["meta"].apply(lambda x: x["rung"])
    rung_values = [round(df.loc[df['rung']==rung]['gfa_accuracy'].mean(), nbdigits) for rung in [1, 2, 3]]
    values = rung_values + [acc]

    line = " & ".join([get_latex_cell(v) for v in values])
    return line

    
def get_table():
    res = """\\emph{\\textbf{Instruct},\\textbf{Chat}}  \\\\ 
\\hspace{4mm} LLaMA {\\scriptsize (2-13B-Chat)} &""" + get_line_values_only(modelfiles["Llama-2-13b-chat-hf"]) + """ \\\\
\\hspace{4mm} LLaMA {\\scriptsize (3.1-8B)} & """ + get_line_values_only(modelfiles["Llama-3.1-8B-Instruct"]) + """ \\\\
\\hspace{4mm} LLaMA {\\scriptsize (3.2-1B)} & """ + get_line_values_only(modelfiles["Llama-3.2-1B-Instruct"]) + """ \\\\
\\hspace{4mm} LLaMA {\\scriptsize (3.2-3B)} & """ + get_line_values_only(modelfiles["Llama-3.2-3B-Instruct"]) + """ \\\\

\\hspace{4mm} Mistral {\\scriptsize (7B-v0.3)} & """ + get_line_values_only(modelfiles["Mistral-7B-Instruct-v0.3"]) + """ \\\\

\\hspace{4mm} Qwen {\\scriptsize (2-1.5B)} & """ + get_line_values_only(modelfiles["Qwen2-1.5B-Instruct"]) + """ \\\\
\\hspace{4mm} Qwen {\\scriptsize (2-7B)} & """ + get_line_values_only(modelfiles["Qwen2-7B-Instruct"]) + """ \\\\
\\hspace{4mm} Qwen {\\scriptsize (2.5-14B)} & """ + get_line_values_only(modelfiles["Qwen2.5-14B-Instruct"]) + """ \\\\

\\hspace{4mm} GPT-4o & """ + get_line_values_only(modelfiles["gpt4o"]) + """ \\\\
\\hspace{4mm} O1 & """ + get_line_values_only(modelfiles["o1"]) + """ \\\\
\\hspace{4mm} O3 & """ + get_line_values_only(modelfiles["o3"]) + """ \\\\
\\hspace{4mm} Claude {\\scriptsize (Opus 4)} & """ + get_line_values_only(modelfiles["Claude opus 4"]) + """ \\\\
\\hspace{4mm} Gemini {\\scriptsize (2.5 Pro)} & """ + get_line_values_only(modelfiles["Gemini-2.5-Pro"]) + """ \\\\

\\midrule
\\emph{\\textbf{Reasoning}} \\\\ 
\\hspace{4mm} GPT-4o + CausalCOT & """ + get_line_values_only(modelfiles["gpt4o + clever prompting"]) + """ \\\\
\\hspace{4mm} DeepSeek-R1 & """ + get_line_values_only(modelfiles["DeepSeek-R1"]) + """ \\\\
\\hspace{4mm} DeepSeek {\\scriptsize (Math-7B)} & """ + get_line_values_only(modelfiles["deepseek-math-7b-instruct"]) + """ \\\\
\\hspace{4mm} DeepSeek-R1 {\\scriptsize (distill-Qwen-1.5B)} & """ + get_line_values_only(modelfiles["DeepSeek-R1-Distill-Qwen-1.5B"]) + """ \\\\
\\hspace{4mm} DeepSeek-R1 {\\scriptsize (distill-Llama-8B)} & """ + get_line_values_only(modelfiles["DeepSeek-R1-Distill-Llama-8B"]) + """ \\\\

\\midrule

\\tikzmark{main-highlight-start}\\emph{\\textbf{\\ourmodel{}}-DA (Ours)}  \\\\
\\hspace{4mm} LLaMA {\\scriptsize (3.1-8B)} & """ + get_line_values_only(modelfiles["Llama-3.1-8B ft_yes_or_no_simple2"]) + """ \\\\
\\hspace{4mm} LLaMA {\\scriptsize (3.2-1B)} & """ + get_line_values_only(modelfiles["Llama-3.2-1B ft_yes_or_no_simple2 "]) + """ \\\\
\\hspace{4mm} LLaMA {\\scriptsize (3.2-3B)} & """ + get_line_values_only(modelfiles["Llama-3.2-3B ft_yes_or_no_simple2"]) + """ \\\\

\\cdashlinelr{1-5}
\\emph{\\textbf{\\ourmodel{}}-RC (Ours)} \\\\
\\hspace{4mm} LLaMA {\\scriptsize (3.1-8B)} & """ + get_line_values_only(modelfiles["Llama-3.1-8B ft_CoT_steps_v2"]) + """ \\\\
\\hspace{4mm} LLaMA {\\scriptsize (3.2-1B)} & """ + get_line_values_only(modelfiles["Llama-3.2-1B ft_CoT_steps_v2"]) + """ \\\\
\\hspace{4mm} LLaMA {\\scriptsize (3.2-3B)} & """ + get_line_values_only(modelfiles["Llama-3.2-3B ft_CoT_steps_v2"]) + "\\tikzmark{main-highlight-end}\\\\"
    return res

if __name__=="__main__":
    print(get_table())
    