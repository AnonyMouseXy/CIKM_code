import logging 

hf_token = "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"
system_prompt = "You are an expert in causality."

list_of_models = [
    "openai-community/gpt2", 
    "meta-llama/Llama-3.1-8B-Instruct",
    "microsoft/Phi-3.5-mini-instruct",
    "mistralai/Mistral-7B-Instruct-v0.3"
]

def gpt2_formatting(row):
    return f"Question: {row['input']} \n" \
           f"Answer: {row['output']}"

def llama2_formatting(row):
    return f'<s>[INST]<<SYS>> {row["system_prompt"]}<</SYS>> {row["input"]} [/INST] {row["output"]} </s>'

def falcon_rw_prompt(row):
    return row["system_prompt"] + "\n" + row["input"] + "\n"+ row["output"]


def phi_formatting(row):
    """model: microsoft/Phi-3.5-mini-instruct"""
    return f'<|system|> {row["system_prompt"]}<|end|><|user|> {row["input"]}<|end|><|assistant|> {row["output"]}<|end|><|endoftext|>'

def mistral_formatting(row):
    """model : mistralai/Mistral-7B-Instruct-v0.3"""
    return f'<s>[INST] {row["input"]} [/INST] {row["output"]} </s>'

def llama3_prompt_message(role, message):
    """role is equal to user, system or assistant"""
    return f"<|start_header_id|>{role}<|end_header_id|>{message}<|eot_id|>"

def llama3_prompt_total(rolenmessages):
    text = "<|begin_of_text|>"
    logging.debug(f"{rolenmessages=}")
    for role, message in rolenmessages:
        text+= llama3_prompt_message(role, message)
    return text 

def llama3_formating_prompt(row):
    return llama3_prompt_total([("system", row["system_prompt"]), ("user", row["input"]), ("assistant", "\n\n "+row["output"])])

def deepseek_math_formatting(row):
    """model: deepseek-ai/deepseek-math-7b-instruct"""
    return f'<｜begin▁of▁sentence｜>{row["system_prompt"]}\n\nUser: {row["input"]}\n\nAssistant: {row["output"]}<｜end▁of▁sentence｜>'

def deepseek_R1_V3_formatting(row):
    """ model : 
    - deepseek-ai/DeepSeek-R1
    - deepseek-ai/DeepSeek-V3
    - deepseek-ai/DeepSeek-R1-Distill-Llama-8B
    - deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"""
    return f'<｜begin▁of▁sentence｜>{row["system_prompt"]}<｜User｜>{row["input"]}<｜Assistant｜>{row["output"]}<｜end▁of▁sentence｜>'

def falcon_7b_formatting(row):
    """model: tiiuae/falcon-7b-instruct"""
    return f'{row["system_prompt"]}\n\nUser: {row["input"]}\n\nAssistant: {row["output"]}'

def qwen2_formatting(row):
    """models: 
    - Qwen/Qwen2-7B-Instruct:
    - Qwen/Qwen2-1.5B-Instruct
    - Qwen/Qwen2.5-14B-Instruct"""
    return f'<|im_start|>system\n{row["system_prompt"]}<|im_end|>\n<|im_start|>user\n{row["input"]}<|im_end|>\n<|im_start|>assistant\n{row["output"]}<|im_end|>\n'

def phi2_formatting(row):
    """model: microsoft/phi-2"""
    return f'Instruct: {row["system_prompt"]} {row["input"]}\nOutput: {row["output"]}'

def from_model_to_formatting(base_model:str):
    """from the base_model identifies what formatting function and what response_templates are appropriate"""
    logging.debug(f"base_model={base_model}")
    if "falcon-rw" in base_model:
        formatting = lambda x : falcon_rw_prompt(x)
        response_template = "\n"
    elif "gpt2" in base_model:
        formatting = lambda x: gpt2_formatting(x)
        response_template = "Answer:"
    elif "Llama-2" in base_model:
        formatting = lambda x : llama2_formatting(x)
        response_template = "[/INST]"
    elif "Llama-3" in base_model:
        formatting = llama3_formating_prompt
        response_template = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    elif "Mistral" in base_model:
        formatting = mistral_formatting
        response_template = "[/INST]"
    elif "Phi" in base_model:
        formatting = phi_formatting
        response_template = "<|end|><|assistant|>"
    elif "deepseek-math" in base_model:
        formatting = deepseek_math_formatting
        response_template = "\n\nAssistant: "
    elif "DeepSeek-R1" in base_model or "DeepSeek-V3" in base_model:
        formatting = deepseek_R1_V3_formatting
        response_template = "<｜Assistant｜>"
    elif "falcon-7b" in base_model:
        formatting = falcon_7b_formatting
        response_template = "\n\nAssistant: "
    elif "Qwen2" in base_model:
        formatting= qwen2_formatting
        response_template = "<|im_start|>assistant\n"
    elif "phi-2" in base_model:
        formatting = phi2_formatting
        response_template = "Output: "
    else:
        raise ValueError(f"The model {base_model}  hasn't been implemented yet.")
    return formatting, response_template

def formatting_question(base_model):
    formatting_func, response_template = from_model_to_formatting(base_model)
    func = lambda x: formatting_func(x).split(response_template)[0] + response_template
    return func
