import pandas as pd
from sklearn.model_selection import train_test_split
import os, glob
from pathlib import Path
import argparse
import json 
import random as rd

def notIfIsNone(x, key):
    if not x is None and not x=="<None>":
        return x[key]

class CladderWithMeta():
    df = pd.DataFrame()
    def __init__(self, datasetfile="questions_with_meta.json"):
        self.df = pd.read_json(datasetfile)
        self.df["graph_id"] = self.df["meta"].apply(lambda x: x["graph_id"])
        self.df["query_type"] = self.df["meta"].apply(lambda x: x["query_type"])
        self.df["formal_form"] = self.df["meta"].apply(lambda x: x["formal_form"])
        self.df["rung"] = self.df["meta"].apply(lambda x: x["rung"])
        self.df["story_id"] = self.df["meta"].apply(lambda x: x["story_id"])
        
    
    def add_column(self, dico, key):
        self.df[key] = self.df[dico].apply(lambda x: notIfIsNone(x, key))
    
    def add_reasoning(self):
        self.df["graph_shape"] = self.df["reasoning"].apply(lambda x: notIfIsNone(x, "step1"))
        self.df["reasoning_step2"] = self.df["reasoning"].apply(lambda x: notIfIsNone(x, "step2"))
        self.df["reasoning_step3"] = self.df["reasoning"].apply(lambda x: notIfIsNone(x, "step3"))
        self.df["reasoning_step4"] = self.df["reasoning"].apply(lambda x: notIfIsNone(x, "step4"))
        self.df["reasoning_step5"] = self.df["reasoning"].apply(lambda x: notIfIsNone(x, "step5"))


class StoryDistribution():
    distrib = pd.DataFrame()
    stat = pd.DataFrame()

    def __init__(self, datasetfile="story_distribution.csv"):
        self.distrib = pd.read_csv(datasetfile)
        self.stat = self.distrib.groupby("assignation").sum("count")
        self.stat['weight'] = self.stat['count'] / self.stat['count'].sum()
    
    def merge_on_story(self, df):
        return pd.merge(df, self.distrib, on="story_id")

# Save the files
def from_dict_to_json_format(df):
    """should be called from dict_to_dataframe
    takes as input df: a series containing the output of an instruction_... function"""
    df2 = pd.DataFrame()
    if "instruct" in df.iloc[0].keys():
        for k in ['instruct', 'input', 'output', 'instruction_type', 'task_description', 'measure_id', 'source_id']:
            df2[k] = df.apply(lambda x: x[k])
        df2.rename(columns={"instruct":"instruction"}, inplace=True)
    else:
        for k in ['input', 'output', 'instruction_type', 'task_description', 'measure_id', 'source_id']:
            df2[k] = df.apply(lambda x: x[k])
    print(f"Before dropping duplicates, {len(df2)} entries.")
    df2.drop_duplicates(["input", "output"], inplace=True)
    print(f"Now, {len(df2)} entries.")
    return df2

def save_result(filename, df_to_save):
    df_to_save.to_json(filename, orient="records", lines=True)

# Defining the generations function 
def get_size_nth_element(tupl, n=1):
    return len(tupl[n])

def sorted_variable_mapping(d):
    res = []
    for k in d.keys():
        res.append((k, d[k]))
    return sorted(res, key=get_size_nth_element, reverse=True)

def replace_name_by_variableXY(s, var_map):
    """pb ne gère pas les ving, ne gère pas les variations de majuscule, ou de pluriel """
    question = s
    names = dict()
    for k, _ in sorted_variable_mapping(var_map):
        if len(k) > 4 and k[-4:] == "name":
            names[k[:-4]] = var_map[k]
            question = question.replace(var_map[k], k[:-4])
        else: 
            question = question.replace(var_map[k], k)
    return question 

def replace_var_by_name(s, var_mapp, delimitators=("(", ")")):
    """taking the var_map of Cladder and replace X by husband
    hyp there is no ambiguity with other letters
   doesn't mind the grammar"""
    res = s
    for k in sorted(var_mapp.keys(), key=len):
        if len(k) > 4 and k[-4:] =="name":
            res = res.replace(k[:-4], delimitators[0]+var_mapp[k]+delimitators[1])
        else:
            res = res.replace(k, delimitators[0]+var_mapp[k]+delimitators[1])
    return res


def replace_var_by_other_var(s, var_mapp_cladder, new_var_mapp, delimitators=("", "")):
    res=s
    for k in sorted(var_mapp_cladder.keys(), key=len):#sorted pcq Xname doit etre appliqué en dernier
        if k in new_var_mapp.keys():
            if len(k) > 4 and k[-4:] =="name":
                res = res.replace(k[:-4], delimitators[0]+new_var_mapp[k]+delimitators[1])
            else:
                res = res.replace(k, delimitators[0]+new_var_mapp[k]+delimitators[1])
    return res
def create_accronyms(var_mapp_cladder):
    """return the dictionnary of acronyms, in case of ambiguity add letters until it is fine
    Note : we suppose litlle ambiguity and the second letter doesn't really make sense"""
    res = dict()
    already_there = []
    for k in var_mapp_cladder.keys():
        if len(k) > 4 and k[-4:] =="name":
            name = var_mapp_cladder[k][0].upper()
            i=1
            while name in already_there:
                name+=var_mapp_cladder[k][i]
                i+=1
            res[k]=name
            res[k[:-4]+"0"]= res[k]+"0"
            res[k[:-4]+"1"]= res[k]+"1"
            already_there.append(name)
    return res

def generate_other_varmap(var_mapp_cladder, symbols):
    """returns a new mapping for the variables, it is defined quite randomly"""
    if len(symbols) < len(var_mapp_cladder):
        raise IndexError(f"There are not enough symbols defined for this problem, you gave {len(symbols)} when {len(var_mapp_cladder)} are needed.")
    res = dict()
    for k, sym in zip(var_mapp_cladder.keys(), symbols[:len(var_mapp_cladder)]):
        res[k] = sym 
    return res

def new_formatting_of_variables(s, var_mapp, description_type):
    """return the string formatted with description_type in ["names", "acronym], "ABC"""
    if description_type=="names":
        return replace_var_by_name(s, var_mapp)
    s2 = replace_name_by_variableXY(s, var_mapp)
    if description_type=="XY":
        return s2
    elif description_type=="acronym":
        return replace_var_by_other_var(s2, create_accronyms(var_mapp))
    elif description_type=="ABC":
        return replace_var_by_other_var(s2, var_mapp, generate_other_varmap(var_mapp, list(string.ascii_uppercase)))
    else : 
        raise KeyError(f"{description_type} is not a predefined setting")



## C1 describe causal graphs
patterns_describe_causal_graph = [
    ("From the given data, describe the causal graph.\n\n Data: {background}", "{graph}"),
    ("{background}\n\n What is the underlying causal graph?", "{graph}"), 
    ("{background}\n\n Please describe the causal graph.", "{graph}"),
    ("{background}\n\n In this context, the causal graph is: ", "{graph}"),  
    ("For the given background : \"{background}\", describe the associated causal graph?", "{graph}"),
    ("Given the following context, construct the underlying causal graph.\n Context :{background}", "{graph}"),
    ("Given this graph: {graph} could you give the background?", "{background}")
]

pattern_length_describe_causal_graph=len(patterns_describe_causal_graph)

def instruction_describe_causal_graph_decide_pattern(row, pattern, graph_descr, specify_graph_type=True):
    """from Cladder data returns the graph"""
    if type(graph_descr)==str:
        if graph_descr=="names":
            output=f"The graph is {replace_var_by_name(row['reasoning']['step1'], row["variable_mapping"])}."
        elif graph_descr=="XY":
            output= f"{row['reasoning']['step0']} The graph is {row['reasoning']['step1']}."
        elif graph_descr=="acronym":
            output = f"{replace_var_by_other_var(row['reasoning']['step0'] + " The graph is " +row['reasoning']['step1'], row["variable_mapping"], create_accronyms(row["variable_mapping"]))}."
        elif graph_descr=="ABC":
            output = f"{replace_var_by_other_var(row['reasoning']['step0'] + " The graph is " +row['reasoning']['step1'], row["variable_mapping"], generate_other_varmap(row["variable_mapping"], list(string.ascii_uppercase)))}."
        else:
            raise KeyError(f"{graph_descr} is not a predefined setting")       
    if specify_graph_type:
        output +=  f" It is a {row['meta']['graph_id']} graph."
    pattern_formatted = "<Answer>".join(pattern).format(background=row['background'], graph=output).split("<Answer>") # allows to format even though the input and output don't have the same tags 
    return {
        "input": pattern_formatted[0], 
        "output": pattern_formatted[1],
        "answer": row['reasoning']['step1'],
        "instruction_type": "describe_causal_graph_cladder",
        "task_description": "The causal graph is a representation of a model, where each node are componant, actors, which can be described by random variables. The edges are directed and represent a causal link between the variables.", 
        "measure_id": "isomorphic_graph",
        "source_id": row["question_id"]
    }

def instruction_describe_causal_graph(row, graph_descr, specify_graph_type=True):
    pattern = patterns_describe_causal_graph[rd.randint(0,  pattern_length_describe_causal_graph-1)]
    return instruction_describe_causal_graph_decide_pattern(row, pattern, graph_descr, specify_graph_type)

## C2 identify treatment variable
pattern_identify_treatment_variable = [
    ("{background} {question} Considering the causal relations and the question, what is the treatment variable?", "The treatment variable is the {Xname}."),# (It is positive if {X1}, and negative if {X0})"), 
    ("{background} In this context, what is the treatment variable when considering the question: \"{question}\"", "In this case, the treatment variable is the {Xname}."), 
    ("Given the background and the question, please give the treatment variable.\n\n Background: {background}\n\n Question: {question}", "The treatment variable is {Xname}."), 
    ("{background} {question}. The treatment variable is: ", "{Xname}"), 
    ("Referring to this description that describe a specific causal system. \n\n {background} \n\n Please infer the treatment variable.", "{Xname}"), 
    ("Give the name of the treatment variable in the following context. {background} {question}", "{Xname}"),
    ("We analyze the following system. \n\n {background} \n\n We want to answer: {question} \n\n Let's set X=", "{Xname}")    
]
pattern_length_identify_treatment_variable = len(pattern_identify_treatment_variable)

def instruction_identify_treatment_variable_decide_pattern(row, pattern):
    return {
            "input": pattern[0].format(background=row['background'], question=row['question']),
            "output": pattern[1].format(Xname=row['variable_mapping']['Xname']),
            "answer": row['variable_mapping']['Xname'],
            "instruction_type": "identify_treatment_variable",
            "task_description": "The treatment variable is the one can be modified during a causal intervention. It is expected to have a causal effect on an outcome variable of interest.",
            "measure_id": "answer_in_output",
            "source_id": row["question_id"]
            }
def instruction_identify_treatment_variable(row):
    pattern = pattern_identify_treatment_variable[rd.randint(0, pattern_length_identify_treatment_variable-1)]
    return instruction_identify_treatment_variable_decide_pattern(row, pattern)


## C3 identify outcome variable
pattern_identify_outcome_variable = [
    ("{background} {question} Considering the causal relations and the question, what is the outcome variable?", "The outcome variable is the {Yname}."),# (It is positive if {Y1}, and negative if {Y0})"), 
    ("{background} In this context, what is the target variable when considering the question: \"{question}\"", "In this case, the target variable is the {Yname}."), 
    ("Given the background and the question, please give the responding variable.\n\n Background: {background}\n\n Question: {question}", "The responding variable is {Yname}."), 
    ("{background} {question}. The treatment variable is: ", "{Yname}"), 
    ("Referring to this description that describe a specific causal system.\n\n {background} \n\n Please infer the outcome variable.", "{Yname}"), 
    ("Give the name of the outcome variable in the following context. {background} {question}", "{Yname}"),
    ("We analyze the following system.\n\n {background} \n\n We want to answer: {question}\n\n Let's set Y=", "{Yname}")
]
pattern_length_identify_outcome_variable = len(pattern_identify_outcome_variable)-1

def instruction_identify_outcome_variable_decide_pattern(row, pattern):
    return {
            "input": pattern[0].format(background=row['background'], question=row['question']),
            "output": pattern[1].format(Yname=row['variable_mapping']['Yname']), 
            "answer": row['variable_mapping']['Yname'],
            "instruction_type": "identify_outcome_variable",
            "task_description": "The outcome variable is a variable of interest, in terms of the value that it will take after performing an action. It is supposed to causally depend of the treatment variable.",
            "measure_id": "answer_in_output",
            "source_id": row["question_id"],
            }

def instruction_identify_outcome_variable(row):
    pattern = pattern_identify_outcome_variable[rd.randint(0, pattern_length_identify_outcome_variable)]
    return instruction_identify_outcome_variable_decide_pattern(row, pattern)

## C4 define all relevant events
pattern_define_all_relevant_events_with_given_notation0 =[
    ("Define all relevant events to answer the question. Use the given the notation.\n\n {background} {given_info}\n\n Question: {question}\n Notations:{step0}", "{output}"), 
    ("Describe all the events of the following, using the given the notation.\n\n {background} {given_info}\n\n Question: {question}\n Notations:{step0}", "{output}"), 
    ("{background} Let's consider these data: \"{given_info}\" Extract the probabilistic events from this data.", "We first need to define notations. {step0} Then we can list:\n {output}"),
    ("{background} {given_info} {question} {step0} The events relevant to this question are: ", "{output}"),
    ("List the events from the following context:\n\n {background} {given_info} {question}", "{step0}"),
    ("Provide the list of the events in the following context.\n\n{background} {given_info} {question} {step0}", "{output}"),
    ("I am looking to answer this question \"{question}\". I have this data: \"{given_info}\". How do I define the events?", "Let's first define the notation. {step0} {output}")
]
pattern_define_all_relevant_events_with_given_notation = [p[0]+"<Answer>"+p[1] for p in pattern_define_all_relevant_events_with_given_notation0]
pattern_length_define_all_relevant_events_with_given_notation = len(pattern_define_all_relevant_events_with_given_notation)-1

def define_events(row, var_map=None,  equal="be", X0=False):
    """var_map est une fonction ou un dictionnaire permettant de mapper les variables aux variables initiales
    X0 à False indique quon veut des evenements de la forme X=0"""
    result = "Let "
    answer = []
    if var_map is None:
        for k in row["variable_mapping"]:
            if len(k) < 4 or k[-4:] != "name":
                if X0:
                    k_modif = k
                else :
                    k_modif = k[:-1] + "="+k[-1]
                result+= f"{k_modif} {equal} {row['variable_mapping'][k]};\n"
                answer.append(row['variable_mapping'][k])
    else :
        for k in row["variable_mapping"]:
            if len(k) < 4 or k[-4:] != "name":
                result+= f"{var_map[k]} {equal} {row['variable_mapping'][k]};\n"
                answer.append(row['variable_mapping'][k])
    return result[:-2] + ".", answer

# pb du changement de distribution 
def instruction_define_all_relevant_events_with_given_notation(row, var_map=None, give_notations=True, equal="be", X0=True, decided_pattern=None):
    """problem pas de patterns dans le cas où on ne donne pas les instructions en avance"""
    if var_map is None:
        step0 = row['reasoning']['step0']
    else : 
        step0 = replace_var_by_other_var(row['reasoning']['step0'], row["variable_mapping"], var_map)
    output, answer =define_events(row, var_map, equal, X0)
    
    if give_notations:
        if decided_pattern is None:
            pattern= pattern_define_all_relevant_events_with_given_notation[rd.randint(0, pattern_length_define_all_relevant_events_with_given_notation)].format(question=row['question'], given_info=row['given_info'], step0=step0, background=row["background"], output=output).split("<Answer>")
        else:
            pattern = decided_pattern.format(question=row['question'], given_info=row['given_info'], step0=step0, background=row["background"], output=output).split("<Answer>")
        return {
            "input": pattern[0], 
            "output":pattern[1], 
            "answer": answer,
            "instruction_type": "define_relevant_events",
            "task_description": "The question here is a causal question, so the variables describe the probabilities of the events. The first step is to identify what are the events that are mentioned.",
            "measure_id": "answer_in_output",
            "source_id": row["question_id"]
        }
    else : 
        return {
            "instruct": "Define all relevant events to answer the question.", 
            "input": f"{row['question']} {row['given_info']}", 
            "output":f"We first give the notation for each variable. {step0} We can define the relevant events as following. {output}", 
            "answer": answer,
            "instruction_type": "define_relevant_events",
            "task_description": "The question here is a causal question, so the variables describe the probabilities of the events. The first step is to identify what are the events that are mentioned.",
            "measure_id": "answer_in_output",
            "source_id": row["question_id"]
        }

## C5 gather data
pattern_gather_data0 = [
    # step0 corresponds to notations
    ("Gather all relevant data from the context to answer the question. Use the given notation.\n\n {given_info} \n\n{question}\n\n {step0}", "{output}"),
    ("Associate all relevant events with its numerical value to answer the question. Use the given the notation. \n\n {background} {given_info} \n\n Question: {question} \n Notations:{step0}", "{output}"), 
    ("Extract the data relevant to the question from the following, using the given the notation.\n\n {background} {given_info}\n\n Question: {question}\n Notations:{step0}", "{output}"), 
    ("{background} Let's consider these data: \"{given_info}\" Formalize the events for which you can give a probabilistic value.", "We first need to define notations. {step0} Then we can list:\n{output}"),
    ("{background} {given_info} {question} {step0} The data relevant to this question are: ", "{output}"),
    #("List the events."),
    ("Provide the list of the data available in the following context.\n\n{background} {given_info} {question} {step0}", "{output}"),
    ("Looking to answer this question \"{question}\". I have this data: \"{given_info}\". What data is relevant?", "Let's first define the notation. {step0} {output}")
]
pattern_gather_data = [p[0]+"<Answer>"+p[1] for p in pattern_gather_data0]
pattern_length_gather_data = len(pattern_gather_data)-1

def instruction_gather_data(row, var_map=None, equal="be", decided_pattern=None):
    if var_map is None:
        step0 = row['reasoning']['step0']
    else : 
        step0 = replace_var_by_other_var(row['reasoning']['step0'], row["variable_mapping"], var_map)
    if row["query_type"]=="backadj":
        output= f"We have  a {row['meta']['graph_id']}"
    else: 
        if var_map is None :
            output= row['reasoning']['step4']
        else: 
            output =replace_var_by_other_var(row['reasoning']['step4'], row["variable_mapping"], var_map)
        answer = output.split("\n")
    if decided_pattern is None:
        pattern= pattern_gather_data[rd.randint(0, pattern_length_gather_data)].format(question=row['question'], given_info=row['given_info'], step0=step0, background=row["background"], output=output).split("<Answer>")  
    else:
        pattern= decided_pattern.format(question=row['question'], given_info=row['given_info'], step0=step0, background=row["background"], output=output).split("<Answer>")
    res =  {
        "input": pattern[0], 
        "output":pattern[1], 
        "answer":answer,
        "instruction_type": "gather_data",
        "task_description":"The relevant data is facts or numerical data that will be used to answer the question. The notation is a formal way of defining each object, that allows concision for doing formal demonstrations.",
        "measure_id": "list_answer_in_output", 
        "source_id": row["question_id"]
    }
    
    return res

## C6 Match query type
pattern_match_query_type = [
    ("{background} {question} Given the information, what is the underlying causal question?", "It is a {query_type} question."),
    ("I have this context: \"{background}\" I need to study the question: \"{question}\" What kind of causal question is it?", "It is a {query_type} question."),
    ("Considering the information, please classify this question.\n\n Background: {background}\n\n Question: {question}", "{query_type}"),
    ("{background} {question} We are answering a problem of: ", "{query_type}"), 
    ("Consider the problem:\n {background} {question} What is the subdomain of causality that is tackled here?", "{query_type}")
]
pattern_length_match_query_type = len(pattern_match_query_type)-1

def match_query_type(s):
    match s: 
        case "correlation":
            return "correlation"
        case "exp_away":
            return "explaining away"
        case "marginal":
            return "marginal probabilities"
        case "ate":
            return "average treatment effect (ATE)"
        case "backadj":
            return "adjustment set"
        case "collider_bias":
            return "collider bias"
        case "det-counterfactual":
            return "counterfactual"
        case "ett":
            return "effect on the treated (ETT)" #could be replaced by ATT
        case "nde":
            return "natural direct effet (NDE)"
        case "nie":
            return "natural indirect effect (NIE)"

def instruction_match_query_type_decide_pattern(row, pattern, var_type="names"):
    input=pattern[0].format(background=row["background"], question=row["question"])
    if var_type!="names":
        input =new_formatting_of_variables(input, row["variable_mapping"], var_type)
    return {
        "input" : input,
        "output": pattern[1].format(query_type=match_query_type(row["query_type"])),
        "answer": row['query_type'], 
        "instruction_type": "match_query_type",
        "task_description": "Identifying the causal task, depends on the causal graph and the question asked. It helps clarifying what is the type of causal effect that is used. It allows then to plan a strategy to answer to the question, eg. by using the litterature on the specific task.",
        "measure_id": "answer_in_output",
        "source_id": row["question_id"]
    }

def instruction_match_query_type(row, var_type="names"):
    pattern = pattern_match_query_type[rd.randint(0, pattern_length_match_query_type)]
    return instruction_match_query_type_decide_pattern(row, var_type)


# C7 formalize the question 
pattern_formalize_the_question = [
    ("From the given data, how to formalize the question?\n\n Problem: Given the graph {graph}. {question}", "{output}"),
    ("Please give the formal form of the following question. Given the graph {graph} {question}", "It can be formalized as {output}"),
    ("Transform the following problem into an mathematical estimand.\n We consider the graph {graph}. {question}", "The estimand is {output}"),
    ("We have the following causal graph: {graph}. We consider the question: {question} The associated mathematical estimand is: ", "{output}"),
    ("We have the following causal graph: {graph}. We consider the question: {question} We can formalize the problem as: ", "{output}")
]
pattern_length_formalize_the_question = len(pattern_formalize_the_question)-1


def instruction_formalize_the_question(row, var_type="XY", decided_pattern=None):
    assert row["query_type"] != "backadj"
    if decided_pattern is None:
        pattern = pattern_formalize_the_question[rd.randint(0, pattern_length_formalize_the_question)]
    else:
        pattern = decided_pattern
    if var_type=="names":
        graph = replace_var_by_name(row['reasoning']['step1'], row["variable_mapping"])
        formal_form = replace_var_by_name(row['meta']['formal_form'], row["variable_mapping"])
        question = row["question"]
    else: 
        graph = row['reasoning']['step1']
        question = replace_name_by_variableXY(row["question"], row["variable_mapping"])
        formal_form = row['meta']['formal_form']
        if var_type=="XY":
            pass
        else:
            res = new_formatting_of_variables(graph+"&&&&"+question+"&&&&"+formal_form, row["variable_mapping"], var_type).split("&&&&")
            graph = res[0]
            question = res[1]
            formal_form = res[2]
    pattern = "<Answer>".join(pattern).format(graph=graph, question=question, output=formal_form).split("<Answer>")
    res = {
        "input": pattern[0], 
        "output": pattern[1],
        "answer": formal_form,
        "instruction_type": "formalize_question",
        "task_description": "Formalizing the question mathematically means transforming a word question into an mathematical estimand.",
        "measure_id": "answer_in_output",
        "source_id": row["question_id"]
    }
    if row["query_type"]=="det-counterfactual":
        res["output"]= f"The question can be formalized as finding the probability of the event {formal_form}"
    return res


# C8 give the methodology


# C9 derive the estimand


# C10 compute the estimand
pattern_data_to_compute = [
    ("Use the data to compute the estimand.\nData: {step4}\nCompute {step3}","{step5}"),
    ("Compute the estimand \"{step3}\" with the data \"{step4}\"", "{step5}"),
    ("I have this data: {step4}. I need to compute the estimand {step3}. Please do it", "{step5}")
]
pattern_length_data_to_compute = len(pattern_data_to_compute)-1

def instruction_data_to_compute(row, var_map=None, decided_pattern=None):
    if decided_pattern is None:
        pattern = pattern_data_to_compute[rd.randint(0, pattern_length_data_to_compute)]
    else:
        pattern = decided_pattern
    if var_map is None:
        input = pattern[0].format(step4=row["reasoning"]["step4"], step3=row["reasoning"]["step3"])
        output = pattern[1].format(step5=row["reasoning"]["step5"])
    else : 
        raise NotImplementedError
    return { 
        "input": input,
        "output": output,
        "answer": [float(row['reasoning']['step5'].split("= ")[-1]), row['reasoning']['step5'].split("= ")[0]],
        "instruction_type": "data_calculus",
        "task_description": "Once the formal calculus has been done, one needs to replace the variables by their actual values, in order to compute the numerical value of the estimand.",
        "measure_id": "distance",
        "source_id": row["question_id"]
    }
    
# C11 conclude from reasoning
pattern_conclude_from_reasoning = [
    ("Given the following reasoning, conclude by answering by \"yes\" or \"no\". {formatted_prompt}", "{answer}."), 
    ("Complete the reasoning by \"yes\" or \"no\".\n\n{formatted_prompt}", "{answer}"),
    ("{formatted_prompt} Finally the answer is: ", "{answer}"), 
    ("What is the conclusion of the following reasoning?\n\n{formatted_prompt}", "{answer}"),
    #("Is the conclusion of this reasoning correct? {formatted_prompt} So the answer to the question is {yes_or_no}.", "{yes_or_no==answer}")
]
pattern_length_conclude_from_reasoning = len(pattern_conclude_from_reasoning) -1

def formatting_the_reasoning_v1(row):
    text = f"""{row["background"]} {row["given_info"]}\n{row["question"]}""" 
    if row["reasoning"] =="<None>" or row["reasoning"]["end"] == "<None>" :
            text+= "The answer is " +row["answer"] + "."
    else : 
        text += f""" Let's think step by step. First we see that this is a causal problem. Let's set {row["reasoning"]["step0"]}. From this we can identify the causal graph {row["reasoning"]["step1"]}. We then formalize the question {row["reasoning"]["step2"]}. We derive the estimand {row["reasoning"]["step3"]}. Then we collect the available data {row["reasoning"]["step4"]}. \n Then we compute {row["reasoning"]["step5"]}. Finally {row["reasoning"]["end"]}"""
    return text

def instruction_conclude_from_reasoning(row, formatting_func=formatting_the_reasoning_v1, decided_pattern=None):
    """formatting_func is a function that takes has input a row and outputs the reasoning described step by step"""
    if decided_pattern is None:
        pattern = pattern_conclude_from_reasoning[rd.randint(0, pattern_length_conclude_from_reasoning)]
    else : 
        pattern = decided_pattern
    if row["answer"]=="no":
        output = "No."
    else:
        output="Yes."
    return {
          "instruct": "Given the reasoning, conclude by answer the question by \"yes\" or \"no\"",
          "input":pattern[0].format(formatted_prompt=formatting_func(row)),
          "output": pattern[1].format(answer = output), 
          "answer": row["answer"],
          "instruction_type": "conclude",
          "task_description": "The reasoning describes all the step that are performed to answer the question. At the end, there is a need to analyze the final step, if it's a numerical value, to conclude by yes or no.",
          "measure_id": "equal",
          "source_id": row["question_id"]
     }

from_taskname_to_func_dict = {
    "C1_describe_causal_graph": instruction_describe_causal_graph,
    "C2_identify_treatment_variable": instruction_identify_treatment_variable,

    "C6_identify_query_type":  instruction_match_query_type, 

}
def from_taskname_to_instruction_func(taskname):
    f"""from the taskname returns the associated function
    the possible keys are {from_taskname_to_func_dict.keys()}
    """
    return from_taskname_to_func_dict[taskname]
