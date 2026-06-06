import sklearn as sk
import pandas as pd 

def get_linear_model(model):
    if model == "linear":
        return sk.linear_model.LogisticRegression

    else: 
        raise NotImplementedError(f"Model {model} not implemented")
    
def clean_data(batch, padtoken_id):
    """get the batch and deletes the pad tokens"""
    return 

def get_masked_data(batch, key):
    """get the tokens that are related to the key"""
    
    return 


def get_the_data(df, layer, padtoken_id, key):
    """get the data from the dataframe"""
    