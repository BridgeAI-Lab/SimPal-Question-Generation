# interface/model
# Handles high-level model loading & exceution operations

# External Imports
import os
import torch

# Internal Imports
#from src.utils.model.huggingface import load_model as huggingface_load_model, process_sample as huggingface_process_sample
from utils.model.vllm import load_model as vllm_load_model, process_sample as vllm_process_sample
#from src.utils.model.openai import load_model as openai_load_model, process_sample as openai_process_sample
from utils.model.google import load_model as google_load_model, process_sample as google_process_sample
#from src.utils.model.anthropic import load_model as anthropic_load_model, process_sample as anthropic_process_sample
from utils.model.azure import load_model as azure_load_model, process_sample as azure_process_sample
from utils.model.anthropic_vertex import load_model as anthropic_vertex_load_model, process_sample as anthropic_vertex_process_sample

# Globals
backend_operations = {
    "load":{
        #"huggingface":huggingface_load_model,
        "vllm":vllm_load_model,
        #"openai":openai_load_model,
        "google":google_load_model,
        #"anthropic":anthropic_load_model,
        "azure":azure_load_model,
        "anthropic-vertex":anthropic_vertex_load_model
    },
    "process":{
        #"huggingface":huggingface_process_sample,
        "vllm":vllm_process_sample,
        #"openai":openai_process_sample,
        "google":google_process_sample,
        #"anthropic":anthropic_process_sample,
        "azure":azure_process_sample,
        "anthropic-vertex":anthropic_vertex_process_sample
    }
}


# Load Model
def load_model(model_name = "", auth_conf = None):
    if not model_name:
        raise RuntimeError("No model supplied. Please supply a model to load.")
    if model_name.find(":") == -1:
        raise RuntimeError("No model backend supplied. Please make sure to prefix your model name with the backend, followed by a colon to separate the two.")
    # Figure out which model backend to use
    # - Model names should be in the following format: backend:model_name
    backend, model_name = tuple(model_name.split(":"))
    # Using the appropriate backend, load the model
    model = backend_operations["load"][backend](model_name)
    return model, backend

# Process Samples
def process_sample(model, backend, sample):
    # Process the individual sample
    response = backend_operations["process"][backend](model, sample)
    # Return the response
    return response