# model/vllm
# Handles a more efficient loading & execution of huggingface models

# External Imports
import os
import torch
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# Internal Imports

# Globals
precision_levels = [
    {"name":"default", "dtype":torch.bfloat16},
    #{"name":"32-bit", "dtype":torch.float32},
    {"name":"16-bit", "dtype":torch.float16},
    #{"name":"8-bit", "dtype":torch.bfloat16, "quantization":"fp8", "load_format":"auto"},# Still working on this one - not quite stable yet
    {"name":"4-bit", "dtype":torch.bfloat16, "quantization":"bitsandbytes", "load_format":"bitsandbytes"}
]


# Load Model
def load_model(model_name, auth_info = None):
    # Check the auth token - if it's not there, throw a warning out
    # Start loading the model
    for precision in precision_levels:
        try:
            print(f'Attempting to load {model_name} with {precision["name"]} precision...')
            if precision["name"] in ["8-bit", "4-bit"]:
                # Apply bitsandbytes in-flight quantization
                model = LLM(
                    model=model_name,
                    seed=int(os.environ["MODEL_SEED"]),
                    download_dir=os.environ["MODEL_CACHE_DIR"],
                    max_model_len=int(os.environ["MODEL_MAX_LENGTH"]),
                    dtype=precision["dtype"],
                    #tensor_parallel_size=torch.cuda.device_count(),
                    #gpu_memory_utilization=0.85,
                    enforce_eager=True,
                    #worker_use_ray=True,
                    trust_remote_code=True,
                    quantization=precision["quantization"],
                    load_format=precision["load_format"]
                )
            else: # Don't apply bitsandbytes in-flight quantization
                model = LLM(
                    model=model_name,
                    seed=int(os.environ["MODEL_SEED"]),
                    download_dir=os.environ["MODEL_CACHE_DIR"],
                    max_model_len=int(os.environ["MODEL_MAX_LENGTH"]),
                    dtype=precision["dtype"],
                    #tensor_parallel_size=torch.cuda.device_count(),
                    #gpu_memory_utilization=0.85,
                    enforce_eager=True,
                    #worker_use_ray=True,
                    trust_remote_code=True
                )
            # Model loaded! (Do we we need a tokenizer for VLLM?)
            print(f'Model {model_name} loaded successfully with {precision["name"]} precision.')
            # Return the model
            return model
        except ValueError as e:
            print(f'Failed to load model {model_name} with {precision["name"]} precision:\n{e}')
        except Exception as quantize_error:
            print(f'Failed to quantize {model_name} to {precision["name"]} precision:\n{quantize_error}')
    # If we hit this point, the model also failed at half-precision - throw an actual error
    raise RuntimeError(f"Unable to load the model {model_name} at any precision.")


# Process Sample (or Batched Samples)
def process_sample(model, prompt):
    # Format the prompt appropriately
    # - *prompt* is a dict containing the following keys:
    #   - system_prompt: The system prompt, if one is provided
    #   - examples: Some few-shot I/O eaxmples, if provided, in the following format:
    #     - {"input":"SAMPLE_INPUT", "output":"SAMPLE_OUTPUT"}
    #   - task_prompt: The user input. This is the only REQUIRED item for a prompt to execute
    # Generate sampling parameters
    sampling_params = SamplingParams(
        temperature=float(os.environ["MODEL_TEMPERATURE"]),
        top_p=1.0,# Arbitrary value - not to be adjusted for now
        top_k=-1,# Arbitrary value - not to be adjusted for now
        seed=int(os.environ["MODEL_SEED"]),
        max_tokens=int(os.environ["MODEL_MAX_LENGTH"]),
    )
    # Run the pipeline
    response_list = model.chat(
        prompt,
        sampling_params,
        use_tqdm=False
        #chat_template="Str" or None
    )#[0].outputs[0].text
    # Return the response text
    return [response.outputs[0].text for response in response_list]