# model/google
# Handles interfacing with Google models via their API

# Test temperature too: 0, .25, .5, .75, and 1

# External Imports
import os
import json
import time
from tqdm import tqdm
import google.generativeai as genai
from google.generativeai import types

# Internal Imports

# Globals
RATE_LIMIT_INTERVAL=0# Rate limit (in seconds)
MAX_OUTPUT_LEN=250


# Load Model
def load_model(model_name, auth_info = None):
    genai.configure(api_key=os.environ["GOOGLE_TOKEN"])
    return (model_name, genai.GenerativeModel(
        model_name,
        generation_config=types.GenerationConfig(
            temperature=float(os.environ["MODEL_TEMPERATURE"])
        )
    ),)


# Process Sample (or Batched Samples)
def process_sample(model, prompt):
    # Split the model name & the APi client
    model_name, client = model
    # Figure out if we have a single sample or a batch
    if (type(prompt[0][0]) == "dict"):
        # We have a single sample, process it accordingly
        response = client.generate_content(prompt[0]["content"]).text
        return response
    else:
        # We have a batch, process it accordingly (with checkpointing logic)
        # Construct filename
        temp_filename = f"google_{model_name}_{os.environ["MODEL_FILENAME"]}_temp_{os.environ['MODEL_TEMPERATURE']}_batch"
        # Read checkpoint from temporary file (If no files exist, create temporary files)
        ckpt = 0
        if (os.path.isfile(f"temp_files/{temp_filename}.ckpt")):
            # Read in the checkpoint data
            with open(f"temp_files/{temp_filename}.ckpt", "r") as readfile:
                ckpt = int(readfile.readline())
                readfile.close()
            # Log the resuming
            print(f"Resuming from checkpoint: {ckpt}/{len(prompt)} complete")
        else:
            # Create the checkpoint file & write a zero
            with open(f"temp_files/{temp_filename}.ckpt", "w") as writefile:
                writefile.write("0")
                writefile.close()
            # Initialize the JSON object in the log file
            with open(f"temp_files/{temp_filename}.log", "w") as writefile:
                writefile.write(f"[\n")
                writefile.close()
            # Log the fresh start
            print(f"No checkpoint detected! Starting fresh: 0/{len(prompt)} complete")
        # Slice batch according to checkpoint
        prompt = prompt[ckpt:]
        # Loop over all prompts in sliced batch
        for index, prompt_item in tqdm(enumerate(prompt), total=len(prompt)):
            # Run inference
            response = client.generate_content(prompt_item[0]["content"]).text
            # Log response item in temporary file
            with open(f"temp_files/{temp_filename}.log", "a") as writefile:
                string = f"{json.dumps(response)},\n" if (index < len(prompt) - 1) else f"{json.dumps(response)}\n"
                writefile.write(string)
                writefile.close()
            # Update checkpoint in temporary file
            ckpt += 1
            with open(f"temp_files/{temp_filename}.ckpt", "w") as writefile:
                writefile.write(str(ckpt))
                writefile.close()
            # Log every 50 samples
            if ckpt % 50 == 0:
                print(f"Progress: Sample {ckpt}. Remaining: {len(prompt) - index - 1}")
            # Sleep to avoid hitting rate limits
            time.sleep(RATE_LIMIT_INTERVAL)
        # Write a closing bracket to the log file
        with open(f"temp_files/{temp_filename}.log", "a") as writefile:
            writefile.write(f"]")
            writefile.close()
        # Load all responses from temporary file
        responses = []
        with open(f"temp_files/{temp_filename}.log", "r") as readfile:
            responses = json.load(readfile)
            readfile.close()
        # Remove temporary files? Not yet - we want to retain these logs
        return responses