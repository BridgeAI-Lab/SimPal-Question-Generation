#!/bin/bash

# Global Variables
temperatures=(0.2)
#temperatures=(0.2 0.4 0.6 0.8)
#temperatures=(0.75 0.5 0.25)
#temperatures=(0.75)
#temperatures=(1)
#backend=("azure:o4-mini")
#backend=("azure:gpt-4.1")
backend=("google:gemini-2.0-flash")
#backend=("anthropic-vertex:claude-3-7-sonnet@20250219")
# Specify which model set to use
# Small models (3B & less) (10 total)
models=(
    "vllm:microsoft/Phi-3.5-mini-instruct"
    "vllm:Qwen/Qwen2.5-3B-Instruct"
    "vllm:Qwen/Qwen2.5-1.5B-Instruct"
    "vllm:Qwen/Qwen2.5-0.5B-Instruct"
    "vllm:deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    "vllm:meta-llama/Llama-3.2-3B-Instruct"
    "vllm:meta-llama/Llama-3.2-1B-Instruct"
    "vllm:tiiuae/Falcon3-3B-Instruct"
    "vllm:google/gemma-2-2b-it"
    "vllm:deepcogito/cogito-v1-preview-llama-3B"
)
# Medium models (8B & less) (9 total)
#models=(
#    "vllm:Qwen/Qwen2.5-7B-Instruct"
#    "vllm:deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
#    "vllm:deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
#    "vllm:meta-llama/Llama-3.1-8B-Instruct"
#    "vllm:tiiuae/Falcon3-7B-Instruct"
#    "vllm:allenai/OLMo-2-1124-7B-Instruct"
#    "vllm:mistralai/Ministral-8B-Instruct-2410"
#    "vllm:google/gemma-3-4b-it"
#    "vllm:deepcogito/cogito-v1-preview-llama-8B"
#)

# Loop over all temperatures
for temperature in "${temperatures[@]}"; do
    # Loop over all models
    for model in "${models[@]}"; do
        # Run the generation script
        python -m question_generation_test -m $model -t $temperature
        # Run the evaluation script
        python -m question_evaluation -m $model -t $temperature -e $backend
        # Remove the model to free up space
        #rm -r model/*
    done
done