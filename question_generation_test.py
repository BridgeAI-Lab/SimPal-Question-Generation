# Question generation test
# This script is designed to test question generation, logging all generated questions in a file

# External Imports
import os
import json
import argparse
import random
import re

# Internal Imports
from interface.model import load_model, process_sample

# Globals
system_prompt_unsupported_models = [
    "gemma",
    "openai:o1",
    "google:gemini"
]
question_types = [# Make this "types" in all refs
    {
        "id":0,
        "type":"conceptual",
        "focus":{"relationship":0, "knowledge_unit":1},
        "template":"<'what is?' phrase> <focused item>"
    },{
        "id":1,
        "type":"cause-and-effect",
        "focus":{"relationship":1, "knowledge_unit":2},
        "template":"When <knowledge unit 1> <'is manipulated' phrase> <'what effect would this have?' phrase> on <knowledge unit 2>"
    },{
        "id":2,
        "type":"critical thinking/application",
        "focus":{"relationship":1, "knowledge_unit":2, "extra_KU":True},
        "template":"<write a short story that involves knowledge unit 1 being changed> <ask for conclusion to story - advice, explanation, etc>. <Optional: make sure to use <relationship> and data from your experiments to answer>"
    },{
        "id":3,
        "type":"relationship",
        "focus":{"relationship":0, "knowledge_unit":2, "extra_KU":False},
        "template":"<'what did you notice?' phrase> about the relationship between <list two or more knowledge units>"
    },{
        "id":4,
        "type":"causal chain",
        "focus":{"relationship":1, "knowledge_unit":3, "extra_KU":True},
        "template":"<statement about finishing the causal chain>\n<manipulate an input knowledge unit, then draw an '→'> <effect on the observation knowledge unit, then draw an '→'> <what is the final effect on the output knowledge unit>"
    },{
        "id":5,
        "type":"calculation",
        "focus":{"relationship":1, "all_KU":True},
        "template": "<Optional: write a short story that involves all knowledge units> <ask for calculation of one of the knowledge units, giving all others values>"
    },{
        "id":6,
        "type":"justification",
        "focus":{"relationship":1, "all_KU":True},
        "template":"<ask for explanation> <insert phenomena here from relationship 1>. <make sure to use data from your experiments to answer, making comparisons where needed>"
    }
]
knowledge_level = "middle school students"
json_format = """
    [
        {
            "question_mc":"<Multiple-choice question related to the chosen concept/relationship>",
            "correct_mc":["<Correct answer>"],
            "incorrect_mc":["<Incorrect answer 1>", "<Incorrect answer 2>", ...],
            "question_ms":"<Multiple-select question related to multiple aspects of the chosen concept/relationship>",
            "correct_ms":["<Correct answer 1>", "<Correct answer 2>", ...],
            "incorrect_ms":["<Incorrect answer 1>", "<Incorrect answer 2>", ...],
            "question_tf":"<True/False statement reflecting a key fact about the chosen concept/relationship>",
            "answer_tf":<True or False>,
            "question_fib":"<Fill-in-the-blank question targeting a key term related to the chosen concept/relationship - MUST contain either a blank comprised of underscores OR a <blank> token>",
            "answer_fib":["<Answer for blank 1>", ...],
            "question_fr":"<Essay-style question that invites explanation/discussion related to the chosen concept/relationship>",
            "answer_fr":"<Cohesive answer to the essay question>"
        }
    ]
"""
teler_levels = range(1,5)
prompt_template = {
    "system_prompt": "You are the world's greatest teacher's assistant, SimPal. You are currently trying to generate a really good question for {knowledge_level} based on a some templates and key information that will be provided. The question you generate should maintain coherence across five key formats:\n- multiple choice\n- multiple select (where more than one choice can be correct)\n- true/false\n- fill-in-the-blank\n- essay-style free response\n\nPlease make sure the questions are generated in strict, Python-compliant JSON format (using double quotes, capitalized boolean values, etc) with the following structure:\n{json_format}",
    "level_1": "We are looking to generate a {question_type} question focusing on the following:\n{focused_items}",
    "level_2": "\n\nWe want to ensure this question focuses on a lab experience and properly assess the student's understanding of the topics we're focusing on.",
    "level_3": "\nIn order to do this, please ensure that:\n- This question is directly related to the focused topics\n- This question relies on information obtained through the lab\n- This question prompts the student to think critically about their experiments before answering",
    "level_4": "\n\nA good question will make the student think critically, use information both from their derivations and experimentation, and above all, will prove useful to the student's continued learning.",
    "format_statement": "\n\nThe format for this question type is:\n\"{question_template}\""
}


# Configuration Loader
def load_conf():
    # Read authentication configuration
    with open("conf/model/api_keys.json") as auth_conf_file:
        auth_conf = json.load(auth_conf_file)
    # Set all auth keys up as environment variables
    for key in auth_conf.keys():
        os.environ[key] = auth_conf[key]
    # Set model-specific variables
    os.environ["MODEL_MAX_LENGTH"] = os.environ.get("MODEL_MAX_LENGTH", "4096")
    os.environ["MODEL_CACHE_DIR"] = os.environ.get("MODEL_CACHE_DIR", "/data/alex/model-cache")#"./model"
    os.environ["MODEL_SEED"] = os.environ.get("MODEL_SEED", "492")
    #os.environ["MODEL_TEMPERATURE"] = os.environ.get("MODEL_TEMPERATURE", ".75")
    # Set database-specific variables
    #os.environ["DB_LOC"] = os.environ.get("DB_LOC", "./database/llm_eval.db")
    # Set prompt-specific variables
    os.environ["NUM_QUESTIONS_PER_TYPE"] = os.environ.get("NUM_QUESTIONS_PER_TYPE", "1")
    os.environ["BATCH_SIZE"] = os.environ.get("BATCH_SIZE", "10000")


# Argument Parser
def create_arg_parser():
    # Create parser
    parser = argparse.ArgumentParser(description="SimPal's question generation tester.")
    # Add arguments
    teler_supported_levels = range(1,6)
    parser.add_argument("-m", "--model", type=str, help="Model name <backend:model_name>", required=True)
    parser.add_argument("-l", "--level", type=int, nargs="+", choices=teler_supported_levels, help="TeLeR levels to evaluate (optional). Defaults to all supported levels: 1-5", required=False, default=list(teler_supported_levels))
    parser.add_argument("-t", "--temperature", type=float, help="Temperature to evaluate (optional). Defaults to 0.75", required=False, default=0.2)
    # Return the parser
    return parser


# System Prompt Support Checker
def is_sys_prompt_supported(model_name):
    for keyword in system_prompt_unsupported_models:
        if keyword in model_name:
            return False
    return True


def main():
    # Create information directory if none exists
    if not os.path.exists("generated_questions"):
        os.makedirs("generated_questions")
    if not os.path.exists("results"):
        os.makedirs("results")
    # Load configuration
    load_conf()
    # Parse arguments
    arg_parser = create_arg_parser()
    args = arg_parser.parse_args()
    os.environ["MODEL_TEMPERATURE"] = str(args.temperature)
    os.environ["MODEL_FILENAME"] = str(args.model).replace("/", "_")
    # Generate all necessary information, if necessary
    if os.path.exists("question_generation_info.json"):
        print(f"SETUP: All necessary information was already generated. Using that instead")
    else:
        print(f"SETUP: Generating necessary information...")
        generate_all_info()
    # Now, load the model
    print(f"SETUP: Loading model: {args.model}...")
    model, backend = load_model(args.model)
    # Build all the prompts
    print(f"SETUP: Formatting prompts...")
    prompt_list, metadata_list = generate_all_prompts(is_sys_prompt_supported(args.model))
    num_samples = len(prompt_list)
    # Split the prompts/metadata into batches
    print(f"SETUP: Batching input samples...")
    batched_prompts = []
    batched_metadata = []
    for i in range(0, len(prompt_list), int(os.environ["BATCH_SIZE"])):
        batched_prompts.append(prompt_list[i:i + int(os.environ["BATCH_SIZE"])])
        batched_metadata.append(metadata_list[i:i + int(os.environ["BATCH_SIZE"])])
    num_batches = len(batched_prompts)
    # Execute all prompts
    with open(f"generated_questions/{os.environ["MODEL_FILENAME"]}_{args.temperature}.json", "w") as writefile:
        # Clear the file by opening it in write mode
        writefile.write("[\n")
        writefile.close()
    print(f"EXECUTION: Processing {num_samples} samples in {num_batches} {'batches' if num_batches > 1 else 'batch'}...")
    batched_results = []
    index = 0
    for batch, metadata in zip(batched_prompts, batched_metadata):
        index += 1
        # Run the samples through the model
        batch_responses = process_sample(model, backend, batch)
        # Combine the results & the metadata, writing them to a file
        index2 = 0
        with open(f"generated_questions/{os.environ["MODEL_FILENAME"]}_{args.temperature}.json", "a") as writefile:
            for item, response in zip(metadata, batch_responses):
                item["generated_question"] = response
                index2 += 1
                # Write results to file
                writefile.write(f"{json.dumps(item, indent=4)}{'' if ((index == num_batches) and (index2 == len(batch))) else ','}\n")
            writefile.close()
    with open(f"generated_questions/{os.environ["MODEL_FILENAME"]}_{args.temperature}.json", "a") as writefile:
        writefile.write("]")
        writefile.close()
    # Pull the results from file
    all_results = []
    with open(f"generated_questions/{os.environ["MODEL_FILENAME"]}_{args.temperature}.json", "r") as readfile:
        all_results = json.load(readfile)
        readfile.close()
    # Do summary statistics
    stat_results = {
        "total_questions":[num_samples] + [num_samples / len(teler_levels)] * len(teler_levels),
        "num_json_format_failures":[0,0,0,0,0],
        "specific_format_failures":{
            "multiple_choice":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
            "multiple_select":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
            "true_false":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
            "fill_in_the_blank":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
            "free_response_essay":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]}
        },
        "question_type_failures":[
            {
                "question_type":"conceptual",
                "total_questions_of_type":[num_samples / 7] + [num_samples / 7 / len(teler_levels)] * len(teler_levels),
                "json_load":[0,0,0,0,0],
                "multiple_choice":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "multiple_select":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "true_false":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "fill_in_the_blank":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "free_response_essay":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]}
            },{
                "question_type":"cause-and-effect",
                "total_questions_of_type":[num_samples / 7] + [num_samples / 7 / len(teler_levels)] * len(teler_levels),
                "json_load":[0,0,0,0,0],
                "multiple_choice":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "multiple_select":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "true_false":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "fill_in_the_blank":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "free_response_essay":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]}
            },{
                "question_type":"critical thinking/application",
                "total_questions_of_type":[num_samples / 7] + [num_samples / 7 / len(teler_levels)] * len(teler_levels),
                "json_load":[0,0,0,0,0],
                "multiple_choice":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "multiple_select":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "true_false":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "fill_in_the_blank":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "free_response_essay":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]}
            },{
                "question_type":"relationship",
                "total_questions_of_type":[num_samples / 7] + [num_samples / 7 / len(teler_levels)] * len(teler_levels),
                "json_load":[0,0,0,0,0],
                "multiple_choice":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "multiple_select":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "true_false":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "fill_in_the_blank":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "free_response_essay":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]}
            },{
                "question_type":"causal chain",
                "total_questions_of_type":[num_samples / 7] + [num_samples / 7 / len(teler_levels)] * len(teler_levels),
                "json_load":[0,0,0,0,0],
                "multiple_choice":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "multiple_select":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "true_false":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "fill_in_the_blank":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "free_response_essay":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]}
            },{
                "question_type":"calculation",
                "total_questions_of_type":[num_samples / 7] + [num_samples / 7 / len(teler_levels)] * len(teler_levels),
                "json_load":[0,0,0,0,0],
                "multiple_choice":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "multiple_select":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "true_false":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "fill_in_the_blank":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "free_response_essay":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]}
            },{
                "question_type":"justification",
                "total_questions_of_type":[num_samples / 7] + [num_samples / 7 / len(teler_levels)] * len(teler_levels),
                "json_load":[0,0,0,0,0],
                "multiple_choice":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "multiple_select":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "true_false":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "fill_in_the_blank":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]},
                "free_response_essay":{"format":[0,0,0,0,0], "existence":[0,0,0,0,0]}
            }
        ]
    }
    for result in all_results:
        fail_obj = grade_result(result["generated_question"])
        if fail_obj["json_load"]:
            # Inspect format failures
            if not fail_obj["mc_format"]:
                stat_results["specific_format_failures"]["multiple_choice"]["format"][0] += 1
                stat_results["specific_format_failures"]["multiple_choice"]["format"][result["teler_level"]] += 1
                stat_results["question_type_failures"][result["question_type"]]["multiple_choice"]["format"][0] += 1
                stat_results["question_type_failures"][result["question_type"]]["multiple_choice"]["format"][result["teler_level"]] += 1
            if not fail_obj["ms_format"]:
                stat_results["specific_format_failures"]["multiple_select"]["format"][0] += 1
                stat_results["specific_format_failures"]["multiple_select"]["format"][result["teler_level"]] += 1
                stat_results["question_type_failures"][result["question_type"]]["multiple_select"]["format"][0] += 1
                stat_results["question_type_failures"][result["question_type"]]["multiple_select"]["format"][result["teler_level"]] += 1
            if not fail_obj["tf_format"]:
                stat_results["specific_format_failures"]["true_false"]["format"][0] += 1
                stat_results["specific_format_failures"]["true_false"]["format"][result["teler_level"]] += 1
                stat_results["question_type_failures"][result["question_type"]]["true_false"]["format"][0] += 1
                stat_results["question_type_failures"][result["question_type"]]["true_false"]["format"][result["teler_level"]] += 1
            if not fail_obj["fib_format"]:
                stat_results["specific_format_failures"]["fill_in_the_blank"]["format"][0] += 1
                stat_results["specific_format_failures"]["fill_in_the_blank"]["format"][result["teler_level"]] += 1
                stat_results["question_type_failures"][result["question_type"]]["fill_in_the_blank"]["format"][0] += 1
                stat_results["question_type_failures"][result["question_type"]]["fill_in_the_blank"]["format"][result["teler_level"]] += 1
            if not fail_obj["fr_format"]:
                stat_results["specific_format_failures"]["free_response_essay"]["format"][0] += 1
                stat_results["specific_format_failures"]["free_response_essay"]["format"][result["teler_level"]] += 1
                stat_results["question_type_failures"][result["question_type"]]["free_response_essay"]["format"][0] += 1
                stat_results["question_type_failures"][result["question_type"]]["free_response_essay"]["format"][result["teler_level"]] += 1
            # Inspect existence failures
            if not fail_obj["mc_exist"]:
                stat_results["specific_format_failures"]["multiple_choice"]["existence"][0] += 1
                stat_results["specific_format_failures"]["multiple_choice"]["existence"][result["teler_level"]] += 1
                stat_results["question_type_failures"][result["question_type"]]["multiple_choice"]["existence"][0] += 1
                stat_results["question_type_failures"][result["question_type"]]["multiple_choice"]["existence"][result["teler_level"]] += 1
            if not fail_obj["ms_exist"]:
                stat_results["specific_format_failures"]["multiple_select"]["existence"][0] += 1
                stat_results["specific_format_failures"]["multiple_select"]["existence"][result["teler_level"]] += 1
                stat_results["question_type_failures"][result["question_type"]]["multiple_select"]["existence"][0] += 1
                stat_results["question_type_failures"][result["question_type"]]["multiple_select"]["existence"][result["teler_level"]] += 1
            if not fail_obj["tf_exist"]:
                stat_results["specific_format_failures"]["true_false"]["existence"][0] += 1
                stat_results["specific_format_failures"]["true_false"]["existence"][result["teler_level"]] += 1
                stat_results["question_type_failures"][result["question_type"]]["true_false"]["existence"][0] += 1
                stat_results["question_type_failures"][result["question_type"]]["true_false"]["existence"][result["teler_level"]] += 1
            if not fail_obj["fib_exist"]:
                stat_results["specific_format_failures"]["fill_in_the_blank"]["existence"][0] += 1
                stat_results["specific_format_failures"]["fill_in_the_blank"]["existence"][result["teler_level"]] += 1
                stat_results["question_type_failures"][result["question_type"]]["fill_in_the_blank"]["existence"][0] += 1
                stat_results["question_type_failures"][result["question_type"]]["fill_in_the_blank"]["existence"][result["teler_level"]] += 1
            if not fail_obj["fr_exist"]:
                stat_results["specific_format_failures"]["free_response_essay"]["existence"][0] += 1
                stat_results["specific_format_failures"]["free_response_essay"]["existence"][result["teler_level"]] += 1
                stat_results["question_type_failures"][result["question_type"]]["free_response_essay"]["existence"][0] += 1
                stat_results["question_type_failures"][result["question_type"]]["free_response_essay"]["existence"][result["teler_level"]] += 1
        else:
            stat_results["num_json_format_failures"][0] += 1
            stat_results["num_json_format_failures"][result["teler_level"]] += 1
            stat_results["question_type_failures"][result["question_type"]]["json_load"][0] += 1
            stat_results["question_type_failures"][result["question_type"]]["json_load"][result["teler_level"]] += 1
    # Add summary stats
    stat_results["json_failure_rate"] = [count / total for count, total in zip(stat_results["num_json_format_failures"], stat_results["total_questions"])]
    #num_successful_questions = (stat_results["total_questions"] - stat_results["num_json_format_failures"])
    num_successful_questions = [total - count for count, total in zip(stat_results["num_json_format_failures"], stat_results["total_questions"])]
    stat_results["specific_format_failure_rate"] = {
        "multiple_choice":{
            "format":[(count / total if total != 0 else 0) for count, total in zip(stat_results["specific_format_failures"]["multiple_choice"]["format"], num_successful_questions)],
            "existence":[(count / total if total != 0 else 0) for count, total in zip(stat_results["specific_format_failures"]["multiple_choice"]["existence"], num_successful_questions)]
        },
        "multiple_select":{
            "format":[(count / total if total != 0 else 0) for count, total in zip(stat_results["specific_format_failures"]["multiple_select"]["format"], num_successful_questions)],
            "existence":[(count / total if total != 0 else 0) for count, total in zip(stat_results["specific_format_failures"]["multiple_select"]["existence"], num_successful_questions)]
        },
        "true_false":{
            "format":[(count / total if total != 0 else 0) for count, total in zip(stat_results["specific_format_failures"]["true_false"]["format"], num_successful_questions)],
            "existence":[(count / total if total != 0 else 0) for count, total in zip(stat_results["specific_format_failures"]["true_false"]["existence"], num_successful_questions)]
        },
        "fill_in_the_blank":{
            "format":[(count / total if total != 0 else 0) for count, total in zip(stat_results["specific_format_failures"]["fill_in_the_blank"]["format"], num_successful_questions)],
            "existence":[(count / total if total != 0 else 0) for count, total in zip(stat_results["specific_format_failures"]["fill_in_the_blank"]["existence"], num_successful_questions)]
        },
        "free_response_essay":{
            "format":[(count / total if total != 0 else 0) for count, total in zip(stat_results["specific_format_failures"]["free_response_essay"]["format"], num_successful_questions)],
            "existence":[(count / total if total != 0 else 0) for count, total in zip(stat_results["specific_format_failures"]["free_response_essay"]["existence"], num_successful_questions)]
        }
    }
    # Write those to file as well
    with open(f"results/{os.environ["MODEL_FILENAME"]}_{args.temperature}.json", "w") as writefile:
        json.dump(stat_results, writefile, indent=4)
        writefile.close()


def grade_result(result):
    fail_obj = {
        "json_load":True,
        "mc_format":True,
        "ms_format":True,
        "tf_format":True,
        "fib_format":True,
        "fr_format":True,
        "mc_exist":True,
        "ms_exist":True,
        "tf_exist":True,
        "fib_exist":True,
        "fr_exist":True
    }
    # Start by parsing
    # Look to see if [] are present. If not, the JSON will have to be turned into a list
    index1 = result.find("{")
    index2 = result.find("[")
    parse_character1 = "["
    parse_character2 = "]"
    if (index1 < index2 and index1 != -1):
        parse_character1 = "{"
        parse_character2 = "}"
    # Strip out any unwanted text at the start
    index = result.find(parse_character1)
    if index != -1:
        result = result[index:]
    # Strip out any unwanted text at the end
    index = result[::-1].find(parse_character2)
    if index != -1:
        result = result[:(len(result) - index)]
    # Fine-tune some of the formatting to avoid simple JSON errors
    result = re.sub(r"<think>.*?<\/think>", "", result, flags=re.DOTALL)
    result = result.lstrip().rstrip()
    result = result.lstrip("```").rstrip("```")
    result = result.lstrip("json").strip()
    result = result.replace("False", "false")
    result = result.replace("True", "true")
    result = re.sub(r'(["\}\]\)])\s*(["\{\[\(])', r'\1, \2', result)
    # If the parse character is a "{", add some []
    if parse_character1 == "{":
        result = "[" + result + "]"
    # See if the JSON loads
    try:
        result = json.loads(result)[0]
    except:
        fail_obj["json_load"] = False
        return fail_obj
    # If the JSON loaded, test each format
    # Multiple Choice
    try:
        assert((type(result["question_mc"]) == str))
        assert((type(result["correct_mc"]) == list))
        assert((type(result["incorrect_mc"]) == list))
        assert((len(result["correct_mc"]) == 1))
    except AssertionError:
        fail_obj["mc_format"] = False
    except KeyError:
        fail_obj["mc_exist"] = False
    # Multiple Select
    try:
        assert((type(result["question_ms"]) == str))
        assert((type(result["correct_ms"]) == list))
        assert((type(result["incorrect_ms"]) == list))
        #assert((len(result["correct_ms"]) > 1))
    except AssertionError:
        fail_obj["ms_format"] = False
    except KeyError:
        fail_obj["ms_exist"] = False
    # True/False
    try:
        assert((type(result["question_tf"]) == str))
        assert((type(result["answer_tf"]) == bool) or ((type(result["answer_tf"]) == str)))
    except AssertionError:
        fail_obj["tf_format"] = False
    except KeyError:
        fail_obj["tf_exist"] = False
    # Fill in the Blank
    try:
        assert((type(result["question_fib"]) == str))
        assert((type(result["answer_fib"]) == list) or (type(result["answer_fib"]) == str))
        #assert((result["question_fib"].find("__") != -1))
        #assert((result["question_fib"].find("<blank>") != -1))
        #assert(re.search(r"\s*_[^\s]*\s*", result["question_fib"]) != None)
        assert((re.search(r"_{2,}", result["question_fib"]) != None) or (result["question_fib"].find("<blank>") != -1))
    except AssertionError:
        fail_obj["fib_format"] = False
    except KeyError:
        fail_obj["fib_exist"] = False
    # Free Response
    try:
        assert((type(result["question_fr"]) == str))
        assert((type(result["answer_fr"]) == str))
    except AssertionError:
        fail_obj["fr_format"] = False
    except KeyError:
        fail_obj["fr_exist"] = False
    # Return the fail_obj
    return fail_obj



def generate_all_prompts(sys_prompt_supported):
    # Start by getting the generation information
    generation_info = []
    with open("question_generation_info.json", "r") as readfile:
        generation_info = json.load(readfile)
        readfile.close()
    # Now, create a list of template prompts (with some metadata)
    prompt_list = []
    metadata_list = []
    index = 0
    for conv_item in generation_info:
        for variant in conv_item["variants"]:
            for level in teler_levels:
                prompt_list.append(build_prompt(variant, level, sys_prompt_supported))
                metadata_list.append({
                    "conversation_index":index,
                    "question_type":variant["question_type"],
                    "teler_level":level,
                    "focused_items":variant["focused_items"],
                    "generated_question":""
                })
        index += 1
    return prompt_list, metadata_list


def build_prompt(variant, level, sys_prompt_supported):
    # Separate system & task prompts
    system_prompt = prompt_template["system_prompt"]
    task_prompt = prompt_template["level_1"]
    if (level >= 2):
        task_prompt += prompt_template["level_2"]
    if (level >= 3):
        task_prompt += prompt_template["level_3"]
    if (level >= 4):
        task_prompt += prompt_template["level_4"]
    task_prompt += prompt_template["format_statement"]
    # Construct the add_info object
    add_info = {
        "knowledge_level":knowledge_level,
        "json_format":json_format,
        "question_type":question_types[variant["question_type"]]["type"],
        "focused_items":variant["focused_items"],
        "question_template":question_types[variant["question_type"]]["template"]
    }
    # Format the prompts accordingly
    system_prompt = system_prompt.format(**add_info)
    task_prompt = task_prompt.format(**add_info)
    # If the model doesn't support system prompting, combine them into the task prompt
    if sys_prompt_supported:
        return [
            {"role":"system", "content":system_prompt},
            {"role":"user", "content":task_prompt}
        ]
    else:
        return [
            {"role":"user", "content":f"{system_prompt}\n\n{task_prompt}"}
        ]


def generate_all_info():
    # Pull conversation information from file
    conv_data = []
    with open("all_conv_info.json", "r") as readfile:
        conv_data = json.load(readfile)
        readfile.close()
    # Build a series of question generation objects
    all_conv_templates = []
    for conv_item in conv_data:
        core_info = {
            "expectations":conv_item["labDescription"],
            "knowledge_units":conv_item["knowledgeUnits"],
            "relationships":conv_item["relationships"],
            "variants":[]
        }
        for question_type in question_types:
            for i in range(int(os.environ["NUM_QUESTIONS_PER_TYPE"])):
                add_info = {
                    "question_type":question_type["id"],
                    "focused_items":distill_information(
                        core_info["knowledge_units"],
                        core_info["relationships"],
                        question_type["focus"]
                    )
                }
                core_info["variants"].append(add_info)
        all_conv_templates.append(core_info)
    # Generate a JSON file containing all of this information
    with open("question_generation_info.json", "w") as writefile:
        json.dump(all_conv_templates, writefile, indent=4)
        writefile.close()


def distill_information(knowledge_units, relationships, focused_items):
    # Determine how many items to extract
    num_ku = focused_items.get("knowledge_unit", 0)
    num_relationships = focused_items.get("relationship", 0)
    extra_ku = focused_items.get("extra_ku", False)
    all_ku = focused_items.get("all_ku", False)
    if (num_relationships == 1):
        # If we're focusing on a single relationship, extract it
        extracted_relationship = random.choice(relationships)
        max_num_ku = len(extracted_relationship["knowledge_units"])
        # Figure out how many additional knowledge units to extract
        num_additional_ku = 0
        if (all_ku): # If all knowledge units are included
            num_additional_ku = max_num_ku - num_ku
        elif (extra_ku): # If we're allowed to optionally add extra knowledge units
            num_additional_ku = max_num_ku - num_ku
            num_additional_ku = random.choices(list(range(num_additional_ku+1)), weights=[10]+[1]*(num_additional_ku), k=1)
        # Start building the relationship string
        relationship_string = f'Relationship: {extracted_relationship["relationship"]} - {extracted_relationship["description"]}'
        # Define a function to search for specified ku types
        def find_ku(ku_list, value):
            candidates = []
            for index, item in enumerate(ku_list):
                if item.get("type") == value:
                    candidates.append(index)
            if len(candidates):
                return random.choice(candidates)
            else:
                return -1
        # Add in the involved knowledge units
        relationship_ku = [item for item in knowledge_units if item.get("knowledge_unit") in extracted_relationship["knowledge_units"]]
        #current_app.logger.info(relationship_ku)
        #for i, involved_ku in enumerate(extracted_relationship["knowledge_units"]):
        for i in range(num_ku + num_additional_ku):
            #extracted_ku = next((ku for ku in knowledge_units if ku["knowledge_unit"] == involved_ku))
            # Handle extracting input/output/constants first
            #current_app.logger.info(f'Relationship List: {relationship_ku}')
            extracted_ku = {}
            if num_ku >= 2 and i == 0:
                # Extract an input, if one exists [one is not guaranteed to exist]
                ku_index = find_ku(relationship_ku, "input")
                if (ku_index != -1):
                    extracted_ku = relationship_ku.pop(ku_index)
                else:
                    extracted_ku = random.sample(relationship_ku, 1)[0]
                #current_app.logger.info(f'Input: {extracted_ku}')
            elif num_ku >= 3 and i == 1:
                # Extract a constant
                ku_index = find_ku(relationship_ku, "constant")
                if (ku_index != -1):
                    extracted_ku = relationship_ku.pop(ku_index)
                else:
                    extracted_ku = random.sample(relationship_ku, 1)[0]
                #current_app.logger.info(f'Constant: {extracted_ku}')
            elif (num_ku >= 2 and i == 1) or (num_ku >= 3 and i == 2):
                # Extract an output
                ku_index = find_ku(relationship_ku, "output")
                if (ku_index != -1):
                    extracted_ku = relationship_ku.pop(ku_index)
                else:
                    extracted_ku = random.sample(relationship_ku, 1)[0]
                #current_app.logger.info(f'Output: {extracted_ku}')
            else:
                # Extract anything else
                extracted_ku = random.sample(relationship_ku, 1)[0]
                #current_app.logger.info(f'Extra: {extracted_ku}')
            #extracted_ku = list(filter(lambda x: x["knowledge_unit"] == involved_ku, knowledge_units))
            involved_ku = extracted_ku.get("knowledge_unit")
            #extracted_ku = extracted_ku[0] if extracted_ku else {"symbol":"??", "type":"N/A", "description":"<no description found>"}
            relationship_string += f'\n- Knowledge Unit {i+1}: {involved_ku} ({extracted_ku["symbol"]}) - <{extracted_ku["type"]}> - {extracted_ku["description"]}'
        return relationship_string
    elif (num_relationships == 0 and num_ku > 1):
        # Extract a number of knowledge units, with no guarantee if they're related
        extracted_ku = random.sample(knowledge_units, num_ku)
        ku_string = f'Knowledge Units:'
        for i, item in enumerate(extracted_ku):
            ku_string += f'\n- Knowledge Unit {i+1}: {item["knowledge_unit"]} ({item["symbol"]}) - <{item["type"]}> - {item["description"]}'
        return ku_string
    elif (num_relationships == 0 and num_ku == 1):
        # Randomly pick whether to focus on a KU or a relationship
        focused_item = random.choice(["knowledge_unit", "relationship"])
        if (focused_item == "knowledge_unit"):
            extracted_ku = random.choice(knowledge_units)
            ku_string = f'Knowledge Unit: {extracted_ku["knowledge_unit"]} ({extracted_ku["symbol"]}) - {extracted_ku["description"]}'
            return ku_string
        else: # focused_item == "relationship"
            extracted_relationship = random.choice(relationships)
            relationship_string = f'Relationship: {extracted_relationship["relationship"]} - {extracted_relationship["description"]}'
            for i, involved_ku in enumerate(extracted_relationship["knowledge_units"]):
                #extracted_ku = next((ku for ku in knowledge_units if ku["knowledge_unit"] == involved_ku))
                extracted_ku = list(filter(lambda x: x["knowledge_unit"] == involved_ku, knowledge_units))
                extracted_ku = extracted_ku[0] if extracted_ku else {"symbol":"??", "type":"N/A", "description":"<no description found>"}
                relationship_string += f'\n- Knowledge Unit {i+1}: {involved_ku} ({extracted_ku["symbol"]}) - <{extracted_ku["type"]}> - {extracted_ku["description"]}'
            return relationship_string
    else:
        return "nothing"


if __name__ == "__main__":
    main()