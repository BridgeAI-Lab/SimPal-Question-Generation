# Instructional Goal-Aligned Question Generation for Student Evaluation in Virtual Lab Settings: How Closely Do LLMs Actually Align?

This repository contains the code and data necessary to reproduce the question generation and LLM-based evaluation experiments described in our paper.

## Overview
This repository includes:
- Question generation code (question_generation_test.py)
- LLM-as-a-judge evaluation code (question_evaluation.py)
- Pre-supplied inputs (all_conv_info.json), containing instructional goals, knowledge units, and relationships exactly as extracted from the original system
- Generated questions (generated_questions/), organized by generator model
- Evaluation outputs (evaluated_questions/), containing LLM-based evaluations of the generated questions

**Note**: The upstream application that produces knowledge units, relationships, and instructional goals is currently proprietary and not included. The pre-supplied inputs (all_conv_info.json) enable full reproduction of the experiments without access to the proprietary system.
