# Test in your notebook
import sys
sys.path.append(r'C:\Users\rishi\OneDrive\Documents\projects\LLM fine tuning and evaluation')

import pandas as pd

df_test = pd.read_json(r'C:\Users\rishi\OneDrive\Documents\projects\LLM fine tuning and evaluation\data\test.json')

from src.agents.plan_execute_agent import run_plan_and_execute_agent

sample = df_test.iloc[0]
qa = sample['qa']
question = qa['question']
table = qa['model_input']
pre  = " ".join(sample['pre_text']) if isinstance(sample['pre_text'], list) else str(sample['pre_text'])
post = " ".join(sample['post_text']) if isinstance(sample['post_text'], list) else str(sample['post_text'])
context = pre + " " + post

print("Question:", question)
print("Ground Truth:", qa['answer'])
print("\nAgent Answer:")
print(run_plan_and_execute_agent(question, table, context))