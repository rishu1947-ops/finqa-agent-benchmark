# Test in your notebook
import sys
sys.path.append(r'C:\Users\rishi\OneDrive\Documents\projects\LLM fine tuning and evaluation')

import pandas as pd

df_test = pd.read_json(r'C:\Users\rishi\OneDrive\Documents\projects\LLM fine tuning and evaluation\data\test.json')

from src.agents.plan_exxecute_agent import run_plan_and_execute_agent

# Get a test sample from df_test as you did before
sample = df_test.iloc[0]
question = sample['qa']['question']
table = sample['table']
context = ' '.join(sample['pre_text'] + sample['post_text'])

prediction = run_plan_and_execute_agent(question=question, table=table, context=context)
print(f"PLAN & EXECUTE ANSWER:\n{prediction}")