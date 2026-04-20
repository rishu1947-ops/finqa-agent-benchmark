import os
from langfuse.callback import CallbackHandler
from src.agents.plan_execute_agent import run_plan_and_execute_agent

import sys
sys.path.append(r'C:\Users\rishi\OneDrive\Documents\projects\LLM fine tuning and evaluation')

import pandas as pd

df_test = pd.read_json(r'C:\Users\rishi\OneDrive\Documents\projects\LLM fine tuning and evaluation\data\test.json')

# 1. Set your Langfuse Credentials
os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-16ecbfca-1920-49c2-9645-dcd27a65ad2e" # Paste yours here
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-b492ee8a-4ebf-41aa-993a-05180ad73176" # Paste yours here
os.environ["LANGFUSE_HOST"] = "https://cloud.langfuse.com" # or us.cloud.langfuse.com

# 2. Initialize the Langfuse Callback
langfuse_handler = CallbackHandler(
    tags=["plan-and-execute", "base-model"] # This helps filter in the dashboard!
)

# 3. Grab the same test sample
sample = df_test.iloc[0]
question = sample['qa']['question']
context = " ".join(sample['pre_text']) + "\n" + " ".join(sample['post_text'])
table = sample['table']

print("Running Plan-and-Execute with Langfuse tracing...")

# IMPORTANT: We need to modify our run function slightly to accept callbacks.
# If you don't want to change your agent file right now, just copy the graph compilation 
# part here, OR simply add `config={"callbacks": [langfuse_handler], "recursion_limit": 25}` 
# to your `app.invoke()` inside your `run_plan_and_execute_agent` function.