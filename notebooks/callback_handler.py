from langfuse import Langfuse
from langfuse._client.observe import observe

import sys
import os
sys.path.append(r'C:\Users\rishi\OneDrive\Documents\projects\LLM fine tuning and evaluation')

from src.agents.plan_execute_agent import run_plan_and_execute_agent



import pandas as pd

# Load dataset
df_test = pd.read_json(
    r'C:\Users\rishi\OneDrive\Documents\projects\LLM fine tuning and evaluation\data\test.json'
)

# 1. Set Langfuse credentials

os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-16ecbfca-1920-49c2-9645-dcd27a65ad2e" # Paste yours here
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-b492ee8a-4ebf-41aa-993a-05180ad73176" # Paste yours here
os.environ["LANGFUSE_HOST"] = "https://cloud.langfuse.com" # or us.cloud.langfuse.com

# 2. Initialize client (optional but recommended)
langfuse = Langfuse()

# 3. Prepare sample
sample = df_test.iloc[0]
question = sample['qa']['question']
context = " ".join(sample['pre_text']) + "\n" + " ".join(sample['post_text'])
table = sample['table']

print("Running Plan-and-Execute with Langfuse tracing...")

# 4. Wrap execution with observe (replacement for CallbackHandler)
trace = langfuse.trace(name="plan-execute-agent")
trace.update(
    metadata={
        "source": "test.json",
        "tags": ["plan-and-execute", "base-model"]
    }
)

@observe(name="plan-execute-agent")
def run():
    result = run_plan_and_execute_agent(
        question=question,
        context=context,
        table=table
    )
    return result


# 5. Execute
result = run()

print(result)