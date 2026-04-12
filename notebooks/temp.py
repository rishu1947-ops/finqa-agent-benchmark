# Test in your notebook
import sys
sys.path.append(r'C:\Users\rishi\OneDrive\Documents\projects\LLM fine tuning and evaluation')

import pandas as pd

df_test = pd.read_json(r'C:\Users\rishi\OneDrive\Documents\projects\LLM fine tuning and evaluation\data\test.json')

from src.tools.text_search import text_search

sample = df_test.iloc[1]
qa = sample['qa']

pre  = " ".join(qa.get('pre_text', [])) if isinstance(qa.get('pre_text'), list) else str(qa.get('pre_text', ''))
post = " ".join(qa.get('post_text', [])) if isinstance(qa.get('post_text'), list) else str(qa.get('post_text', ''))

# Wait - pre_text and post_text are on the row itself, not inside qa
pre  = " ".join(sample['pre_text'])  if isinstance(sample['pre_text'],  list) else str(sample['pre_text'])
post = " ".join(sample['post_text']) if isinstance(sample['post_text'], list) else str(sample['post_text'])
context = pre + " " + post

question = qa['question']

print("Question:", question)
print("\nResult:")
print(text_search(question, context))