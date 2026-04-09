import pandas as pd

df_train = pd.read_json(r'C:\Users\rishi\OneDrive\Documents\projects\LLM fine tuning and evaluation\data\train.json')

table = df_train['table']
print('--- CODE IS RUNNING ---')
print(table)