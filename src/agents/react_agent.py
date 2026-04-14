from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, BaseMessage
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from typing import TypedDict, Annotated
import operator

import sys
sys.path.append(r'C:\Users\rishi\OneDrive\Documents\projects\LLM fine tuning and evaluation')

from src.tools.calculator import calculator
from src.tools.table_lookup import table_lookup
from src.tools.text_search import text_search

class AgentState(TypedDict):
    messages : Annotated[list[BaseMessage], operator.add]

model = 'qwen3:8b'

llm = ChatOllama(model = model, temperature=0)

tools = [calculator, table_lookup, text_search]

llm_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = """You are a financial analyst assistant. 
Answer questions about earnings reports using the provided tools.

Rules:
- Always use table_lookup to find numbers before calculating
- Always use calculator for arithmetic, never compute mentally  
- Use text_search only when the answer is not in the table
- Never guess or hallucinate numbers
- Show your reasoning step by step
- Give your final answer as a plain number or percentage

You have access to: table_lookup, calculator, text_search."""



