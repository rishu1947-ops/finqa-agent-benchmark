from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, BaseMessage, SystemMessage
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from typing import TypedDict, Annotated
import operator
import pandas as pd

import sys
sys.path.append(r'C:\Users\rishi\OneDrive\Documents\projects\LLM fine tuning and evaluation')

from src.tools.calculator import calculator
from src.tools.table_lookup import table_lookup
from src.tools.text_search import text_search

df_train = pd.read_json(r'C:\Users\rishi\OneDrive\Documents\projects\LLM fine tuning and evaluation\data\train.json')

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

def llm_node(state: AgentState) -> AgentState:
    # 1. Get messages from state
    messages = state['messages']

    # 2. Add system prompt
    system = SystemMessage(content=SYSTEM_PROMPT)

    # 3. Run llm_tools on messages
    response = llm_tools.invoke([system] + messages)
    # 4. Return updated state
    return {
        'messages':f"AI: {[response]}"
    }

def should_continue(state: AgentState) -> str:
    # Check last message
    prev_message = state['messages'][-1]

    # If it has tool calls → return "tools"
    if getattr(prev_message,"tool_calls", None):
        return "tools"

    # If not → return "end"
    return END

graph_builder = StateGraph(AgentState)
tool_node = ToolNode(tools)
graph_builder.add_node('tools', tool_node)

graph_builder.add_node(START, 'agent')
graph_builder.add_conditional_edges(
    'agent',
    should_continue,
    {
        'tools':'tools',
        END: END
    }
)

graph_builder.add_edge('tools','agent')

app = graph_builder.compile()

