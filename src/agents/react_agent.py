from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, BaseMessage, SystemMessage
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

from langchain_core.tools import tool

def build_tools(table: list, context: str):
    
    @tool
    def lookup_table(query: str) -> str:
        """Searches the financial table for rows matching the query."""
        return table_lookup(query, table)
    
    @tool
    def search_context(query: str) -> str:
        """Searches narrative text for sentences relevant to the query."""
        return text_search(query, context)
    
    @tool
    def calculate(expression: str) -> str:
        """Evaluates a mathematical expression and returns the result."""
        return calculator(expression)
    
    return [lookup_table, search_context, calculate]


def should_continue(state: AgentState) -> str:
    # Check last message
    prev_message = state['messages'][-1]

    # If it has tool calls → return "tools"
    if getattr(prev_message,"tool_calls", None):
        return "tools"

    # If not → return "end"
    return END


def run_react_agent(question: str, table: list, context: str) -> str:
    # Build tools with table and context already bound
    question_tools = build_tools(table, context)
    llm_with_tools = llm.bind_tools(question_tools)
    
    # Rebuild graph with new tools
    def llm_node(state: AgentState) -> dict:
        messages = state["messages"]
        system = SystemMessage(content=SYSTEM_PROMPT)
        response = llm_with_tools.invoke([system] + messages)
        return {"messages": [response]}
    
    builder = StateGraph(AgentState)
    builder.add_node('agent', llm_node)
    builder.add_node('tools', ToolNode(question_tools))
    builder.add_edge(START, 'agent')
    builder.add_conditional_edges(
        'agent', should_continue, 
        {'tools': 'tools', END: END}
    )
    builder.add_edge('tools', 'agent')
    app = builder.compile()
    
    table_str = "\n".join([str(row[1]) for row in table])
    input_content = f"""Question: {question}

Financial Table:
{table_str}

Context:
{context}"""

    initial_state = {"messages": [HumanMessage(content=input_content)]}
    final_state = app.invoke(
        initial_state,
        config={"recursion_limit": 10}
    )
    return final_state["messages"][-1].content

