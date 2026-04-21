from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, BaseMessage, SystemMessage
from langchain_ollama import ChatOllama
from typing import TypedDict, Annotated
import operator
import re

import sys
# Adjust path as needed
sys.path.append(r'C:\Users\rishi\OneDrive\Documents\projects\LLM fine tuning and evaluation')

from src.tools.calculator import calculator
from src.tools.table_lookup import table_lookup
from src.tools.text_search import text_search

# 1. DEFINE THE STATE EXACTLY AS YOU DESIGNED IT
class PlanExecuteState(TypedDict):
    question: str
    table: list
    context: str
    plan: list[str]
    current_step: int
    # operator.add ensures we APPEND results/messages rather than overwriting them
    results: Annotated[list[str], operator.add] 
    messages: Annotated[list[BaseMessage], operator.add] 
    final_answer: str

model = 'qwen3:8b'
llm = ChatOllama(model=model, temperature=0)

# 2. BUILD TOOLS (Reused from your ReAct agent)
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


# 3. PLANNER NODE
def planner_node(state: PlanExecuteState):
    prompt = f"""You are a financial planning agent.
Question: {state['question']}

Create a step-by-step plan to answer this question using these tools:
- lookup_table: find numbers from the financial table
- search_context: find information from text paragraphs  
- calculate: perform arithmetic

Return ONLY numbered steps, one per line. Example:
1. Look up net revenue for 2015
2. Look up net revenue for 2014
3. Calculate the difference"""

    response = llm.invoke([HumanMessage(content=prompt)])
    
    # More robust parsing
    lines = response.content.strip().split('\n')
    plan = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Remove common prefixes: "1.", "1)", "Step 1:", "-", "•"
        cleaned = re.sub(r'^(\d+[\.\)]|Step\s*\d+[:\.]|-|•)\s*', '', line).strip()
        if cleaned:
            plan.append(cleaned)
    
    # Fallback if parsing fails
    if not plan:
        plan = [f"Look up relevant data and answer: {state['question']}"]
    
    print(f"Plan generated: {plan}")  # debug
    return {"plan": plan, "current_step": 0}


# 4. EXECUTOR NODE
def executor_node(state: PlanExecuteState):
    """Executes ONE step of the plan."""
    current_step_idx = state["current_step"]
    
    if current_step_idx >= len(state["plan"]):
        return {"messages": [SystemMessage(content="Plan complete.")]}
    
    step_to_execute = state["plan"][current_step_idx]
    
    # Format past results so the executor knows what has been found so far
    past_results = "\n".join(state.get("results",[])) if state.get("results") else "None yet."
    
    system_prompt = f"""You are executing ONE step of a larger financial plan.
Original Question: {state['question']}

Past Results:
{past_results}

YOUR CURRENT STEP TO EXECUTE: {step_to_execute}

Use the tools to execute this step. If you have successfully found the answer for THIS specific step, output it directly as plain text."""

    # We prepend the system prompt to the rolling message history
    messages = [SystemMessage(content=system_prompt)] + state.get("messages",[])
    
    # Bind tools dynamically just like ReAct
    question_tools = build_tools(state['table'], state['context'])
    llm_with_tools = llm.bind_tools(question_tools)
    
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


# 5. EDGE ROUTERS
def route_executor(state: PlanExecuteState):
    """Decides if the executor needs to use a tool or if the step is done."""
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return "update_step"

def route_plan(state: PlanExecuteState):
    """Decides if we move to the next step or if we are done planning."""
    if state["current_step"] < len(state["plan"]):
        return "executor"
    return "answer"


# 6. UPDATE STEP NODE
def update_step_node(state: PlanExecuteState):
    # Find the last actual content, skipping tool call requests
    last_message = state["messages"][-1]
    content = last_message.content
    
    # If empty (e.g., tool call message), look for tool results
    if not content and hasattr(last_message, 'tool_calls'):
        # Find the corresponding tool result in history
        content = "Tool execution completed"
    
    step_result = f"Step '{state['plan'][state['current_step']]}' Output: {content}"
    return {
        "results": [step_result],
        "current_step": state["current_step"] + 1
    }



# 7. ANSWER NODE
def answer_node(state: PlanExecuteState):
    """Synthesizes all step results into the final answer."""
    plan_results = "\n".join(state['results'])
    
    prompt = f"""You are a financial analyst. Answer the original question using the results of our executed plan.
Give a direct numerical/percentage answer where possible.

Original Question: {state['question']}

Execution Results:
{plan_results}

Final Answer:"""

    response = llm.invoke([HumanMessage(content=prompt)])
    return {"final_answer": response.content}


# 8. COMPILE THE GRAPH
def run_plan_and_execute_agent(question: str, table: list, context: str) -> str:
    question_tools = build_tools(table, context)
    
    builder = StateGraph(PlanExecuteState)
    
    # Add all nodes
    builder.add_node("planner", planner_node)
    builder.add_node("executor", executor_node)
    builder.add_node("tools", ToolNode(question_tools))
    builder.add_node("update_step", update_step_node)
    builder.add_node("answer", answer_node)
    
    # Draw the edges exactly as designed
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "executor")
    
    # Loop 1: Executor <-> Tools (acting out a single step)
    builder.add_conditional_edges("executor", route_executor, {"tools": "tools", "update_step": "update_step"})
    builder.add_edge("tools", "executor")
    
    # Loop 2: Moving to the next step in the plan
    builder.add_conditional_edges("update_step", route_plan, {"executor": "executor", "answer": "answer"})
    
    builder.add_edge("answer", END)
    
    app = builder.compile()
    
    initial_state = {
        "question": question,
        "table": table,
        "context": context,
        "plan": [],
        "current_step": 0,
        "results":[],
        "messages":[],
        "final_answer": ""
    }
    
    # We increase recursion limit because P&E requires more graph hops than ReAct
    final_state = app.invoke(initial_state, config={"recursion_limit": 25})
    return final_state["final_answer"]