from typing import TypedDict, Annotated, List, Literal
import operator
from langchain_core.messages import BaseMessage

class MultiAgentState(TypedDict):
    # The original question never changes
    question: str
    
    # Raw materials
    table: list
    context: str
    
    # Who is currently active? 
    # This is the routing variable - the "baton" in a relay race
    active_worker: Literal["supervisor", "researcher", "calculator", "writer"]
    
    # What has each worker produced?
    research_notes: str  # Researcher fills this
    calculation_result: str  # Calculator fills this
    draft_answer: str  # Writer fills this
    
    # Rolling conversation for the supervisor
    messages: Annotated[list[BaseMessage], operator.add]
    
    # Final output
    final_answer: str
