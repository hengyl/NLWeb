# Copyright (c) 2025 Microsoft Corporation.
# Licensed under the MIT License

"""
This file is the entry point for the NLWeb Sample App as agent.

WARNING: This code is under development and may undergo changes in future releases.
Backwards compatibility is not guaranteed at this time.
"""

from typing import Dict, TypedDict, List, Any
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END, MessagesState
from langchain_core.messages import AIMessage
from azure.ai.agentshosting import from_langgraph

from aiohttp import web
from core.baseHandler import NLWebHandler
import json

load_dotenv()

# Define the state structure
class GraphState(TypedDict):
    query: str
    search_results: str

# Initialize Azure OpenAI
async def run_nlweb(state: MessagesState) -> MessagesState:
    # Get the content from the last message properly
    last_user_message = state['messages'][-1].content

    query_params: Dict[str, Any] = {
        "query": last_user_message,
        "streaming": "false",
    }
    handler = NLWebHandler(query_params, None)
    # Run the query - it will return the complete response
    result = await handler.runQuery()
    responsestr = web.json_response(result)

    agent_response = AIMessage(content=extract_results_from_json(responsestr.text))
    # Return new state with the agent's message appended
    return {
        **state,
        "messages": state["messages"] + [agent_response]
    }   

def extract_results_from_json(json_string) -> str:
    """
    Extract and format name, url, and description from NLWeb JSON results.
    """
    try:
        # Parse the JSON data
        data = json.loads(json_string)
        
        output_lines = []
        
        # Extract results from the content array
        if isinstance(data, list) and len(data) > 0:
            # Get the first item which contains the results
            first_item = data[0]
            
            if 'content' in first_item:
                content_items = first_item['content']
                
                output_lines.append(f"Found {len(content_items)} results:")
                output_lines.append("")
                
                for i, item in enumerate(content_items, 1):
                    name = item.get('name', 'N/A')
                    url = item.get('url', 'N/A')
                    description = item.get('description', 'N/A')
                    score = item.get('score', 'N/A')
                    
                    output_lines.append(f"--- Result {i} ---")
                    output_lines.append(f"Name: {name}")
                    output_lines.append(f"URL: {url}")
                    output_lines.append(f"Score: {score}")
                    output_lines.append(f"Description: {description}")
                    output_lines.append("")
            else:
                output_lines.append("No 'content' field found in the data")
        else:
            output_lines.append("Invalid data structure - expected a list with at least one item")
            
        return "\n".join(output_lines)
            
    except json.JSONDecodeError as e:
        return f"Error parsing JSON: {e}"
    except Exception as e:
        return f"Error processing data: {e}"


# Create the workflow graph
workflow = StateGraph(MessagesState)

# Add nodes
workflow.add_node("nlweb", run_nlweb)

# Define the flow
workflow.set_entry_point("nlweb")
workflow.add_edge("nlweb", END)

agent = workflow.compile()

if __name__ == "__main__":

    print(agent.get_graph().draw_ascii())
    # Host the langgraph agent
    adapter = from_langgraph(agent)
    adapter.run()
