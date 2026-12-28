from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from langchain.chat_models import init_chat_model

import os
from dotenv import load_dotenv

load_dotenv(override=True)

os.environ["LANGSMITH_PROJECT"] = "AgenticAI"
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGSMITH_TRACING"] = "true"

llm = ChatGroq(model="openai/gpt-oss-20b")


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def make_tool_graph():
    # Graph with tool call
    @tool
    def add(a: float, b: float) -> float:
        """
        Add two number
        """
        return a + b

    tools = [add]
    tool_node = ToolNode([add])

    lllm_with_tool = llm.bind_tools([add])

    def call_llm_model(state: State):
        return {"messages": [lllm_with_tool.invoke(state["messages"])]}

    ##Graph builder
    builder = StateGraph(State)

    # Nodes
    builder.add_node("tool_calling_llm", call_llm_model)
    builder.add_node("tools", ToolNode(tools))

    # Add Edges
    builder.add_edge(START, "tool_calling_llm")
    builder.add_conditional_edges("tool_calling_llm", tools_condition)
    builder.add_edge("tools", "tool_calling_llm")

    ##Compile
    graph = builder.compile()

    return graph


if __name__ == "__main__":
    graph = make_tool_graph()
    result = graph.invoke({"messages": [{"role": "user", "content": "What is 5 + 7?"}]})
    print(result["messages"][-1].content)
