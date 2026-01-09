from typing import List

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
# from tavily import TavilyClient
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field

load_dotenv()

# tavily = TavilyClient()

# @tool
# def search(query:str) -> str:
#     """
#     Tool that serches over the internet
#     Args:
#         query: query to search for
#     Returns:
#         The search result
#     """
#     print(f"searchig for {query}")
#     # return "Pune weather is good"
#     return tavily.search(query=query)

# tavily_search=TavilySearch(max_results=3)

class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(
        default_factory=list, description="List of sources used to generate the answer"
    )

llm = ChatOllama(model="gpt-oss:20b")
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    result=agent.invoke({"messages":HumanMessage(content="search for 3 job postings for an ai engineer using langchain in the Pune(India) area on linkedin and list their details?")})
    print(result)


if __name__ == "__main__":
    main()
