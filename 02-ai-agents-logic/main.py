from pickle import LIST
from pydoc import describe

from black.cache import FileData
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field
from typing import List

load_dotenv()


class Source(BaseModel):
    """Schema for search used by the agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer anf sources"""

    answer: str = Field(description="The agent`s answer to the search query")
    sources: List[Source] = Field(
        default_factory=list,
        description="List of sources that the agent will use to search",
    )


# llm=ChatGroq(model="gpt-5")
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

tools = [TavilySearch()]

agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    query = "Search for 3 job posting for ai engineer using langchain in Ukrainian companies on Linkedin and list their detailes in AI/ML engineering"

    try:
        inputs = {"messages": [HumanMessage(content=query)]}
        result = agent.invoke(inputs)
        print("\nAI response :")
        print(result["messages"][-1].content)
    except Exception as e:
        print(f"Помилка при виклику: {e}")


# Press the green button in the gutter to run the script.
if __name__ == "__main__":
    main()
