from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from tavily import TavilyClient
from langchain_groq import ChatGroq


load_dotenv()
tavily = TavilyClient()

@tool
def search(query: str)-> str:
    """Useful for searching the internet for current events, weather, or facts.
    The input must be a single string representing the search query.

    Args:
        query: The search query string.
    Returns:
        A dictionary containing search results from Tavily.
    """
    print(f"Searching for {query}")
    return tavily.search(query=query)

# llm=ChatGroq(model="gpt-5")
llm=ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

tools=[search]
# agent=create_agent(model=llm, tools=tools)
agent = create_agent(llm, tools=tools)

def print_hi(name):
    query = "What is the weather in Tokkio?"

    try:
        inputs = {"messages": [HumanMessage(content=query)]}
        result=agent.invoke(inputs)
        print("\nAI response :")
        print(result["messages"][-1].content)
    except Exception as e:
            print(f"Помилка при виклику: {e}")


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('PyCharm')

