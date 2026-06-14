from langchain_core.tools import tool
from langchain_community.utilities import WikipediaAPIWrapper, DuckDuckGoSearchAPIWrapper
from datetime import datetime

@tool
def search_tool(query: str) -> str:
    """Search the web for information on a given query."""
    search = DuckDuckGoSearchAPIWrapper()
    return search.run(query)

@tool
def wiki_tool(query: str) -> str:
    """Look up a topic on Wikipedia and return a short summary."""
    api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=500)
    return api_wrapper.run(query)

@tool
def save_tool(data: str) -> str:
    """Save research data to a text file called research_output.txt."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H-%M-%S")
    formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"
    with open("research_output.txt", "a", encoding="utf-8") as f:
        f.write(formatted_text)
    return "Data successfully saved to research_output.txt"
