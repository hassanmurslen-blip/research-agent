from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import (
    DuckDuckGoSearchAPIWrapper,
    WikipediaAPIWrapper,
)
from langchain_core.tools import tool
from datetime import datetime
from ddgs import DDGS

search_wrapper = DuckDuckGoSearchAPIWrapper(region="us-en", max_results=5)
search = DuckDuckGoSearchRun(api_wrapper=search_wrapper)


def save_to_txt(data: str, filename: str = "research_output.txt"):
    timestamp = datetime.now().strftime("Y-%m-%d %H:%M:%S")
    formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)

    return f"Data successfuly saved to {filename}"


@tool("save_to_file")
def save_tool(data: str, filename: str = "research_output.txt") -> str:
    """Save research output text to a .txt file."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)

    return f"Data successfully saved to {filename}"


@tool("search")
def search_tool(query: str) -> str:
    """Search the web for information."""
    try:
        return search.invoke({"query": query})
    except Exception as e:
        return f"Search failed: {e}"


wiki_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=1000)
wiki = WikipediaQueryRun(api_wrapper=wiki_wrapper)


@tool("wikipedia")
def wiki_tool(query: str) -> str:
    """Search Wikipedia for factual background information."""
    try:
        return wiki.invoke({"query": query})
    except Exception as e:
        return f"Wikipedia failed: {e}. Use the search tool instead."


@tool("youtube_search")
def youtube_tool(query: str) -> str:
    """Search YouTube for educational videos on a topic and return titles, links, and descriptions."""
    try:
        results = DDGS().videos(query, region="us-en", max_results=5)
        if not results:
            results = DDGS().text(
                f"{query} site:youtube.com", region="us-en", max_results=5
            )

        output = []
        for r in results:
            title = r.get("title", "No title")
            url = r.get("content") or r.get("href", "")
            desc = r.get("description") or r.get("body", "")
            if url:
                output.append(f"Title: {title}\nLink: {url}\nDescription: {desc}")

        return "\n\n".join(output) if output else "No YouTube videos found."
    except Exception as e:
        return f"YouTube search failed: {e}"
