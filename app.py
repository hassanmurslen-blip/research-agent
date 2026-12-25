import os
import shutil
import uuid
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.tools import tool
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool, youtube_tool

load_dotenv(override=True)


if "GOOGLE_API_KEY" not in os.environ and "GOOGLE_API_KEY" in st.secrets:
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]


class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


if "uid" not in st.query_params:
    st.query_params["uid"] = str(uuid.uuid4())

user_id = "".join(c for c in st.query_params["uid"] if c.isalnum() or c == "-")
if not user_id:
    user_id = str(uuid.uuid4())
    st.query_params["uid"] = user_id

user_folder = os.path.join("user_files", user_id)
os.makedirs(user_folder, exist_ok=True)


@tool("save_to_file")
def user_save_tool(data: str, filename: str = "research_output.txt") -> str:
    """Save research output text to a .txt file."""
    safe_name = os.path.basename(filename)
    if not safe_name.endswith(".txt"):
        safe_name += ".txt"

    file_path = os.path.join(user_folder, safe_name)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"

    with open(file_path, "a", encoding="utf-8") as f:
        f.write(formatted_text)

    return f"Data successfully saved to {safe_name}"


@st.cache_resource
def load_llm():
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash")


def get_agent():
    llm = load_llm()
    parser = PydanticOutputParser(pydantic_object=ResearchResponse)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a research and student study assistant. Answer the user's question using the tools. "
                "When helpful (or when asked about YouTube/study videos), use youtube_search to include relevant "
                "YouTube links with short descriptions and key points. "
                "Return the output only in this format:\n{format_instructions}",
            ),
            ("placeholder", "{chat_history}"),
            ("human", "{query}"),
            ("placeholder", "{agent_scratchpad}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    tools = [search_tool, wiki_tool, youtube_tool, user_save_tool]
    agent = create_tool_calling_agent(llm=llm, prompt=prompt, tools=tools)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=False)
    return executor, parser


# UI
st.title("AI Research Agent")

language = st.selectbox(
    "Response Language",
    ["English", "Roman Urdu", "Urdu (اردو)"],
)

query = st.text_input("What do you want to research?")

if st.button("Research") and query:
    with st.spinner("Researching..."):
        try:
            agent_executor, parser = get_agent()
            full_query = (
                f"{query}\n\n"
                f"Write the topic and summary in {language}. "
                f"Keep URLs, YouTube links, and tool names as they are."
            )
            raw_response = agent_executor.invoke({"query": full_query})
            output = raw_response["output"]

            if isinstance(output, list):
                output = output[0]["text"]

            result = parser.parse(output)
            st.session_state["last_result"] = result
            st.rerun()
        except Exception as e:
            st.error(f"Error: {e}")

if "last_result" in st.session_state:
    result = st.session_state["last_result"]
    st.subheader(result.topic)
    st.write(result.summary)
    st.write("**Tools used:**", ", ".join(result.tools_used))
    if result.sources:
        st.write("**Sources:**")
        for src in result.sources:
            st.write(f"- {src}")


st.divider()
st.subheader("Saved Files")

txt_files = sorted(f for f in os.listdir(user_folder) if f.endswith(".txt"))

if txt_files:
    selected_file = st.selectbox("Choose a file to view", txt_files)
    file_path = os.path.join(user_folder, selected_file)
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    st.text_area("File Content", content, height=250)
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="Download",
            data=content,
            file_name=selected_file,
            mime="text/plain",
        )
    with col2:
        if st.button("Clear My Files"):
            shutil.rmtree(user_folder, ignore_errors=True)
            os.makedirs(user_folder, exist_ok=True)
            st.rerun()
else:
    st.info("No saved files yet. Ask the agent to save a result to a file.")
