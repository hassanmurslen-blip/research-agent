import os
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool, save_tool

load_dotenv(override=True)


class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


# Build the agent once and cache it so the app stays fast
@st.cache_resource
def load_agent():
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    parser = PydanticOutputParser(pydantic_object=ResearchResponse)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a research assistant. Answer the user's question using the tools. "
                "Return the output only in this format:\n{format_instructions}",
            ),
            ("placeholder", "{chat_history}"),
            ("human", "{query}"),
            ("placeholder", "{agent_scratchpad}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    tools = [search_tool, wiki_tool, save_tool]
    agent = create_tool_calling_agent(llm=llm, prompt=prompt, tools=tools)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=False)
    return executor, parser


agent_executor, parser = load_agent()

# UI
st.title("AI Research Agent")
query = st.text_input("What do you want to research?")

if st.button("Research") and query:
    with st.spinner("Researching..."):
        try:
            raw_response = agent_executor.invoke({"query": query})
            output = raw_response["output"]

            if isinstance(output, list):
                output = output[0]["text"]

            result = parser.parse(output)

            st.subheader(result.topic)
            st.write(result.summary)

            st.write("**Tools used:**", ", ".join(result.tools_used))
            if result.sources:
                st.write("**Sources:**")
                for src in result.sources:
                    st.write(f"- {src}")
        except Exception as e:
            st.error(f"Error: {e}")
# --- Show saved .txt files on the interface ---
st.divider()
st.subheader("Saved Files")

txt_files = sorted(f for f in os.listdir(".") if f.endswith(".txt"))

if txt_files:
    selected_file = st.selectbox("Choose a file to view", txt_files)
    with open(selected_file, "r", encoding="utf-8") as f:
        content = f.read()

    st.text_area("File Content", content, height=250)
    st.download_button(
        label=f"Download {selected_file}",
        data=content,
        file_name=selected_file,
        mime="text/plain",
    )
else:
    st.info("No saved files yet. Ask the agent to save a result to a file.")
