import os
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# Load environment variables
load_dotenv()

# 1. Page Configuration
st.set_page_config(page_title="GenAI Assistant", page_icon="🤖")
st.title("🤖 React Code Generator")

# 2. Setup API Key input in sidebar if not set in environment
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    api_key = st.sidebar.text_input("OpenAI API Key", type="password")

if not api_key:
    st.info("Please add your OpenAI API Key to continue.")
    st.stop()

# 3. Setup LangChain Chat History inside Streamlit Session State
history = StreamlitChatMessageHistory(key="langchain_messages")

# 4. Initialize Model & Prompt
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7, api_key=api_key)

template = ChatPromptTemplate.from_messages([
    ("system", "You are a senior React developer. Generate efficient, reusable React code. "
     "Follow best practices: functional components, hooks, clean state management, "
     "no unnecessary comments, no console logs unless required."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "Generate a React component for: {input}")
])

parser = StrOutputParser()

base_chain = template | llm | parser

# Wrap chain with Streamlit-compatible memory
chain_with_history = RunnableWithMessageHistory(
    base_chain,
    lambda session_id: history,
    input_messages_key="input",
    history_messages_key="history"
)

# 5. Display past messages from chat history
for msg in history.messages:
    # Convert LangChain message types ("human" / "ai") to Streamlit roles ("user" / "assistant")
    role = "user" if msg.type == "human" else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# 6. Process new user input
if prompt := st.chat_input("What would you like to ask?"):
    # Display human message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Stream AI response
    with st.chat_message("assistant"):
        response_stream = chain_with_history.stream(
            {"input": prompt},
            config={"configurable": {"session_id": "any"}}
        )
        st.write_stream(response_stream)