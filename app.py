import os
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables from .env file
load_dotenv()

# Set up API keys and LangSmith tracing
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")

# 1. Create Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the query."),
        ("user", "Question: {question}"),
    ]
)

# 2. Streamlit UI Elements
st.title("LangChain Demo with Groq API")
input_text = st.text_input("Search the topic you want")

# 3. Initialize Model and Output Parser
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7
)

output_parser = StrOutputParser()

# 4. Construct Chain using LCEL (LangChain Expression Language)
chain = prompt | llm | output_parser

# 5. Handle Execution
if input_text:
    response = chain.invoke({"question": input_text})
    st.write(response)