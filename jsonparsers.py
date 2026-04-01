
import os
import json

from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate


load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

llm = ChatHuggingFace(llm=HuggingFaceEndpoint(repo_id="openai/gpt-oss-20b"))

parser = JsonOutputParser()

format_instructions=parser.get_format_instructions()
# print("==>",format_instructions)

# prompt = PromptTemplate.from_template(
# "Give three AI tools with name and use and Return a JSON object"
# )

prompt = PromptTemplate.from_template(
    "Give 3 AI tools with name and use: \n{format_instructions}"
).partial(format_instructions=format_instructions)

chain = prompt | llm | parser

response = chain.invoke({})

import streamlit as st

st.dataframe(response['tools'])




