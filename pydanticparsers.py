
import os
import json

from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from pydantic import BaseModel, Field


load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

llm = ChatHuggingFace(llm=HuggingFaceEndpoint(repo_id="openai/gpt-oss-20b"))


class Tool(BaseModel):
    name: str = Field(description="Name of the tool")
    use: str = Field(description="Use of the tool")

class Tools(BaseModel):
    tools: list[Tool]

parser = PydanticOutputParser(pydantic_object=Tools)
# print("==>", parser.get_format_instructions())

prompt = PromptTemplate.from_template(
    "Return ONLY valid JSON {format_instructions}. Give 3 AI tools with name and use:"
).partial(
    format_instructions=parser.get_format_instructions()
)

chain = prompt | llm | parser

response = chain.invoke({})

# print(response)

import pandas as pd
import streamlit as st

res = response.model_dump()["tools"]
df = pd.DataFrame(res)

print(df)
# st.dataframe(df)



