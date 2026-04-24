# from dotenv import load_dotenv
# from pydantic import BaseModel
# from langchain_openai import ChatOpenAI
# from langchain_anthropic import ChatAnthropic

# load_dotenv()

# llm = ChatOpenAI(model="gpt-4o-mini")  #its not free so using groq
# response = llm.invoke("what is tcp?")
# print(response)

import json
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool, save_tool

load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


# Updated supported Groq model
llm = ChatGroq(
    model="llama-3.1-8b-instant"
)
parser = PydanticOutputParser(pydantic_object=ResearchResponse)


# testing
# response = llm.invoke("What is TCP?")
# print(response.content)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a research assistant that will help generate a research paper.
            Answer the user query and use neccessary tools. 
            Wrap the output in this format and provide no other text\n{format_instructions}
            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

tools= [search_tool, wiki_tool, save_tool]
agent = create_tool_calling_agent(llm=llm, prompt=prompt, tools=tools)
agent_executor = AgentExecutor(agent=agent, tools= tools, verbose=True)

query = input("what can i help u research?")
raw_response = agent_executor.invoke({"query": query})
# print(raw_response)

try:
    # structured_response = parser.parse(raw_response.get("output")[0]["text"])
    # print(structured_response)
    output_text = raw_response["output"]

    # if model still wraps inside "properties"
    json_data = json.loads(output_text)

    if "properties" in json_data:
        json_data = json_data["properties"]

    structured_response = ResearchResponse(**json_data)

    print("\nSTRUCTURED RESPONSE:\n")
    print(structured_response)
except Exception as e:
    print("Error parsing response", e, "Raw Response - ", raw_response)