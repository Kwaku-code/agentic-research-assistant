from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_anthropic import ChatAnthropic
from langchain.agents import create_agent          # LangChain v1 API
from langchain_core.messages import HumanMessage
from tools import search_tool, wiki_tool, save_tool
import json

load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

llm = ChatAnthropic(model="claude-haiku-4-5")

tools = [search_tool, wiki_tool, save_tool]

SYSTEM_PROMPT = """
You are a research assistant that will help generate a research paper.
Answer the user query and use the necessary tools.

You MUST respond with ONLY a valid JSON object in this exact format, no other text:
{
  "topic": "the research topic",
  "summary": "a detailed summary of findings",
  "sources": ["source1", "source2"],
  "tools_used": ["tool1", "tool2"]
}
"""

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT
)

query = input("What can I help you research? ")

raw_response = agent.invoke({
    "messages": [HumanMessage(content=query)]
})

# The response is a graph state dict — extract the last message
output_text = raw_response["messages"][-1].content

try:
    # Strip markdown code fences if the model wraps output in them
    clean = output_text.strip()
    if clean.startswith("```"):
        clean = clean.split("```")[1]
        if clean.startswith("json"):
            clean = clean[4:]
    structured_response = ResearchResponse(**json.loads(clean.strip()))
    print(structured_response)
except Exception as e:
    print("Error parsing response:", e)
    print("Raw output:", output_text)
