# from langchain_openai import ChatOpenAI
# from langchain_core.prompts import PromptTemplate
# from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFaceEndpoint
# from langchain.chains import LLMChain
# # Load LLM (Hugging Face model)
# llm = HuggingFaceEndpoint(
#     repo_id="Qwen/Qwen2.5-7B-Instruct",
#     task="conversational"
# )
# model = ChatHuggingFace(llm=llm)

# # Create Prompt Template
# prompt = PromptTemplate(
#     input_variables=["topic"],
#     template="Suggest a catchy blog title about {topic}."
# )
# #create an LLMChain
# # chain=LLMChain(llm=model, prompt=prompt)
# chain = prompt | llm

# #run the chain with a specific topic
# topic = input("Enter a topic: ")
# output = chain.invoke(topic=topic)

# # Print result
# print("Generated Blog Title:", output)










from itertools import chain
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

# HuggingFace model
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="conversational"
)

model = ChatHuggingFace(llm=llm)

# Prompt
prompt = PromptTemplate(
    input_variables=["topic"],
    template="Suggest a catchy blog title about {topic}."
)

# Chain (NEW WAY)
chain = prompt | model

# Run
result = chain.invoke({"topic": "cricket"})

print(result.content)