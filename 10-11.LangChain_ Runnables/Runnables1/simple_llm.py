# from pydoc import text
# from dotenv import load_dotenv
# from langchain_core.prompts import PromptTemplate
# from langchain_core.output_parsers import StrOutputParser
# from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
# load_dotenv()

# # Initialize the LLM
# llm1 = HuggingFaceEndpoint(
#     repo_id="Qwen/Qwen2.5-7B-Instruct",
#     task="conversational" 
# )
# # Create a Prompt Template
# prompt = PromptTemplate(
#     input_variables=["topic"],
#     template="Suggest a catchy blog title about {topic}."
# )
# # Define the input
# topic = input('Enter a topic')

# # Format the prompt manually using PromptTemplate
# formatted_prompt = prompt.format(topic=topic)

# # Call the LLM directly
# blog_title = llm1.invoke(formatted_prompt)
# # Print the output
# print("Generated Blog Title:", blog_title)




from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()
# correct setup
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="conversational"   # ✅ IMPORTANT
)
model = ChatHuggingFace(llm=llm)
# prompt
prompt = PromptTemplate.from_template("Write a blog title about {topic}")
user_input = input("Enter a topic: ")
formatted_prompt = prompt.invoke({"topic": user_input})
# invoke chat model
response = model.invoke(formatted_prompt)
print(response.content)