#importing necessary libraries
from langchain_openai import OpenAI
from dotenv import load_dotenv

#load api key of openAi from .env file
load_dotenv()


#creat an object of OpenAI class and specify the model to be used
llm = OpenAI(model='gpt-3.5-turbo-instruct')

result = llm.invoke("What is the capital of India")

print(result)