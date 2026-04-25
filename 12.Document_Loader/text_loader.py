from langchain_community.document_loaders import TextLoader
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation"
)
model=ChatHuggingFace(llm=llm)  
prompt = PromptTemplate(
    template='Write a summary for the following poem - \n {poem}',
    input_variables=['poem']
)
parser = StrOutputParser()
loader = TextLoader('cricket.txt', encoding='utf-8')
docs = loader.load()
print(type(docs))
print('----------------------------------------------------------------------------------------------------------')
print(len(docs))
print('---------------------------------------------------------------------------------------------------------')
print(docs[0].page_content)
print('---------------------------------------------------------------------------------------------------------')
print(docs[0].metadata)
print('--------------------------------------------------------------------------------------------------------')
chain = prompt | model | parser
print(chain.invoke({'poem':docs[0].page_content}))