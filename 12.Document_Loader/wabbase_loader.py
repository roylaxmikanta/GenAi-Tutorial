from langchain_community.document_loaders import WebBaseLoader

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
    template='Answer the following question\n {question} from the following text- \n {text}',
    input_variables=['question', 'text']
)
parser = StrOutputParser()

url='https://leetcode.com/u/lkr_15/'
loader = WebBaseLoader(url)
docs = loader.load()
# print('----------------------------------------------------------------------------------------------------------')
# print(type(docs))
# print('----------------------------------------------------------------------------------------------------------')
# print(len(docs))  
# print('---------------------------------------------------------------------------------------------------------')
# print(docs)
# print('---------------------------------------------------------------------------------------------------------')

chain= prompt | model | parser
answer=chain.invoke({
    'question':'What is the name of the user and how many problems have been solved by the user?',
    'text':docs[0].page_content})
print(answer)