from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation"
)
model=ChatHuggingFace(llm=llm)       ## model = ChatOpenAI()

#1st prompt ------------> detailed report
template1=PromptTemplate.from_template(
    template='write a detailed report on {topic}'
    # input_variables=['topic']
)

#2nd prompt ------------> summary report
template2=PromptTemplate.from_template(
    template='write a 1 line summary on the following text.\n {text}'
    # input_variables=['text']
)

parser=StrOutputParser()
chain=template1 | model | parser | template2 | model | parser
result=chain.invoke({'topic': 'black hole'})

print(result)