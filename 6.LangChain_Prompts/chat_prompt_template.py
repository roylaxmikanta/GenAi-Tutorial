from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage


# chat_template=ChatPromptTemplate.from_messages([
#     SystemMessage(content="You are a helpful {domain} expert."),
#     HumanMessage(content='Explain in simple terms, what is {topic}.'), -------------------------------------------> problem on this technique
# ])


chat_template = ChatPromptTemplate([   #----------------------> this is for multiple message template
    ('system', 'You are a helpful {domain} expert'),
    ('human', 'Explain in simple terms, what is {topic}')
])

prompt=chat_template.invoke({'domain':'math','topic':'calculus'})

print(prompt)