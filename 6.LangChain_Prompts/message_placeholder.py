# from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
# from langchain_core.messages import HumanMessage, SystemMessage


# #chattemplate
# chat_template = ChatPromptTemplate.from_messages([
#     ('system', 'You are a helpful customer support agent'),
#     MessagesPlaceholder(variable_name="chat_history"),
#     ('human', '{query}')
# ])


# # chat_history=[]
# # #load chat history
# # with open('chat_history.txt','r') as f:
# #     chat_history.append(f.readlines())
# # print(chat_history)

# chat_history = [
#     ("human", "I want to request a refund for my order #12345."),
#     ("assistant", "Your refund request has been initiated.")
# ]


# #creat prompt
# prompt=chat_template.invoke({'query':'What is the status of my order?', 'chat_history':chat_history})
# print(prompt)














from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
# chat template
chat_template = ChatPromptTemplate([
    ('system','You are a helpful customer support agent'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human','{query}')
])

chat_history = []
# load chat history
with open('chat_history.txt') as f:
    chat_history.extend(f.readlines())

print(chat_history)

# create prompt
prompt = chat_template.invoke({'chat_history':chat_history, 'query':'Where is my refund'})

print(prompt)