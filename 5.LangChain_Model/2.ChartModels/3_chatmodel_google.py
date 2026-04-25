from langchain.chat_models import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

model = ChatAnthropic(model='gemini-1.5-pro')

result = model.invoke('What is the capital of India')

print(result.content)