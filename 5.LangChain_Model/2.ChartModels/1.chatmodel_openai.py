from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    max_tokens=50
)

result = model.invoke("Write a 5 line poem on cricket")




print(result)          #print many things
print(result.content)  #print only answer







#temperature
#temperature, is a parameter that controls the randomness of a language model's output. It affects how creative or deterministic the responses are.
#Lower values (0.08.3) More deterministic and predictable.
#Higher values (0.7-1.5) More random, creative, and diverse.


#max_completion_tokens
#max_completion_tokens, is a parameter that limits the number of tokens (words or subwords) that the language model can generate in a single response.