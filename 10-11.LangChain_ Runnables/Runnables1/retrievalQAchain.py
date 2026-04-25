# from langchain_community.document_loaders import TextLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import FAISS
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain.chains import RetrievalQA
# from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

# # Load the document
# loader = TextLoader("docs.txt")  # Ensure docs.txt exists
# documents = loader.load()

# # Split the text into smaller chunks
# text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
# docs = text_splitter.split_documents(documents)

# # Convert text into embeddings & store in FAISS (Vector DB)
# vectorstore = FAISS.from_documents(docs, HuggingFaceEmbeddings())

# # Create a retriever (this fetches relevant documents)
# retriever = vectorstore.as_retriever()

# # Initialize LLM
# llm = HuggingFaceEndpoint(
#     repo_id="Qwen/Qwen2.5-7B-Instruct",
#     task="conversational"
# )
# model = ChatHuggingFace(llm=llm)
# # Create Retrieval QA chain
# qa_chain = RetrievalQA.from_chain_type(
#     llm=llm,
#     retriever=retriever
# )

# # Query
# query = "What are the key takeaways from the document?"

# # Get result
# result = qa_chain.run(query)

# print("Result:", result)


















from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

# Load document
loader = TextLoader("docs.txt")
documents = loader.load()

# Split
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)

# Embeddings
embeddings = HuggingFaceEmbeddings()
vectorstore = FAISS.from_documents(docs, embeddings)

# Retriever
retriever = vectorstore.as_retriever()

# Model
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="conversational"
)
model = ChatHuggingFace(llm=llm)

# RetrievalQA
qa_chain = RetrievalQA.from_chain_type(
    llm=model,
    retriever=retriever
)

# Query
query = "What are the key takeaways from the document?"

# Result
result = qa_chain.invoke({"query": query})
print("Result:", result["result"])