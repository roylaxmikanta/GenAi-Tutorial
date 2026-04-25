from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.document_loaders import PyPDFLoader
# Load the document
loader = PyPDFLoader("Rezume.pdf")  #Ensure you have a docs.txt file with content to test
documents = loader.load()

# Split the text into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)

# Use HuggingFace embeddings 
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
# Store in FAISS
vectorstore = FAISS.from_documents(docs, embeddings)

# Create retriever
retriever = vectorstore.as_retriever()

# Setup Qwen model (HuggingFace)
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="conversational"
)
model = ChatHuggingFace(llm=llm)
# Query
query = "What are the key takeaways from the document?"
retrieved_docs = retriever.invoke(query)

#combine Retrived text into a single prompt
retrieved_text = "\n".join([doc.page_content for doc in retrieved_docs])

prompt = f"Based on the following retrieved information, answer the question: {query}\n\n{retrieved_text}"
response = model.invoke(prompt)

# Print the response
print(response.content)