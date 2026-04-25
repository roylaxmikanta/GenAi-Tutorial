from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path='Books',
    glob='*.pdf',
    loader_cls=PyPDFLoader
)
# docs = loader.load()
docs = loader.lazy_load()

for document in docs:
    print(document.page_content)  # Print the content of the document
    print(document.metadata)      # Print the metadata of the document