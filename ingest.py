from dotenv import load_dotenv
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()
print("API key loaded:", bool(os.getenv("GEMINI_API_KEY")))


loader = PyPDFLoader("./data/IoT Case Study Assignment.pdf")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size = 100, chunk_overlap  = 20)

chunks = splitter.split_documents(documents)


print("Pages:", len(documents))
# print("docs: ", documents)
# print("docs: ", chunks[1].page_content)
print("chunks:", len(chunks))


# create embeddings

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    api_key=os.getenv("GEMINI_API_KEY")
)

vectorestore = Chroma.from_documents(
  documents = chunks,
  embedding = embeddings,
  persist_directory = "./chroma_db"
)

print("Vector database created successfully")

