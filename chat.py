from dotenv import load_dotenv
import os

from langchain_google_genai import (
  GoogleGenerativeAIEmbeddings,
  ChatGoogleGenerativeAI
)

from langchain_community.vectorstores import Chroma

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
  raise ValueError("GEMINI_API_KEY not found in .env")

embeddings = GoogleGenerativeAIEmbeddings(
  model="model/gemini-embedding-001"
)
# Load existing ChromaDB
vectorstore = Chroma(
  persist_directory="./chroma_db",
  embedding_function=embeddings
)


# create retriever

retriever = vectorstore.as_retriever(
  search_kwargs = {"k":3}
)

# Load Gemini LLM

llm = ChatGoogleGenerativeAI(
  model = 'gemini-2.5-flash',
  temperature = 0,
  api_key = api_key
)

# chat loop

while True:

  question = input("\nyou:")

  if question.lower() in ['exit','quit','q']:
    print("Goodbye")
    break

  docs = retriever.invoke(question)

  context = "\n\n".join(
    doc.page_content
    for doc in docs
  )

  # create prompt
  prompt = f"""
You are very helpful assistant answering questions about the provided documents.

Use only the information in the context below.

if the answeer cannot be ffound in the context, say:
"I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Answer:

"""

  # Generate answer
  response = llm.invoke(prompt)
  print("\n Assistant:", response.content)