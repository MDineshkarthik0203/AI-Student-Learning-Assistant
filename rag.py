import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader,DirectoryLoader
from langchain_mistralai import MistralAIEmbeddings,ChatMistralAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_community.document_loaders import TextLoader
load_dotenv()
if not os.getenv("MISTRAL_API_KEY"):
    raise ValueError("MISTRAL_API_KEY not found")
loader = DirectoryLoader(
    "data",
    glob="**/*.txt",
    loader_cls=TextLoader

)
docs=loader.load()

text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=500,chunk_overlap=50
)
final_document=text_splitter.split_documents(docs)

embeddings=MistralAIEmbeddings(model="mistral-embed")
db=Chroma.from_documents(final_document,embeddings)

retriever=db.as_retriever(
    search_kwargs={"k":3}
)
llm=ChatMistralAI(model="mistral-small-latest")

prompt = ChatPromptTemplate.from_template("""
You are an AI Study Assistant for Machine Learning
and Deep Learning students.

Answer the question using only the provided context.

Explain the answer in simple language.

If possible, provide a small example.

If the answer is not present in the context,
say:

"I don't know based on the provided study notes."

Context:
{context}

Question:
{question}

Answer:
""")

def format_documents(docs):
    return "\n\n".join(
        doc.page_content
        for doc in docs
    )
rag_chain=(
    {
        "context":retriever|format_documents,
        "question":RunnablePassthrough()
    }
    | prompt
    |llm
)

