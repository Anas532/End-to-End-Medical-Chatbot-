import os
from dotenv import load_dotenv
load_dotenv()  
from src.helper import load_pdf_files, filter_to_minimal_docs, text_split, download_huggingface_embeddings
from pinecone import Pinecone
from pinecone import ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings


PINECONE_API_KEY= os.getenv("PINECONE_API_KEY")
GROQ_API_KEY= os.getenv("GROQ_API_KEY")

os.environ["PINECONE_API_KEY"]= PINECONE_API_KEY
os.environ["GROQ_API_KEY"]= GROQ_API_KEY



extracted_data = load_pdf_files("data")
minimal_docs= filter_to_minimal_docs(extracted_data)
texts_chunk= text_split(minimal_docs)

embeddings= HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

pinecone_api_key=PINECONE_API_KEY
pc = Pinecone(api_key=pinecone_api_key)


index_name = "medical-chatbot"

if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=384,  # Dimension of the embedding vectors
        metric="cosine",  # Similarity metric
        spec=ServerlessSpec(cloud="aws", region="us-east-1")  # Auto-scaling configuration
    )


docsearch = PineconeVectorStore.from_documents(
    documents=texts_chunk,
    embedding=embeddings,
    index_name=index_name
)