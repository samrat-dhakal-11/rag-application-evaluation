import os
import re
import glob

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone,ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()

# document loading 

DATA_DIR="data"

def load_transcripts():
    docs=[]
    
    for path in glob.glob(f"{DATA_DIR}/*.vtt"):
        lines=[]
        for line in open(path,encoding="utf-8"):
            line=line.strip()
            if not line or line=="WEBVTT" or "-->" in line:
                continue
            lines.append(line)
            
        text=" ".join(lines)
        session=re.search(r"Session[ _]*(\d+)",path).group(1)  # type: ignore
        docs.append(Document(page_content=text,metadata={'session':session}))
    
    return docs


#index for pinecone

index_name="rag-evaluation-docs"

    
def load_store():
    
    pc=Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
    
    if not index_name in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=3072,
            metric="cosine",
            spec=ServerlessSpec(cloud='aws',region="us-east-1")
        )
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    index=pc.Index(index_name)
    
    if index.describe_index_stats().total_vector_count > 0:
        return PineconeVectorStore(index=index,embedding=embeddings)
    
    docs = load_transcripts()

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    ).split_documents(docs)
    
    return PineconeVectorStore.from_documents(documents=chunks,embedding=embeddings,index_name=index_name)


def build_retriever():
    return load_store().as_retriever(search_kwargs={"k": 5})

if __name__ == "__main__":

    retriever = build_retriever()

    results = retriever.invoke("what is benchmark")
    
    for r in results:
        print(f"[Session {r.metadata['session']}] {r.page_content[:150]}...\n")