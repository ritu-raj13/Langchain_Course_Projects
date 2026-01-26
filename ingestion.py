import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()


def main():
    print("Loading.....")
    loader = TextLoader(file_path="mediumblog1.txt", encoding="UTF-8")
    document = loader.load()

    print("Splitting.....")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(document)
    print(f"created {len(texts)} chunks")

    embeddings=OllamaEmbeddings(model="mxbai-embed-large")

    print("Ingesting.....")
    PineconeVectorStore.from_documents(documents=texts, embedding=embeddings, index_name=os.environ['INDEX_NAME'])
    print("Finish.....")



if __name__ == "__main__":
    main()
