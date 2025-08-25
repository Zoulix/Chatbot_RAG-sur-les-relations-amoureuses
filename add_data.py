import os
import shutil
import argparse
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

def main():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env file")

    parser = argparse.ArgumentParser(description="Add new PDF documents to the vector store.")
    parser.add_argument("docs_path", type=str, help="Path to the directory containing new PDF documents.")
    args = parser.parse_args()

    if not os.path.isdir(args.docs_path):
        print(f"Error: Directory not found at {args.docs_path}")
        return

    print(f"Loading documents from {args.docs_path}...")
    loader = DirectoryLoader(args.docs_path, glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True)
    documents = loader.load()

    if not documents:
        print("No new PDF documents found.")
        return

    print(f"Loaded {len(documents)} document(s).")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)
    splits = text_splitter.split_documents(documents)
    print(f"Split documents into {len(splits)} chunks.")

    persist_directory = 'tem/chroma/'
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=api_key)

    print("Loading existing vector store...")
    vectordb = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    print(f"Adding {len(splits)} new chunks to the vector store...")
    vectordb.add_documents(splits)
    print("Successfully added new documents.")

if __name__ == "__main__":
    main()
