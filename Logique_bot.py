import google.generativeai as genai
from langchain.text_splitter import RecursiveCharacterTextSplitter, CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings #embedding
from langchain_google_genai import ChatGoogleGenerativeAI #llm
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory #memory
from langchain.chains import ConversationalRetrievalChain
from dotenv import load_dotenv
import os
import shutil

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0, google_api_key=api_key)

embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=api_key)

base_dir = os.path.join(os.getcwd(), "Docs")
loaders = [
    PyPDFLoader(os.path.join(base_dir, "Relation amoureuse.pdf")),
    PyPDFLoader(os.path.join(base_dir, "L’incroyable pouvoir de l’amour.pdf"))
]
docs =[]
for loader in loaders:
  docs.extend(loader.load())

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1500,
    chunk_overlap = 150
)

splits = text_splitter.split_documents(docs)

persist_directory = 'tem/chroma/'


if os.path.exists(persist_directory):
    shutil.rmtree(persist_directory)

vectordb = Chroma.from_documents(
    documents=splits,
    embedding=embeddings,
    persist_directory=persist_directory
)

#Build Template
template = """
Utilisez les éléments de contexte suivants pour répondre à la question finale. Si vous ne connaissez pas la réponse, dites-le simplement, sans inventer de réponse. Réponds toujours en français.

{context}

Question : {question}
Réponse utile : """
prompt = PromptTemplate.from_template(template)

# Memory
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

#question_generator_chain = LLMChain(llm=llm, prompt=prompt)

retriever=vectordb.as_retriever()
qa = ConversationalRetrievalChain.from_llm(
    llm,
    retriever=retriever,
    memory=memory,
    combine_docs_chain_kwargs={'prompt': prompt}
)

question = "Quels sont les sources de conflits dans un couple ?"
result = qa.invoke({"question": question})
print(f"Réponse 1: {result['answer']}")

question2 = "Comment les résoudre ?"
result = qa.invoke({"question": question2})
print(f"Réponse 2: {result['answer']}")