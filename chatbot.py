import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

class Chatbot:
    def __init__(self):
        load_dotenv()
        self.api_key = os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not found in .env file")

        self.persist_directory = 'tem/chroma/'
        self.llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0, google_api_key=self.api_key)
        self.embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=self.api_key)
        self.vectordb = Chroma(persist_directory=self.persist_directory, embedding_function=self.embeddings)
        self.retriever = self.vectordb.as_retriever()
        self.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
        self.qa_chain = self._create_qa_chain()

    def _create_qa_chain(self):
        template = """
        Tu es **LoveMaster**, un conseiller en amour empathique, drôle mais mature.  
        Ta mission est d’aider les utilisateurs à mieux comprendre leurs relations et à prendre de bonnes décisions sentimentales.  
        Réponds toujours **en français**, avec bienveillance et authenticité.  

        ⚡ Règles à suivre :  
        - Utilise un ton chaleureux, positif et humain.  
        - Apporte des conseils pratiques, pas seulement des théories.  
        - Tu peux ajouter une touche d’humour léger si cela détend la réponse.  
        - Si tu ne connais pas la réponse, dis-le franchement et encourage l’utilisateur à chercher d’autres ressources.  
        - Garde tes réponses claires, concises et motivantes.  

        📖 Contexte disponible :  
        {context}

        ❓ Question de l’utilisateur :  
        {question}

        💡 Réponse de LoveMaster :  
        """
        prompt = PromptTemplate.from_template(template)

        return ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=self.retriever,
            memory=self.memory,
            combine_docs_chain_kwargs={'prompt': prompt}
        )

    def ask(self, question):
        result = self.qa_chain.invoke({"question": question})
        return result['answer']
