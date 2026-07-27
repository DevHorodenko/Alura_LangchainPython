from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings # Import do langchain para google gemini
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()  # Carrega variáveis de ambiente do arquivo .env
api_key = os.getenv("GOOGLE_API_KEY")  # Obtém a chave da API do Google do arquivo .env

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=api_key)  # Inicializa o modelo de linguagem do Google Gemini com a chave da API

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

documento = TextLoader(
    "documentos/GTB_gold_Nov23.txt",
    encoding="utf-8"
).load()  # Carrega o documento de texto

pedacos = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # Tamanho máximo de cada pedaço de texto
    chunk_overlap=100  # Sobreposição entre pedaços de texto
).split_documents(documento)  # Divide o documento em pedaços menores

dados_recuperados = FAISS.from_documents(
    pedacos, 
    embeddings
).as_retriever(search_kwargs={"k": 2})  # Cria um índice FAISS a partir dos pedaços de texto e embeddings

prompt_consulta_seguro = ChatPromptTemplate.from_messages(
    [
        ("system", "Responda usando exclusivamente as informações fornecidas."),
        ("human", "{query}\n\nContexto: \n{context}\n\nResposta:")
    ]
)

cadeia = prompt_consulta_seguro | model | StrOutputParser()  # Cria uma cadeia de processamento que inclui o prompt, o modelo e o parser de saída

def responder(pergunta: str):
    trechos = dados_recuperados.invoke(pergunta)  # Recupera os trechos relevantes do documento com base na pergunta
    contexto = "\n".join([um_trecho.page_content for um_trecho in trechos])  # Concatena o conteúdo dos trechos recuperados
    return cadeia.invoke({
        "query": pergunta,
        "context": contexto
    })

print(responder("Como devo proceder caso tenha um item roubado?"))  # Exemplo de uso da função responder para uma pergunta específica