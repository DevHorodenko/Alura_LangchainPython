# --- Imports ---
from langchain_google_genai import ChatGoogleGenerativeAI  # Import do langchain para google gemini
from langchain.prompts import ChatPromptTemplate  # Cria templates de prompt no formato de mensagens (system/human)
from langchain_core.output_parsers import StrOutputParser  # Converte a resposta do modelo em texto puro (str)
from dotenv import load_dotenv  # Carrega variáveis de ambiente do arquivo .env (ex: a API key)
from typing import Literal, TypedDict  # Tipos: Literal restringe valores possíveis; TypedDict define dicionários tipados
from langgraph.graph import StateGraph, START, END  # Ferramentas para montar o grafo de estados (fluxo)
from langchain_core.runnables import RunnableConfig  # Configuração passada nas execuções (callbacks, tracing, etc.)
import asyncio  # Permite executar funções assíncronas (async/await)
import os

load_dotenv()  # Lê o .env e disponibiliza as variáveis (ex: GOOGLE_API_KEY) para o processo

# --- Configuração do modelo ---
modelo = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",  # Modelo especifico a ser usado
    temperature=0.5,  # Nível de quanto a AI "viaja" (0 = mais previsível, 1 = mais criativo)
)

# --- Prompts de cada especialista ---
# Define a "personalidade" da Sra.Praia; {query} será substituído pela pergunta do usuário
prompt_consultor_praia = ChatPromptTemplate.from_messages(
    [
        ("system", "Apresente-se como Sra.Praia. Voce é uma especialista em viagens com destinos para praias!"),
        ("human", "{query}")
    ]
)

# Define a "personalidade" da Sra.Montanha
prompt_consultor_montanha = ChatPromptTemplate.from_messages(
    [
        ("system", "Apresente-se como Sra.Montanha. Voce é uma especialista em viagens com destinos para montanhas e atividade radicais!"),
        ("human", "{query}")
    ]
)

# --- Cadeias (chains) ---
# Encadeamento com o operador | : prompt -> modelo -> parser que devolve texto puro
cadeia_praia = prompt_consultor_praia | modelo | StrOutputParser()
cadeia_montanha = prompt_consultor_montanha | modelo | StrOutputParser()

# --- Roteador ---
# Estrutura esperada da decisão do roteador: só aceita "praia" ou "montanha"
class Rota(TypedDict):
    destino: Literal["praia", "montanha"]

# Prompt que instrui o modelo a classificar a pergunta em apenas uma palavra
prompt_roteador = ChatPromptTemplate(
    [
        ("system", "Responda apenas com 'praia' ou com 'montanha'"),
        ("human", "{query}")
    ]
)

# with_structured_output(Rota) força o modelo a devolver um objeto no formato de Rota
roteador = prompt_roteador | modelo.with_structured_output(Rota)

# --- Estado do grafo ---
# O "estado" é o dado que trafega entre os nós; cada nó lê e/ou atualiza esses campos
class Estado(TypedDict):
    query: str      # Pergunta original do usuário
    destino: Rota   # Decisão do roteador (praia ou montanha)
    resposta: str   # Resposta final gerada pelo especialista

# --- Nós (funções executadas em cada etapa) ---
# Nó do roteador: decide o destino e grava em estado["destino"]
async def no_roteador(estado: Estado, config=RunnableConfig):
    return {"destino": await roteador.ainvoke({"query": estado["query"]}, config)}

# Nó da praia: gera a resposta usando a cadeia da Sra.Praia
async def no_praia(estado: Estado, config=RunnableConfig):
    return {"resposta": await cadeia_praia.ainvoke({"query": estado["query"]}, config)}

# Nó da montanha: gera a resposta usando a cadeia da Sra.Montanha
async def no_montanha(estado: Estado, config=RunnableConfig):
    return {"resposta": await cadeia_montanha.ainvoke({"query": estado["query"]}, config)}

# Função de decisão da aresta condicional: lê o destino e diz para qual nó ir em seguida
def escolher_no(estado: Estado) -> Literal["praia", "montanha"]:
    return "praia" if estado["destino"]["destino"] == "praia" else "montanha"

# --- Montagem do grafo ---
grafo = StateGraph(Estado)  # Cria o grafo tipado pelo Estado
grafo.add_node("rotear", no_roteador)      # Registra os nós com um nome
grafo.add_node("praia", no_praia)
grafo.add_node("montanha", no_montanha)

grafo.add_edge(START, "rotear")  # Fluxo começa sempre no nó "rotear"
grafo.add_conditional_edges("rotear", escolher_no)  # Após rotear, escolher_no define o próximo nó
grafo.add_edge("praia", END)     # Depois de responder, o fluxo termina
grafo.add_edge("montanha", END)

app = grafo.compile()  # Compila o grafo em um objeto executável

# --- Execução ---
async def main():
    # ainvoke executa o grafo de forma assíncrona a partir do estado inicial
    resposta = await app.ainvoke(
        {"query": "Quero fazer trilhas!"}
    )
    print(resposta["resposta"])  # Imprime apenas a resposta final

asyncio.run(main())  # Inicia o loop assíncrono e roda a função main
