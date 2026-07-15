from langchain_google_genai import ChatGoogleGenerativeAI #Import do langchain para google gemini
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from typing import Literal, TypedDict
import os

load_dotenv()

modelo = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", # Modelo especifico a ser usado
    temperature=0.5, # Nível de quanto a AI "viaja"
)

prompt_consultor_praia = ChatPromptTemplate.from_messages(
    [
        ("system", "Apresente-se como Sra.Praia. Voce é uma especialista em viagens com destinos para praias!"),
        ("human", "{query}")
    ]
)

prompt_consultor_montanha = ChatPromptTemplate.from_messages(
    [
        ("system", "Apresente-se como Sra.Montanha. Voce é uma especialista em viagens com destinos para montanhas e atividade radicais!"),
        ("human", "{query}")
    ]
)

cadeia_praia = prompt_consultor_praia | modelo | StrOutputParser()
cadeia_montanha = prompt_consultor_montanha | modelo | StrOutputParser()

class Rota(TypedDict):
    destino: Literal["praia", "montanha"]

prompt_roteador = ChatPromptTemplate(
    [
        ("system", "Responda apenas com 'praia' ou com 'montanha'"),
        ("human", "{query}")
    ]
)

roteador = prompt_roteador | modelo.with_structured_output(Rota) 

def response(pergunta: str):
    rota = roteador.invoke({"query" : pergunta})["destino"]
    if rota == "praia":
        return cadeia_praia.invoke({"query" : pergunta})
    return cadeia_montanha.invoke({"query" : pergunta})

print(response("Quero surfar em um lugar quente!"))