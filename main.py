from langchain_google_genai import ChatGoogleGenerativeAI #Import do langchain para google gemini
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from pydantic import Field, BaseModel
from langchain.globals import set_debug
from dotenv import load_dotenv

set_debug(True)

load_dotenv()

class Destino(BaseModel):
    cidade:str = Field("A cidade recomendada para visitar")
    motivo:str = Field("O motivo pelo qual é interessante visitar essa cidade")

class Restaurantes(BaseModel):
    cidade:str = Field("A cidade recomendada para visitar")
    restaurantes:str = Field("Restaurantes recomendados na cidade")

parseador_destino = JsonOutputParser(pydantic_object=Destino)
parseador_restaurantes = JsonOutputParser(pydantic_object=Restaurantes)

modelo = ChatGoogleGenerativeAI( # Instanciando modelo que sera usado no exemplo de langchain
    model="gemini-2.5-flash", # Modelo especifico a ser usado
    temperature=0.5, # Nível de quanto a AI "viaja"
)

prompt_cidade = PromptTemplate(
    template="""
    Sugira uma cidade dado o meu interesse por {interesse}.
    {formato_de_saida}
    """,
    input_variables=["interesse"],
    partial_variables={"formato_de_saida": parseador_destino.get_format_instructions()}
) # type: ignore

prompt_restaurantes = PromptTemplate(
    template="""
    Sugira restaurantes populares entre locais em {cidade}.
    {formato_de_saida}
    """,
    partial_variables={"formato_de_saida": parseador_restaurantes.get_format_instructions()}
) # type: ignore

prompt_cultura = PromptTemplate(
    template="Sugira atividade e locais culturais em {cidade}"
) # type: ignore

cadeia_1 = prompt_cidade | modelo | parseador_destino
cadeia_2 = prompt_restaurantes | modelo | parseador_restaurantes
cadeia_3 = prompt_cultura | modelo | StrOutputParser()

cadeia = (cadeia_1 | cadeia_2 | cadeia_3)

resposta = cadeia.invoke(
    {
        "interesse": "praias"
    }
) # Faz a chamada para o modelo e guarda o retorno
print(resposta) # Printa no console a resposta da AI
