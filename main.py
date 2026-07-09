from langchain_google_genai import ChatGoogleGenerativeAI #Import do langchain para google gemini
from dotenv import load_dotenv

load_dotenv()

num_dias = 7 # Numero de dias da viagem pro prompt
num_kids = 0 # Numero de criancas da viagem pro prompt
atividade = "museus" # Atividade para planejar viagem ao redor

prompt = f"Crie um roteiro de viagem de {num_dias} dias para uma familia com {num_kids} crianças, que gosta de {atividade}." # Prompt que sera enviado a ia em LangChain

modelo = ChatGoogleGenerativeAI( # Instanciando modelo que sera usado no exemplo de langchain
    model="gemini-2.5-flash", # Modelo especifico a ser usado
    temperature=0.5, # Nível de quanto a AI "viaja"
)

resposta = modelo.invoke(prompt) # Faz a chamada para o modelo e guarda o retorno
print(resposta.content) # Printa no console a resposta da AI
