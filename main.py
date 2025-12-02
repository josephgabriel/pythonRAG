from langchain_chroma.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

CAMINHO_DB = "db"

prompt_template = """
Responda a pergunta do usuário:

{pergunta}

Baseando-se APENAS nas informações abaixo:

{base_conhecimento}

Se você não encontrar a resposta na base de conhecimento,
responda exatamente: "Não sei te dizer isso".
"""

def perguntar():
    pergunta = input("Escreva sua pergunta: ")

    # carregar o banco de dados
    funcao_embedding = OpenAIEmbeddings()
    db = Chroma(
        persist_directory=CAMINHO_DB,
        embedding_function=funcao_embedding
    )

    # busca no banco
    resultados = db.similarity_search_with_relevance_scores(
        pergunta, 
        k=3
    )

    if len(resultados) == 0:
        print("Nenhum resultado encontrado.")
        return

    # pega o score do primeiro item
    score = resultados[0][1]
    if score < 0.7:
        print("Não encontrou nenhuma informação relevante na base.")
        return

    # junta textos
    textos_resultados = [
        resultado[0].page_content
        for resultado in resultados
    ]

    base_conhecimento = "\n\n----\n\n".join(textos_resultados)

    # prepara prompt
    prompt = ChatPromptTemplate.from_template(prompt_template)
    mensagens = prompt.invoke(
        {"pergunta": pergunta, "base_conhecimento": base_conhecimento}
    )

    modelo = ChatOpenAI(model="gpt-4o-mini")

    resposta = modelo.invoke(mensagens)

    print("\nResposta da IA:")
    print(resposta.content)


perguntar()
