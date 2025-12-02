from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

PASTA_BASE = "base"
CAMINHO_DB = "db"

def criar_db():
    print("🔍 Carregando documentos...")
    documentos = carregar_documentos()

    if not documentos:
        print("⚠️ Nenhum PDF encontrado na pasta 'base/'.")
        return

    print(f"📄 {len(documentos)} documentos carregados.")

    print("✂️ Dividindo documentos em chunks...")
    chunks = dividir_chunks(documentos)
    print(f"📦 Total de chunks gerados: {len(chunks)}")

    print("🧠 Vetorizando chunks e criando base Chroma...")
    vetorizar_chunks(chunks)

def carregar_documentos():
    carregador = PyPDFDirectoryLoader(PASTA_BASE, glob="*.pdf")
    try:
        return carregador.load()
    except Exception as e:
        print("Erro ao carregar PDFs:", e)
        return []

def dividir_chunks(documentos):
    separador_documentos = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=500,
        length_function=len,
        add_start_index=True
    )

    return separador_documentos.split_documents(documentos)

def vetorizar_chunks(chunks):
    try:
        embedding = OpenAIEmbeddings(model="text-embedding-3-small")

        db = Chroma.from_documents(
            chunks, 
            embedding,
            persist_directory=CAMINHO_DB
        )

        print("✅ Banco de dados criado com sucesso!")

    except Exception as e:
        print("\n❌ ERRO AO CRIAR O BANCO DE DADOS!")
        print("Mensagem do erro:", e)
        print("\nDicas:")
        print("• Verifique sua OPENAI_API_KEY no arquivo .env")
        print("• Certifique-se de ter créditos ativos no painel da OpenAI")
        print("• Apague a pasta db/ antes de tentar novamente")
        print(" Comando:  rm -rf db")

criar_db()
