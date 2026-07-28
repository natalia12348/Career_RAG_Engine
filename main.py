from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
import warnings

# Ignorujemy techniczne ostrzeżenia systemowe dla zachowania czystości logów
warnings.filterwarnings("ignore")

# 1. Podłączenie do Bazy Wektorowej (Nasza pamięć)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

# 2. Inicjalizacja lokalnego mózgu LLM
print("Inicjalizacja modelu językowego Llama 3 (Ollama)...")
# Używamy modelu "llama3", który zainstalowałaś w systemie operacyjnym
llm = Ollama(model="llama3")

# 3. Zbudowanie inteligentnego łańcucha RAG (Retrieval-Augmented Generation)
print("Budowanie architektury RAG...")
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff", # "stuff" oznacza wstrzyknięcie całego wyciągniętego kontekstu prosto do modelu
    retriever=db.as_retriever(search_kwargs={"k": 2}) # Pobieramy 2 najbardziej pasujące wektory
)

# 4. Generowanie ostatecznej odpowiedzi
query = "Czym zajmuje się osoba na tym stanowisku i co musi umieć? Opisz to profesjonalnie w języku polskim."
print(f"\nZadaję zapytanie: '{query}'")
print("Sztuczna Inteligencja analizuje wektory i generuje odpowiedź. Proszę czekać...\n")

# Uruchomienie całego procesu
response = qa_chain.invoke(query)

print("--- OSTATECZNA ODPOWIEDŹ SYSTEMU RAG ---")
print(response['result'])