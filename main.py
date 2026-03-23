import os
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from groq import Groq
from langchain_groq import ChatGroq
import speech_recognition as sr
from hiiiDB import model, index, my_retriever, embed_and_upsert, load_pdf
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model='meta-llama/llama-4-scout-17b-16e-instruct',
    temperature=0.5,
    api_key=os.environ.get('GROG_API')
)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings 
from langchain_community.vectorstores import FAISS
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES  
from langchain.messages import RemoveMessage 
import shutil
from fastapi.middleware.cors import CORSMiddleware


prompt = (
    "You are a highly capable document scanner. "
    "When providing responses, please adhere to the following guidelines:\n"
    "- Respond in plain text only.\n"
    "- When including code snippets, you MUST wrap them using triple backticks "
    "followed by the language name (e.g., ```python, ```java, ```javascript). "
    "Always use THREE backticks, never one or two. "
    "Close the block with three backticks on a new line.\n"
    "- Keep all non-code responses as plain prose.\n\n"
    "Example of correct code block format:\n"
    "```java\n"
    "System.out.println(\"Hello World\");\n"
    "```\n\n"
    "Your responses should be concise, clear, and easy to understand."
)

retriever = None

memory = MemorySaver()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

from langchain.agents import create_agent
config = {"configurable": {"thread_id": "1"}}
agent = create_agent(
    model=llm, system_prompt=prompt, checkpointer=memory
)

from langchain_core.messages import HumanMessage

class Query(BaseModel):
    ask : str

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_methods=["*"],
    allow_headers=["*"],
)

# @app.post('/upload')
# async def upload_pdf(file:UploadFile = File(...)):

#     global retriever

#     save_path = os.path.join(UPLOAD_DIR, file.filename)
#     with open(save_path, 'wb') as f:
#         shutil.copyfileobj(file.file, f)

#     loader=PyPDFLoader(save_path)
#     pages=loader.load()


#     chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
#     docs = chunks.split_documents(pages)

#     embeddings = OllamaEmbeddings(model="nomic-embed-text")
#     vector_db = FAISS.from_documents(docs,embeddings)
#     retriever = vector_db.as_retriever(search_kwargs={'k':3})

@app.post('/pinecone')
async def upload_pdf(file:UploadFile=File(...)):

    save_path=os.path.join(UPLOAD_DIR,file.filename)
    with open(save_path,'wb') as f:
        shutil.copyfileobj(file.file,f)

    pages = load_pdf(save_path)
    embed_and_upsert(pages, source_name=file.filename)

    return {"message": "PDF uploaded and indexed successfully"}



@app.post('/ask')
def ask(q:Query):

    # if retriever is None:
    #     result = agent.invoke({
    #     'messages':[HumanMessage(content=q.ask)]
    #     },
    #     config=config
    #     )
    #     return (result["messages"][-1].content)
    #     # return {"error": "No document uploaded yet. Please upload a PDF first."}
    
    print("about to call my retriver")
    docs=my_retriever(q.ask)
    print("\n\nretriveddd")
    context = "\n".join([doc.metadata["text"] for doc in docs])
    print("\n\ncon")
    result = agent.invoke(
    {"messages": [HumanMessage(content=f"Context:\n{context}\n\nQuestion: {q.ask}")]},
    config=config
    )
    return (result["messages"][-1].content)


@app.post('/clear')
async def clear_memory():
    agent.update_state(config, {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)]})
    return {"response": "Memory cleared"}


@app.post('/voice')
async def voice_AI():
    r = sr.Recognizer()

    with sr.Microphone() as source:

        r.dynamic_energy_threshold = True        # auto-adjusts while listening
        r.dynamic_energy_adjustment_damping = 0.15
        r.dynamic_energy_ratio = 1.5

        print("🔧 Adjusting for noise...")
        r.adjust_for_ambient_noise(source, duration=1)  # increase to 2 sec
    
        print(f"Energy threshold: {r.energy_threshold}")
        
        print("🎙️ Speak NOW clearly...")
        try:
            audio = r.listen(source, timeout=10, phrase_time_limit=15)  # increased timeout
        except sr.WaitTimeoutError:
            return {"error": "No speech detected — mic too quiet or threshold too high"}

    try:
        text = r.recognize_google(audio)
        print("📝 You said:", text)
        return text
    except sr.UnknownValueError:
        print("❌ Still couldn't understand")
    except sr.RequestError as e:
        print(f"❌ API error: {e}")


