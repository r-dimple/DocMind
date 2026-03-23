
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model='meta-llama/llama-4-scout-17b-16e-instruct',
    temperature=0.5,
    api_key=os.environ('GROQ_API')
)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings 
from langchain_community.vectorstores import FAISS
from langgraph.checkpoint.memory import MemorySaver

loader=PyPDFLoader('resumee.pdf')
pages=loader.load()
memory = MemorySaver()

chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = chunks.split_documents(pages)

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_db = FAISS.from_documents(docs,embeddings)
retriever = vector_db.as_retriever(search_kwargs={'k':3})

prompt=f'You are powerfull document Scanner.Respond in plain text only.Do not use markdown, bullet points, or any special formatting'


from langchain.agents import create_agent
config = {"configurable": {"thread_id": "1"}}
agent = create_agent(
    model=llm, system_prompt=prompt, checkpointer=memory
)

from langchain_core.messages import HumanMessage

def result(q):
    docs=retriever.invoke(q)
    context="\n".join([doc.page_content for doc in docs])

    result = agent.invoke({
        'messages':[HumanMessage(content=f'context:\n{context} \n question :{q}')]
    },
    config=config
    )
    return (result["messages"][-1].content)

while True:
    q=input('ask anything : ')
    if q=='':
        break
    print(result(q))