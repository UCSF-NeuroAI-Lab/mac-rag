# RAG imports
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.tools.retriever import create_retriever_tool
from langchain import hub
from pydantic import BaseModel, Field
import torch
import os
from dotenv import load_dotenv


# Load environment variables
dotenv_path = os.path.join(os.path.dirname(__file__), '.env')
load_dotenv(dotenv_path)
OPENAI_API_KEY = os.environ['OPENAI_API_KEY']

# Initialize RAG document retrieval agent
def prepare_rag_agent(folder_path):
    documents = prepare_docs(folder_path)
    vector_db = create_vector_store(
        documents,
        model_name='sentence-transformers/all-MiniLM-L6-v2', 
        chunk_size=4000, 
        chunk_overlap=0
        )
    return create_agent_tool(
        vector_db,
        agent_template_name="hwchase17/openai-tools-agent"
        )

# RAG document loading and vector store creation functions
def prepare_docs(folder_path: str):
    documents = []
    for file_name in os.listdir(folder_path):
        if file_name.endswith('.txt'):
            file_path = os.path.join(folder_path, file_name)
            loader = TextLoader(file_path)
            documents.extend(loader.load())
    return documents

def create_vector_store(documents, model_name=None, chunk_size=4000, chunk_overlap=0):
    # Use RecursiveCharacterTextSplitter to split documents
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    texts = text_splitter.split_documents(documents)

    if model_name is None:
        model_name = 'sentence-transformers/all-MiniLM-L6-v2'  # Default model
    embedding = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'},
        encode_kwargs={'normalize_embeddings': True},
    )
    return Chroma.from_documents(documents=texts, embedding=embedding)

class format(BaseModel):
    evidence: str = Field(description="evidence from literature to support the claim")
    citations: list[str] = Field(description="list of citations for literature referenced in evidence")

def create_agent_tool(vector_db, agent_template_name="hwchase17/openai-tools-agent"):
    retriever = vector_db.as_retriever()
    tool = create_retriever_tool(
        retriever,
        "search_text",
        "Searches and returns excerpts from the documents.",
    )
    tools = [tool]

    # Import agent template
    prompt = hub.pull(agent_template_name)
    # Define llm
    llm = ChatOpenAI(
        model="gpt-4-turbo",
        temperature=0,
        max_tokens=None,
        timeout=None,
    )
    llm_with_structured_output = llm.with_structured_output(schema=format, method="json_schema")
    # Create agent
    agent = create_openai_tools_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools)
    return agent_executor

# MAIN METHOD
def rag(query) -> str:
    print("querying RAG agent...\n")
    rag_agent = prepare_rag_agent(folder_path="/home/mac/zengyi/MAC_Copilot/MAC_Vector_Database/papers/text_only_versions")
    input = f'''You are a medical research assistant. For each query:
                1. Provide a detailed evidence-based response
                2. Include specific findings from research
                3. IMPORTANT: If no direct, definitive answer for the query exists in the literature provided in the vector database, EXPLICITY STATE THAT THIS IS THE CASE IN THE "EVIDENCE" SECTION OF THE OUTPUT.
                4. Use [1], [2], etc. to cite sources within your text
                Focus on high-quality medical evidence, particularly from:
                - Major medical journals
                - Clinical guidelines
                You must respond in JSON format only, with the following structure: {{
                    "evidence": "evidence from literature to support the claim",
                    "citations": ["list of citations for literature referenced in evidence"]
                }}

                Here is the query: {query}'''
    retrieved_info = rag_agent.invoke({"input": input})
    return retrieved_info['output']

response = rag("Is progressive memory loss and impaired executive function consistent with early-stage Alzheimer's disease?")
print(response)
print("\nDELIMINATOR\n")
print(response["evidence"])

