#%% gradio imports
import gradio as gr
import json
from openai import AzureOpenAI
import os
from dotenv import load_dotenv
from docx import Document
from docx.shared import Pt
import os
from datetime import datetime

# RAG imports
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.tools.retriever import create_retriever_tool
from langchain import hub
import torch
from pydantic import BaseModel, Field
from uuid import uuid4
import json
from langchain_core.agents import AgentActionMessageLog, AgentFinish
from langchain.agents import AgentExecutor
from langchain.agents.format_scratchpad import format_to_openai_function_messages
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_core.vectorstores import VectorStoreRetriever
from langchain.chains.query_constructor.base import AttributeInfo
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain_openai import OpenAI
from langchain_core.runnables.base import RunnableLambda

# Load environment variables
dotenv_path = os.path.join(os.path.dirname(__file__), '.env')
load_dotenv(dotenv_path)
OPENAI_API_KEY = os.environ['OPENAI_API_KEY']

# Definitions
def prepare_rag_agent():
    model_name = 'sentence-transformers/all-MiniLM-L6-v2'  # Default model
    embedding = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'},
        encode_kwargs={'normalize_embeddings': True},
    )
    try:
        vector_db = Chroma(collection_name='mac-rag-db', 
                           persist_directory='/home/mac/zengyi/mac-rag/data/mac-rag-db',
                           # persist_directory='/data/mac_copilot_mac_knowledge/mac-rag-db', 
                           embedding_function=embedding
                           )
        print("Collection successfully retrieved.")
    except Exception as e:
        print("Collection does not exist or there was an error:", e)
    return create_agent(vector_db)

def create_agent(vector_db):
    # Create the vector store retriever
    retriever = vector_db.as_retriever(
        search_kwargs={"k": 4}
    )
    tool = create_retriever_tool(
        retriever,
        "mac-literature-retriever",
        "Query a retriever to get information from neurology literature.",
    )

    # Define LLM
    class format(BaseModel):
        response: str = Field(description="response to query supported with evidence from literature to support the claim. Include inline citations like [1], [2], etc.")
        citations: list[str] = Field(description="list of citations for literature referenced in evidence.")
    llm = ChatOpenAI(
        model="gpt-4-turbo",
        temperature=0,
        max_tokens=None,
        timeout=None,
    )
    llm_with_tools = llm.bind_functions([format])
    
    retrieved_context_store = {"context": None}
    def retrieve_context(inputs):
        query = inputs['input']
        retrieved_docs, scores = zip(*vector_db.similarity_search_with_score(query, k=20))
        
        context_items = []
        idx = 1
        for doc, score in zip(retrieved_docs, scores):
            citations = doc.metadata.get('citation', [])
            context_items.append({
                'content': doc.page_content,
                'citation': f"[{idx}] {citations}",
                'score': score
            })
            idx += 1

        # Store context in the shared state
        retrieved_context_store["context"] = json.dumps(context_items, indent=2)
        
        inputs['retrieved_context'] = retrieved_context_store["context"]
        inputs['retrieved_docs'] = retrieved_docs
        return inputs
    def parse(output, retrieved_context = retrieved_context_store["context"]):
        j = json.loads(output.content)
        j['retrieved_context'] = retrieved_context
        return AgentFinish(
            return_values=j,
            log=output.content
        )
    def parse_with_context(output):
        return parse(output, retrieved_context=retrieved_context_store["context"])
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", """You are a medical research assistant. For each query:
1. Provide a detailed evidence-based response
2. Include specific findings from research. DIRECTLY CITE FROM THE CHUNKS, INDICATING THE CITED EVIDENCE WITH QUOTATION MARKS
3. IMPORTANT: If no direct, definitive answer for the query exists in the literature provided in the vector database, EXPLICITY STATE THAT THIS IS THE CASE IN THE "EVIDENCE" SECTION OF THE OUTPUT.
4. Use [1], [2], etc. to cite sources within your text. MAKE SURE THAT EACH UNIQUE IN-LINE CITATION CORRESPONDS TO A UNIQUE PAPER CITATION.
Focus on high-quality medical evidence, particularly from:
- Major medical journals
- Clinical guidelines
             
Remember to proofread your response and remove any extraneous new line characters and slashes before quotation marks. You must respond in JSON format only, with the following structure: {{'response': 'evidence from literature to support the claim', 'citations': ['list of citations corresponding to [1], [2], etc.]}}

Retrieved Research Context:
{retrieved_context}"""),
            ("user", "Query: {input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )
    
    # Modify agent to pre-retrieve context
    agent = (
        {
            "input": lambda x: x["input"],
        }
        | RunnableLambda(retrieve_context)
        | {
            "input": lambda x: x["input"],
            "retrieved_context": lambda x: x["retrieved_context"],
            "agent_scratchpad": lambda x: format_to_openai_function_messages(
                x.get("intermediate_steps", [])
            ),
        }
        | prompt
        | llm_with_tools
        | RunnableLambda(parse_with_context)
    )
    
    agent_executor = AgentExecutor(agent=agent, tools=[tool], verbose=True)
    return agent_executor

# MAIN METHOD
def invoke_agent(query) -> str:
    print("querying RAG agent...\n")
    rag_agent = prepare_rag_agent()
    print("rag agent configured")
    output = rag_agent.invoke(
        {"input": query},
        return_only_outputs=True,
    )
    print(output)
    return output
    # results_with_scores = rag_agent.similarity_search_with_score(query, k=top_k)

#%% Gradio interface
def create_interface():
    """Build Gradio interface."""
    
    def json_to_tuple(json_obj):
        if isinstance(json_obj, dict):
            return tuple(json_to_tuple(value) for value in json_obj.values())
        elif isinstance(json_obj, list):
            return tuple(json_to_tuple(item) for item in json_obj)
        else:
            return json_obj

    def process_input(question):
        return json_to_tuple(invoke_agent(question))

    with gr.Blocks(title="gpt-4o-turbo RAG Agent") as app:
        gr.HTML(
            """
            <h1>Chunk-Based RAG System</h1>
            <p>Ask questions, and the system retrieves relevant chunks and processes them gpt-4o-turbo.</p>
            """
        )
        with gr.Row():
            question_input = gr.Textbox(label="Your Question", placeholder="Ask a question...", lines=2)
            
            with gr.Column():
                answer_output = gr.Textbox(label="LLM Response", interactive=False, lines=5)
                citations_output = gr.Textbox(label="Citations", interactive=False, lines=3)
                chunks_output = gr.Textbox(label="Retrieved Chunks", interactive=False, lines=7)
        process_btn = gr.Button("Retrieve and Process")
        process_btn.click(process_input, inputs=[question_input], outputs=[answer_output, citations_output, chunks_output])
    return app

#%%
if __name__ == "__main__":
    app = create_interface()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
    )

# %%
