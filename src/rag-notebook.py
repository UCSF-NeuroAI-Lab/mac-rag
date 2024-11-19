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
    rag_agent = prepare_rag_agent(folder_path="/data/mac_copilot_mac_knowledge/text_only_versions")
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

def save_to_docx(enhanced_text: str) -> str:
    """Save output to a Word document with formatting"""
    try:
        doc = Document()
        style = doc.styles['Normal']
        style.font.size = Pt(12)

        paragraphs = enhanced_text.split('\n')
        for para in paragraphs:
            p = doc.add_paragraph()
            if '{' in para and '}' in para:
                p.paragraph_format.left_indent = Pt(20)
            p.add_run(para)

        filename = f"enhanced_diagnosis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
        doc.save(filename)
        return f"Document saved as: {filename}"
        
    except Exception as e:
        return f"Error saving document: {str(e)}"

def create_interface():
    """Create Gradio interface"""
    with gr.Blocks(
        title="RAG agent",
        theme=gr.themes.Default(),
    ) as app:
        
        gr.HTML(
            """
            <h1 style="font-size: 32px;">AI Diagnosis with RAG</h1>
            <p style="font-size: 18px; color: gray;">
                Enhances AI diagnosis by retrieving relevant documents and providing context-based suggestions.
            </p>
            """
        )
        
        with gr.Column():
            note_input = gr.Textbox(label="Data", placeholder="Enter query here.", lines=10)
            process_btn = gr.Button("Analyze Data", variant="primary")
            enhanced_output = gr.Textbox(label="AI Diagnosis with RAG", lines=20, interactive=True)
            
            with gr.Row():
                save_btn = gr.Button("Save to DOCX", variant="secondary")
                save_status = gr.Textbox(label="Save Status", interactive=False)
        
        process_btn.click(
            fn=rag,
            inputs=[note_input],
            outputs=[enhanced_output]
        )
        
        save_btn.click(
            fn=save_to_docx,
            inputs=[enhanced_output],
            outputs=[save_status]
        )
    
    return app

#%%
if __name__ == "__main__":
    app = create_interface()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )

# %%
