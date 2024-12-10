#%% Dependencies and setup
import os
import gradio as gr
from dotenv import load_dotenv, find_dotenv, dotenv_values
from sentence_transformers import SentenceTransformer
import faiss
import json
import pandas as pd

from langchain.chat_models import AzureChatOpenAI
from langchain.chains.conversation.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

# Load environment variables
dotenv_path = os.path.join(os.path.dirname(__file__), '.env')
load_dotenv(dotenv_path)
API_KEY = os.environ['VERSA_API_KEY']
API_VERSION = os.environ['API_VERSION']
RESOURCE_ENDPOINT = os.environ['RESOURCE_ENDPOINT']

# Paths and embedding model
DOCUMENT_FOLDER = "/data/mac_copilot_mac_knowledge/text_only_versions" #"test_docs"
INDEX_PATH = "data/vector_index.faiss"
DOCS_PATH = "data/documents.json"
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

#%% Document chunking and indexing
def chunk_text(text, chunk_size=1000, overlap=100):
    """Split text into chunks of `chunk_size` with overlap."""
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i + chunk_size])
    return chunks

def prepare_and_index_documents(folder_path):
    """Index document chunks into a FAISS vector database."""
    def _generate_citation(file_name):
        data = pd.read_csv('paper_details.csv')
        result = data[data['PMID'] == int(str(file_name)[0:-4])]
        # Check if the PMID exists in the data
        if not result.empty:
            # Extract the information
            first_author = result.iloc[0]['First Author']
            title = result.iloc[0]['Title']
            year_published = result.iloc[0]['Year Published']
            journal = result.iloc[0]['Journal']
            
            # Print the retrieved information
            print(f"{first_author} et al. ({year_published}). {title} {journal}. \n")
            return f"{first_author} et al. ({year_published}). {title} {journal}."
        else:
            print(f"No record found for PMID {str(file_name)[0:-4]}.")

    documents, metadata, all_chunks = [], [], []
    for file_name in os.listdir(folder_path):
        if file_name.endswith(".txt"):
            with open(os.path.join(folder_path, file_name), "r") as file:
                content = file.read()
                chunks = chunk_text(content)  # Chunk the document
                for chunk_idx, chunk in enumerate(chunks):
                    all_chunks.append(chunk)
                    metadata.append({
                        "chunk_text": chunk,
                        "citation": _generate_citation(file_name)
                    })

    # Create embeddings for all chunks
    embeddings = embed_model.encode(all_chunks, convert_to_numpy=True)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    # Save index and metadata
    faiss.write_index(index, INDEX_PATH)
    with open(DOCS_PATH, "w") as f:
        json.dump(metadata, f)

    print(f"Indexed {len(all_chunks)} chunks from documents.")
    return len(all_chunks)

#%% LLM call
def llm_call(prompt, deployment_id='gpt-4-turbo-128k', temperature=0):
    """Call the Versa LLM with a prompt."""
    llm = AzureChatOpenAI(
        azure_deployment=deployment_id,
        openai_api_key=API_KEY,
        azure_endpoint=RESOURCE_ENDPOINT,
        openai_api_version=API_VERSION,
        temperature=temperature,
    )
    memory = ConversationBufferMemory()
    conversation = ConversationChain(llm=llm, memory=memory, verbose=False)
    return conversation.predict(input=prompt)

#%% Search and RAG integration
def search_and_process(query, top_k=10):
    """Retrieve top-k chunks for the query and process them with the LLM."""
    index = faiss.read_index(INDEX_PATH)
    with open(DOCS_PATH, "r") as f:
        metadata = json.load(f)

    # Create query embedding and search
    query_embedding = embed_model.encode([query], convert_to_numpy=True)
    distances, indicies = index.search(query_embedding, top_k)
    print(indicies)

    # Collect top-k chunks and metadata
    retrieved_chunks = []
    for i in range(top_k):
        if i < len(indicies[0]) and distances[0][i] < 1e6:  # Ensure valid result
            chunk_meta = metadata[indicies[0][i]]
            print(chunk_meta)
            retrieved_chunks.append({
                "chunk_citation": chunk_meta["citation"],
                "chunk_text": chunk_meta["chunk_text"],
                "distance": distances[0][i]
            })

    # Build prompt for the LLM
    if retrieved_chunks:
        chunks_text = "\n\n".join(
            f"Chunk from {chunk['chunk_citation']}: {chunk['chunk_text']}"
            for chunk in retrieved_chunks
        )
        llm_prompt = (
            f"The following chunks are relevant to your question:\n\n"
            f"{chunks_text}\n\n"
            f"Question: {query}\n\n"
            f"Please provide an answer based on the information above."
        )
        llm_response = llm_call(llm_prompt)

        # Return metadata, chunks, and LLM output
        metadata_info = "\n".join(
            f"Citation: {chunk['chunk_citation']}, Distance: {chunk['distance']:.2f}"
            for chunk in retrieved_chunks
        )
        return {'llm_response': llm_response, 'metadata_info': metadata_info, 'chunks_used': chunks_text}
    else:
        return "No relevant chunks found."

#%% Gradio interface
def create_interface():
    """Build Gradio interface."""
    def process_input(question):
        output = search_and_process(question)
        return (output['llm_response'], output['metadata_info'], output['chunks_used'])

    with gr.Blocks(title="Enhanced RAG with Versa LLM") as app:
        gr.HTML(
            """
            <h1>Chunk-Based RAG System</h1>
            <p>Ask questions, and the system retrieves relevant chunks and processes them with Versa LLM.</p>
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
# Uncomment to reindex documents when updating the folder
prepare_and_index_documents(DOCUMENT_FOLDER)

#%% Main script
if __name__ == "__main__":
    # Uncomment to reindex documents when updating the folder
    # prepare_and_index_documents(DOCUMENT_FOLDER)

    # Launch the Gradio app
    app = create_interface()
    app.launch(server_name="0.0.0.0", server_port=7860, share=True)

# %%