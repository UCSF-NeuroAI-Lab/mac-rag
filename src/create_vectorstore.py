# gradio imports
import os
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import torch
from uuid import uuid4
import pandas as pd

def _generate_citation(file_name):
    data = pd.read_csv('/home/mac/zengyi/mac-rag/paper_details.csv')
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

def _prepare_docs(folder_path: str):
    documents = []
    for file_name in os.listdir(folder_path):
        if file_name.endswith('.txt'):
            file_path = os.path.join(folder_path, file_name)
            loader = TextLoader(file_path)
            document = loader.load()
            citation = _generate_citation(file_name)
            document[0].metadata.update({'citation': citation})
            documents.extend(document)
    return documents

def _create_vector_store(documents, chunk_size=4000, chunk_overlap=0):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    text = text_splitter.split_documents(documents)

    model_name = 'sentence-transformers/all-MiniLM-L6-v2'  # Default model
    embedding = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'},
        encode_kwargs={'normalize_embeddings': True},
    )
    uuids = [str(uuid4()) for _ in range(len(text))]
    db = Chroma.from_documents(documents=text, 
                               embedding=embedding, 
                               ids=uuids, 
                               persist_directory='/data/mac_copilot_mac_knowledge/mac-rag-db', 
                               collection_name='mac-rag-db'
                               )
    return db

docs = _prepare_docs("/data/mac_copilot_mac_knowledge/text_only_versions")
_create_vector_store(docs)
