import openai
import langchain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
import re
from pathlib import Path
from openai import OpenAI
import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_text_splitters import CharacterTextSplitter


from dotenv import load_dotenv
load_dotenv()
import os
openai.api  = 'your-openai-api-key'

from langchain.docstore.document import Document

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://api.siemens.com/llm/v1",
)

def parse_feature_files(directory: str) -> list[Document]:
    docs = []
    for path in Path(directory).rglob("*.feature"):
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()

        length = len(content)
      
        feature_match = re.search(r'Feature:.*', content)
        feature_title = feature_match.group(0).strip() if feature_match else "Unknown Feature"

        
        scenarios = re.split(r'\n(?=Scenario(?: Outline)?:)', content)
        for scenario in scenarios:
            steps = "\n".join(
                line.strip() for line in scenario.splitlines()
                if line.strip().startswith(("Given", "When", "Then", "And", "But"))
            )
            if steps:
                docs.append(Document(
                    page_content=steps,
                    metadata={
                        "source": str(path),
                        "feature": feature_title
                    }
                ))
                
    return docs

dep_name = input("Enter the department  name (ep, ep-mbm, ewi, mbm, performance_tests): ")
documents = parse_feature_files(f"FeatureFiles/{dep_name}")
# print(documents)
# len_docs = len(documents)
# print(f"Total documents parsed: {len_docs}")


def chunk_data(docs: list, chunk_size: int = 100, chunk_overlap: int = 0) -> list:
    """
    Chunks a list of Document objects using CharacterTextSplitter with tiktoken encoder.

    Args:
        docs (list[Document]): A list of Document objects to chunk.
        chunk_size (int): The maximum number of tokens in each chunk.
        chunk_overlap (int): The number of tokens to overlap between chunks.

    Returns:
        list[Document]: A list of chunked Document objects.
    """
    text_splitter = CharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunked_docs = text_splitter.split_documents(docs)
    return chunked_docs
docs=chunk_data(docs=documents)




chunk_texts = [doc.page_content for doc in docs]


print(f"Generating embeddings for {len(chunk_texts)} chunks...")
batch_size = 100
all_embedded_chunks = []

try:
    embeddings_response = client.embeddings.create(
        input=[doc.page_content for doc in docs],
        model="text-embedding-3-small"
    )

    for j, embedding_obj in enumerate(embeddings_response.data):
        all_embedded_chunks.append({
            "text": docs[j].page_content,
            "embedding": embedding_obj.embedding,
            "metadata": docs[j].metadata
        })

    print(f"Successfully generated embeddings for {len(all_embedded_chunks)} chunks.")

except Exception as e:
    print(f"An error occurred while processing batch : {e}")


texts = [item["text"] for item in all_embedded_chunks]
embeddings = [item["embedding"] for item in all_embedded_chunks]
metadatas = [item["metadata"] for item in all_embedded_chunks]

siemens_embeddings_model = OpenAIEmbeddings(
    model="text-embedding-3-small", 
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    openai_api_base="https://api.siemens.com/llm/v1"
)

try:
    dimension = len(embeddings[0])
    index = faiss.IndexFlatL2(dimension)

    vector_store = FAISS(
        embedding_function=siemens_embeddings_model,
        index=index,
        docstore=InMemoryDocstore(),
        index_to_docstore_id={}
    )

   
    vector_store.add_embeddings(
        text_embeddings=list(zip(texts, embeddings)),
        metadatas=metadatas
    )

    print("FAISS vector store created successfully.")

    query = "Open Work package in new page using Toolbar Command and validate Details"
    print(f"\nPerforming similarity search for query: '{query}'")
    retrieved_docs = vector_store.similarity_search_with_score(query, k=10)

    print("\nRetrieved documents:")
    for res, score in retrieved_docs:
        print(f"* [SIM={score:3f}] {res.page_content} [{res.metadata}]")

except Exception as e:
    print(f"Error creating FAISS vector store: {e}")
