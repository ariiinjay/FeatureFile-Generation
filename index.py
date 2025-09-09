import os
import re
import faiss
import numpy as np
import streamlit as st

from pathlib import Path
from dotenv import load_dotenv
from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from openai import OpenAI

# Load environment variables
load_dotenv()

# Initialize Siemens LLM client
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://api.siemens.com/llm/v1",
)

# ----------------------------
# Parse feature files
# ----------------------------
# def parse_feature_files(directory: str, chunk_size: int = 1000, chunk_overlap: int = 100) -> list[Document]:
#     docs = []
#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=chunk_size,
#         chunk_overlap=chunk_overlap,
#     )

#     for path in Path(directory).rglob("*.feature"):
#         with open(path, "r", encoding="utf-8") as f:
#             print(f"Reading file: {path}")
#             content = f.read()

#         base_doc = Document(
#             page_content=content,
#             metadata={"source": str(path)}
#         )

#         split_docs = splitter.split_documents([base_doc])
#         with open("demofile.txt", "a", encoding="utf-8") as f:
#             for doc in split_docs:
#                 f.write(doc.page_content + "\n")
#         docs.extend(split_docs)

#     return docs

def parse_feature_files(directory: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    docs = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    for path in Path(directory).rglob("*.feature"):
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        base_doc = Document(page_content=content, metadata={"source": str(path)})
        split_docs = splitter.split_documents([base_doc])
        with open("demofile.txt", "a", encoding="utf-8") as f:
            for doc in split_docs:
                f.write(doc.page_content + "\n")
        docs.extend([doc.page_content for doc in split_docs])  # return strings only

    return docs


# ----------------------------
# Load lines from file
# ----------------------------
def load_lines_from_file(file_path: str):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    print(f"Loaded {len(lines)} lines from {file_path}")
    return lines

# ----------------------------
# Embeddings helper
# ----------------------------
def embed_strings(strings: List[str], batch_size: int = 100) -> List[List[float]]:
    """
    Generate embeddings for a list of strings in batches of `batch_size`.

    Args:
        strings (List[str]): List of input strings.
        batch_size (int): Number of strings per API call.

    Returns:
        List[List[float]]: List of embeddings.
    """
    if not strings:
        return []
    processed_strings = [s.strip() for s in strings if s and s.strip()]
    if not processed_strings:
        return []

    all_embeddings = []

    try:
        
        for i in range(0, len(processed_strings), batch_size):
            batch = processed_strings[i:i + batch_size]
            response = client.embeddings.create(
                model="text-embedding-3-small",
                input=batch,
            )
            embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(embeddings)
            print(f"Generated {len(embeddings)} embeddings for batch {i // batch_size + 1}")
    except Exception as e:
        print(f"Embedding error: {e}")
        return []

    print(f"Total embeddings generated: {len(all_embeddings)}")
    return all_embeddings

# ----------------------------
# Build FAISS index
# ----------------------------
# dep_name = input("Enter the department name (ep, ep-mbm, ewi, mbm, performance_tests): ")
# documents = parse_feature_files(f"FeatureFiles/{dep_name}")

# actions = load_lines_from_file("demofile.txt")
# embeddings = embed_strings(actions)
dep_name = st.selectbox(
    "Select the department",
    [ "none", "ep", "ep-mbm", "ewi", "mbm", "performance_tests"]
)

@st.cache_resource
def load_actions_and_index(dep_name: str):
    if not dep_name:
        return [], None
    
    # Parse and store actions
    parse_feature_files(f"FeatureFiles/{dep_name}")
    actions = load_lines_from_file("demofile.txt")
    
    # Generate embeddings
    embeddings = embed_strings(actions)
    if not embeddings:
        return actions, None
    
    embedding_matrix = np.array(embeddings).astype('float32')
    
    # Build FAISS index
    dimension = embedding_matrix.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embedding_matrix)
    
    return actions, index

actions, index = load_actions_and_index(dep_name)
f = open('demofile.txt', 'w')
f.write("")
f.close() 

# ---------------------------
# Streamlit Chat
# ---------------------------

def load_training_examples(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        print(f"Warning: Training example file not found at {file_path}. System prompt might be incomplete.")
        return ""
    except Exception as e:
        print(f"Error loading training examples from {file_path}: {e}")
        return ""
def chat_with_model():
    training_data = load_training_examples("prompt1.txt")

    st.title("AI Mars Chatbot")
    st.sidebar.header("Instructions")
    st.sidebar.write(
        "Enter your query related to Gherkin feature steps. "
        "The chatbot will return matching steps."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display previous messages in order
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Input field (chat style)
    if prompt := st.chat_input("Type your query here..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        if index is not None and actions:
            with st.spinner("Searching..."):
                query_embeddings = embed_strings([prompt])
                if query_embeddings:
                    query_vector = np.array(query_embeddings[0]).astype("float32").reshape(1, -1)
                    D, I = index.search(query_vector, k=30)
                    candidates = [actions[idx].strip() for idx in I[0]]
                    sentences = "\n".join(candidates)

                    messages = [
                        {"role": "system", "content": training_data.strip()},
                        {"role": "system", "content": f"Relevant actions:\n{sentences}"},
                        {"role": "user", "content": f"From the above, select the steps most relevant to: '{prompt}'."}
                    ]

                    try:
                        response = client.chat.completions.create(
                            model="qwen3-30b-a3b",
                            messages=messages,
                            temperature=0.7,
                            max_tokens=800
                        )
                        assistant_reply = response.choices[0].message.content
                    except Exception as e:
                        assistant_reply = f"Error: {e}"
                else:
                    assistant_reply = "Could not generate query embeddings."

            st.session_state.messages.append({"role": "assistant", "content": assistant_reply})
            with st.chat_message("assistant"):
                st.markdown(assistant_reply)



    # for role, msg in reversed(st.session_state.messages):
    #     if role == "user":
    #         st.markdown(f'<div class="msg-container user-msg"><strong>You:</strong> {msg}</div>', unsafe_allow_html=True)
    #     else:
    #         st.markdown(f'<div class="msg-container assistant-msg"><strong>Assistant:</strong> {msg}</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    chat_with_model()
