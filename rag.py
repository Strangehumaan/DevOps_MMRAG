import os
from dotenv import load_dotenv
import anthropic

from text_rag.text_loader import load_text
from text_rag.text_chunker import chunk_text
from text_rag.text_embedding import TextEmbedder
from vector_store import retrieve

# ---------------------------------
# Load environment variables
# ---------------------------------
load_dotenv()

client = anthropic.Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY")
)

# ---------------------------------
# RAG PIPELINE FUNCTION
# ---------------------------------
def run_rag(file_path, question):
    """
    Executes a full Retrieval-Augmented Generation pipeline.
    
    Args:
        file_path (str): Path to PDF/DOCX file
        question (str): User query

    Returns:
        str: LLM-generated answer
    """

    # 1. Load document text
    text = load_text(file_path)

    # 2. Chunk document
    chunks = chunk_text(
        text,
        chunk_size=100,
        overlap=20
    )

    # 3. Embed chunks
    embedder = TextEmbedder()
    chunk_embeddings = embedder.embed(chunks)

    # 4. Embed query
    query_embedding = embedder.embed([question])[0]

    # 5. Retrieve relevant chunks
    retrieved_chunks = retrieve(
        query_embedding,
        chunk_embeddings,
        chunks,
        top_k=3
    )

    # 6. Build context
    context = "\n".join(retrieved_chunks)

    # 7. LLM prompt
    prompt = f"""
You are a document-based assistant.

Answer the question using ONLY the context below.
If the answer is not present in the context, say:
"Not found in the document."

Context:
{context}

Question:
{question}
"""

    # 8. Call Anthropic LLM
    response = client.messages.create(
        model="claude-3-sonnet-20240229",
        max_tokens=300,
        temperature=0,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.content[0].text

