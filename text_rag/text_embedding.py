from sentence_transformers import SentenceTransformer

class TextEmbedder:
    """
    Local embedding model for offline RAG.
    """
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts):
        return self.model.encode(texts)
