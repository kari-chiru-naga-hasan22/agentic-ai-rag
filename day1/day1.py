from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")
sentences = ["This is an example sentence", "Each sentence is converted.", "I know a programming language called python."," Sentence embeddings are a numerical representation of sentences."]
query = "Is python a programming language?"
sentence_embeddings = model.encode(sentences)
query_embedding = model.encode([query])
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Calculate cosine similarity between the query and each sentence
score = [cosine_similarity(query_embedding[0], sentence_embedding) for sentence_embedding in sentence_embeddings]
ranked_sentences = sorted(zip(sentences, score), key=lambda x: x[1], reverse=True)
for sentence, score in ranked_sentences:
    print(f"Sentence: {sentence}, Score: {score:.4f}")
