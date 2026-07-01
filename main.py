import math

# --- 1. Simulate Document Chunks (Private Company Data) ---
# In a real RAG system, these would be larger documents split into smaller, manageable chunks.
DOCUMENTS = [
    "Şirketimizin adı 'Yapay Zeka Çözümleri A.Ş.'dir ve 2023 yılında kurulmuştur.",
    "Müşteri hizmetleri politikamız gereği, iadeler satın alma tarihinden itibaren 30 gün içinde kabul edilir.",
    "Yeni ürün lansmanı 15 Mart 2026 tarihinde yapılacaktır. Ürün kodu: XYZ-789.",
    "Çalışanlar için yıllık izin hakkı, ilk yıl 14 gün olup, sonraki yıllarda 20 güne çıkar.",
    "Genel merkezimiz İstanbul, Türkiye'de bulunmaktadır."
]

# --- 2. Mock Embedding Function ---
# This function simulates generating a vector (embedding) for a given text.
# In a real system, this would use a sophisticated embedding model (e.g., from OpenAI, Hugging Face, or Spring AI).
# Here, we use a simple character frequency count for demonstration purposes to avoid external dependencies.
def get_char_frequency_vector(text: str) -> list[float]:
    """
    Generates a simple character frequency vector for a given text.
    This is a mock embedding for demonstration without external libraries.
    """
    text = text.lower()
    vector = [0.0] * 26  # For 'a' through 'z'
    for char in text:
        if 'a' <= char <= 'z':
            vector[ord(char) - ord('a')] += 1.0
    return vector

# --- 3. Manual Cosine Similarity Calculation ---
# This function calculates the cosine similarity between two vectors.
# Cosine similarity measures the cosine of the angle between two vectors,
# indicating how similar they are in direction.
def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """
    Calculates the cosine similarity between two vectors.
    """
    dot_product = sum(v1 * v2 for v1, v2 in zip(vec1, vec2))
    magnitude_vec1 = math.sqrt(sum(v1 * v1 for v1 in vec1))
    magnitude_vec2 = math.sqrt(sum(v2 * v2 for v2 in vec2))

    if not magnitude_vec1 or not magnitude_vec2:
        return 0.0  # Avoid division by zero
    return dot_product / (magnitude_vec1 * magnitude_vec2)

# --- 4. Build In-Memory Vector Store ---
# Store each document along with its "embedding".
vector_store = []
print("--- Building In-Memory Vector Store ---")
for i, doc in enumerate(DOCUMENTS):
    embedding = get_char_frequency_vector(doc)
    vector_store.append({"id": i, "text": doc, "embedding": embedding})
    print(f"Document {i+1} embedded.")
print("-" * 40)

# --- 5. Simulate a User Query ---
user_query = "Şirket ne zaman kuruldu ve adı ne?" # When was the company founded and what is its name?
print(f"User Query: '{user_query}'")

# --- 6. Embed the User Query ---
query_embedding = get_char_frequency_vector(user_query)
print("Query embedded.")

# --- 7. Perform Vector Search (Retrieve Relevant Documents) ---
# Calculate similarity between the query embedding and all document embeddings.
similarities = []
for item in vector_store:
    sim = cosine_similarity(query_embedding, item["embedding"])
    similarities.append({"text": item["text"], "similarity": sim})

# Sort by similarity in descending order and retrieve the top N relevant documents.
# This simulates finding the most relevant "private data" for the query.
top_k = 2
retrieved_documents = sorted(similarities, key=lambda x: x["similarity"], reverse=True)[:top_k]

print(f"\n--- Top {top_k} Retrieved Documents (based on vector search) ---")
for doc in retrieved_documents:
    print(f"  Similarity: {doc['similarity']:.4f} | Text: '{doc['text']}'")
print("-" * 40)

# --- 8. Augment the LLM Prompt with Retrieved Information ---
# This is the core of RAG: adding context to the prompt to guide the LLM.
context = "\n".join([doc["text"] for doc in retrieved_documents])

augmented_prompt = f"""
Aşağıdaki bağlamı kullanarak soruyu cevaplayın. Eğer bağlamda bilgi yoksa, 'Bilgi bulunamadı.' şeklinde cevap verin.

Bağlam:
{context}

Soru: {user_query}
Cevap:
"""

print("\n--- Augmented LLM Prompt ---")
print(augmented_prompt)
print("-" * 40)

# --- 9. Simulate LLM Response ---
# In a real application, this prompt would be sent to an actual LLM (e.g., GPT-4, Llama).
# The LLM would then use the provided context to generate an accurate, non-hallucinatory response.
print("\n--- Simulated LLM Response (based on augmented prompt) ---")
print("Yapay Zeka Çözümleri A.Ş. 2023 yılında kurulmuştur.")
print("\n(Note: In a real RAG system, an LLM would generate this answer based on the provided context.)")
