"""
This file creates the vector database for the ResearchMind project.
After converting research paper chunks into numerical embeddings,
we need an efficient way to store and search those embeddings.

I used FAISS because it provides efficient similarity searching
and can run locally without requiring an external database service.
The vector database allows ResearchMind to identify research paper
chunks that are semantically related to the user's question.
The corresponding metadata is also saved to maintain the connection
between each embedding and its original research paper.
"""

# Import os to manage directories and file paths.
import os

# Import pandas to handle research paper metadata.
import pandas as pd

# Import NumPy to load the previously generated embeddings.
import numpy as np

# Import FAISS to create and search the vector database.
import faiss

# Location of the generated numerical embeddings.
EMBEDDING_FILE = "embeddings/chunk_embeddings.npy"

# Location of the research paper chunks and their metadata.
CHUNKS_FILE = "data/processed/paper_chunks.csv"

# Folder where the vector database will be stored.
VECTOR_FOLDER = "vector_store"

# Define the path of the FAISS index file.
INDEX_FILE = os.path.join(
    VECTOR_FOLDER, "researchmind.index"
)

# Define the path of the chunk metadata file.
METADATA_FILE = os.path.join(
    VECTOR_FOLDER, "chunks_metadata.csv"
)


# This function creates the FAISS vector database.
def build_vector_database():

    # Inform the user that the saved embeddings are being loaded.
    print("\nLoading embeddings...")

    # Load the embeddings from the NumPy file.
    embeddings = np.load(EMBEDDING_FILE)

    # Ensure the embeddings use the data type required by FAISS.
    embeddings = embeddings.astype("float32")

    # Display the number of vectors and their dimensions.
    print(f"Embedding shape: {embeddings.shape}")

    # Get the number of dimensions in each embedding vector.
    dimension = embeddings.shape[1]

    # Display the embedding dimension.
    print(f"Embedding dimension: {dimension}")

    # Create a FAISS index that uses inner product similarity.
    # Since the vectors are normalized, inner product represents
    # cosine similarity between the vectors.
    index = faiss.IndexFlatIP(dimension)

    # Add all research paper embeddings to the FAISS index.
    index.add(embeddings)

    # Display the total number of vectors stored in the index.
    print(f"Vectors stored in index: {index.ntotal}")

    # Create the vector database folder if it does not exist.
    os.makedirs(VECTOR_FOLDER, exist_ok=True)

    # Save the FAISS index so it can be reused later.
    faiss.write_index(index, INDEX_FILE)

    # Load the metadata associated with each research paper chunk.
    metadata = pd.read_csv(CHUNKS_FILE)

    # Save the metadata in the vector database folder.
    # The row order must match the order of the embedding vectors.
    metadata.to_csv(METADATA_FILE, index=False)

    # Display a message after the database has been created.
    print("\n----------------------------------------")
    print("FAISS vector database created!")
    print("----------------------------------------")

    # Display the location of the saved FAISS index.
    print(f"Index saved to: {INDEX_FILE}")

    # Display the location of the saved metadata.
    print(f"Metadata saved to: {METADATA_FILE}")


# Build the vector database when this file is executed directly.
if __name__ == "__main__":
    build_vector_database()