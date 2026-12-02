"""
This file converts the research paper text chunks into numerical
representations called embeddings. Computers cannot directly
compare the meaning of sentences, so embeddings help represent
text in a numerical format that captures semantic information.

For this project, I selected the all-MiniLM-L6-v2 model from
Sentence Transformers because it is lightweight and can run on
my local computer without requiring a paid API. The generated
embeddings are saved as a NumPy file and later used to build
the FAISS vector database.
"""

# Import os to manage directories and file paths.
import os

# Import pandas to read the research paper chunks.
import pandas as pd

# Import NumPy to handle numerical embedding vectors.
import numpy as np

# Import the pretrained sentence embedding model.
from sentence_transformers import SentenceTransformer

# CSV file containing the previously generated text chunks.
INPUT_FILE = "data/processed/paper_chunks.csv"

# Folder used to store the generated embeddings.
EMBEDDING_FOLDER = "embeddings"

# Define the output path of the NumPy embedding file.
EMBEDDING_FILE = os.path.join(
    EMBEDDING_FOLDER, "chunk_embeddings.npy"
)

# Name of the pretrained embedding model used in this project.
MODEL_NAME = "all-MiniLM-L6-v2"


# This function generates embeddings for all research paper chunks.
def create_embeddings():

    # Inform the user that the text chunks are being loaded.
    print("\nLoading paper chunks...")

    # Read the CSV file containing the research paper chunks.
    df = pd.read_csv(INPUT_FILE)

    # Display the number of chunks available for processing.
    print(f"Total chunks: {len(df)}")

    # Inform the user that the embedding model is loading.
    print("\nLoading embedding model...")

    # Load the pretrained MiniLM sentence embedding model.
    model = SentenceTransformer(MODEL_NAME)

    # Confirm that the model has been loaded successfully.
    print("Embedding model loaded.")

    # Inform the user that embedding generation has started.
    print("\nCreating embeddings...")

    # Convert each research paper chunk into an embedding vector.
    embeddings = model.encode(

        # Convert the text column into a list of strings.
        df["text"].tolist(),

        # Display a progress bar during embedding generation.
        show_progress_bar=True,

        # Return the generated embeddings as a NumPy array.
        convert_to_numpy=True,

        # Normalize vectors to support cosine similarity searching.
        normalize_embeddings=True
    )

    # Convert the embeddings into 32-bit floating-point values.
    # FAISS works with this numerical data format.
    embeddings = np.asarray(embeddings, dtype="float32")

    # Create the embedding folder if it does not already exist.
    os.makedirs(EMBEDDING_FOLDER, exist_ok=True)

    # Save the generated embeddings for later use.
    np.save(EMBEDDING_FILE, embeddings)

    # Display a message after embedding generation is completed.
    print("\n----------------------------------------")
    print("Embedding creation complete!")
    print("----------------------------------------")

    # Display the total number of generated embedding vectors.
    print(f"Number of chunks: {len(embeddings)}")

    # Display the number of dimensions in each embedding vector.
    print(f"Embedding dimensions: {embeddings.shape[1]}")

    # Display the location of the saved embedding file.
    print(f"Saved to: {EMBEDDING_FILE}")


# Generate embeddings when this Python file is executed directly.
if __name__ == "__main__":
    create_embeddings()