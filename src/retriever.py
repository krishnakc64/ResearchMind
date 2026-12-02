"""
This file implements the retrieval component of ResearchMind.
Whenever a user asks a research question, the system converts
the question into an embedding using the same embedding model
that was used for the research paper chunks.

The question embedding is compared with the stored embeddings
in the FAISS vector database. The system retrieves the five
most similar chunks by default and collects their text and
metadata. These retrieved chunks are later provided to the
large language model as supporting evidence for generating
an answer.
"""

# Import os for operating system utilities.
# This import is not currently used in the implementation.
import os

# Import FAISS to perform vector similarity searching.
import faiss

# Import pandas to load the research paper metadata.
import pandas as pd

# Import the sentence embedding model.
from sentence_transformers import SentenceTransformer

# Location of the previously created FAISS index.
INDEX_FILE = "vector_store/researchmind.index"

# Location of the metadata associated with the stored vectors.
METADATA_FILE = "vector_store/chunks_metadata.csv"

# Use the same embedding model used during document processing.
MODEL_NAME = "all-MiniLM-L6-v2"

# Number of relevant chunks retrieved for each question.
TOP_K = 5

# Inform the user that the retrieval system is loading.
print("Loading ResearchMind retriever...")

# Load the saved FAISS vector database.
index = faiss.read_index(INDEX_FILE)

# Load the metadata corresponding to the stored vectors.
metadata = pd.read_csv(METADATA_FILE)

# Load the pretrained embedding model for user questions.
model = SentenceTransformer(MODEL_NAME)

# Confirm that the retrieval system is ready.
print("Retriever loaded successfully.")


# This function searches for chunks related to the user's question.
def search(query, top_k=TOP_K):

    # Convert the user's question into a numerical embedding.
    query_embedding = model.encode(

        # Pass the question as a list containing one string.
        [query],

        # Return the embedding as a NumPy array.
        convert_to_numpy=True,

        # Normalize the question vector for similarity searching.
        normalize_embeddings=True
    )

    # Search the FAISS database for the most similar vectors.
    scores, indices = index.search(

        # Convert the query embedding into the FAISS data format.
        query_embedding.astype("float32"),

        # Specify the number of results to retrieve.
        top_k
    )

    # Create an empty list to store the retrieved results.
    results = []

    # Iterate through the similarity scores and matching indexes.
    for score, index_position in zip(scores[0], indices[0]):

        # FAISS returns -1 when a matching index is unavailable.
        if index_position == -1:

            # Ignore invalid search results.
            continue

        # Retrieve the metadata associated with the matching vector.
        row = metadata.iloc[index_position]

        # Store the retrieved chunk and its related information.
        results.append({

            # Similarity between the question and the text chunk.
            "score": float(score),

            # Unique identification number of the chunk.
            "chunk_id": int(row["chunk_id"]),

            # Identification number of the original research paper.
            "paper_id": row["paper_id"],

            # Title of the retrieved research paper.
            "title": row["title"],

            # Authors of the retrieved paper.
            "authors": row["authors"],

            # Publication year of the retrieved paper.
            "year": int(row["year"]),

            # Research category of the paper.
            "category": row["category"],

            # Original page number for citation purposes.
            "page_number": int(row["page_number"]),

            # Actual research evidence retrieved from the database.
            "text": row["text"]
        })

    # Return the retrieved chunks to the calling function.
    return results


# This function displays the retrieved results in the terminal.
def display_results(results):

    # Print a heading to separate the search results.
    print("\n")
    print("=" * 80)
    print("RESEARCHMIND SEARCH RESULTS")
    print("=" * 80)

    # Display each result along with its ranking.
    for rank, result in enumerate(results, start=1):

        # Display the position of the retrieved result.
        print(f"\nResult #{rank}")

        # Display the similarity score rounded to four decimals.
        print(f"Similarity Score: {result['score']:.4f}")

        # Display the original research paper ID.
        print(f"Paper ID: {result['paper_id']}")

        # Display the research paper title.
        print(f"Title: {result['title']}")

        # Display the original page number.
        print(f"Page: {result['page_number']}")

        # Display the research category.
        print(f"Category: {result['category']}")

        # Display a preview of the retrieved research evidence.
        print("\nText:")
        print(result["text"][:1000])

        # Separate the current result from the next result.
        print("-" * 80)


# Allow the retrieval system to be tested independently.
if __name__ == "__main__":

    # Display instructions for using the terminal interface.
    print("\nResearchMind is ready!")
    print("Type 'exit' to quit.\n")

    # Continue accepting questions until the user decides to exit.
    while True:

        # Read a research question from the user.
        question = input("\nAsk ResearchMind a question: ")

        # Check whether the user wants to stop the program.
        if question.lower() == "exit":

            # Display a closing message.
            print("\nGoodbye!")

            # Exit the continuous question loop.
            break

        # Check whether the user entered an empty question.
        if not question.strip():

            # Skip empty questions and request another question.
            continue

        # Retrieve the five most similar research paper chunks.
        results = search(question, top_k=5)

        # Display the retrieved results in the terminal.
        display_results(results)