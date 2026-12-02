"""
This file is responsible for dividing the extracted research paper
text into smaller sections called chunks. Instead of processing an
entire research paper at once, we divide the text into smaller parts
so that the embedding model can process the information more easily.

I used a chunk size of 500 words with an overlap of 100 words.
The overlap helps maintain continuity between consecutive chunks
and reduces the possibility of losing important information when
a paragraph is divided into separate chunks.
"""

# Import os to work with file and folder paths.
import os

# Import pandas to read and store research paper data.
import pandas as pd

# Location of the extracted research paper text.
INPUT_FILE = "data/processed/papers_text.csv"

# Location where the generated chunks will be saved.
OUTPUT_FILE = "data/processed/paper_chunks.csv"

# Maximum number of words in each chunk.
CHUNK_SIZE = 500

# Number of words shared between consecutive chunks.
CHUNK_OVERLAP = 100


# This function divides the given text into smaller chunks.
def create_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):

    # Split the text into individual words.
    words = text.split()

    # Create an empty list to store the generated chunks.
    chunks = []

    # Start chunking from the first word.
    start = 0

    # Continue until all the words have been processed.
    while start < len(words):

        # Calculate the ending position of the current chunk.
        end = start + chunk_size

        # Select the words that belong to the current chunk.
        chunk_words = words[start:end]

        # Check whether the selected chunk contains any words.
        if chunk_words:

            # Combine the words into text and add it to the list.
            chunks.append(" ".join(chunk_words))

        # Move forward while keeping the required overlap.
        start += chunk_size - overlap

    # Return all the generated text chunks.
    return chunks


# This function creates chunks for all the research papers.
def create_paper_chunks():

    # Display a message to indicate that processing has started.
    print("Loading extracted paper text...")

    # Read the CSV file containing the extracted paper text.
    df = pd.read_csv(INPUT_FILE)

    # Create a list to store chunks from all research papers.
    all_chunks = []

    # Assign a unique identification number to each chunk.
    global_chunk_id = 0

    # Go through each extracted research paper page.
    for _, row in df.iterrows():

        # Convert the extracted text into a string.
        text = str(row["text"])

        # Divide the page text into smaller chunks.
        chunks = create_chunks(text)

        # Process each chunk generated from the current page.
        for local_chunk_id, chunk in enumerate(chunks):

            # Store the chunk along with its original paper information.
            all_chunks.append({

                # Unique chunk ID across all research papers.
                "chunk_id": global_chunk_id,

                # ID of the original research paper.
                "paper_id": row["paper_id"],

                # Title of the research paper.
                "title": row["title"],

                # Authors of the research paper.
                "authors": row["authors"],

                # Publication year of the paper.
                "year": row["year"],

                # Research category of the paper.
                "category": row["category"],

                # Original page number used for source citations.
                "page_number": row["page_number"],

                # Position of the chunk within the current page.
                "local_chunk_id": local_chunk_id,

                # Actual text contained in the chunk.
                "text": chunk
            })

            # Increase the ID before processing the next chunk.
            global_chunk_id += 1

    # Convert the collected chunks into a pandas DataFrame.
    chunks_df = pd.DataFrame(all_chunks)

    # Save the chunks and their metadata into a CSV file.
    chunks_df.to_csv(OUTPUT_FILE, index=False)

    # Display the final chunking results.
    print("\n----------------------------------------")
    print("Chunking complete!")
    print("----------------------------------------")

    # Display the number of original paper pages.
    print(f"Original pages: {len(df)}")

    # Display the total number of generated chunks.
    print(f"Total chunks: {len(chunks_df)}")

    # Display the configured chunk size.
    print(f"Chunk size: {CHUNK_SIZE} words")

    # Display the configured overlap size.
    print(f"Chunk overlap: {CHUNK_OVERLAP} words")

    # Display the location of the output file.
    print(f"Saved to: {OUTPUT_FILE}")


# Run the chunking process when this file is executed directly.
if __name__ == "__main__":
    create_paper_chunks()