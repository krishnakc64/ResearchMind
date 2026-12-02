"""
This file is responsible for collecting the research papers used
in the ResearchMind project. I selected eight research papers
related to Retrieval-Augmented Generation, large language models,
text embeddings and RAG evaluation from the arXiv repository.

The script downloads the PDF documents and stores them in a
separate documents folder. It also creates a CSV file containing
the metadata of each successfully collected paper. This metadata
is used during PDF processing, retrieval and source citation.
Automating the downloading process makes the dataset collection
more consistent and reproducible.
"""

# Import os to create folders and manage file paths.
import os

# Import requests to download PDF files from arXiv.
import requests

# Import pandas to create and save the paper metadata.
import pandas as pd

# Import tqdm to display the download progress.
from tqdm import tqdm

# Folder where the downloaded PDF documents will be stored.
PAPER_DIR = "documents"

# Location of the CSV file containing research paper metadata.
METADATA_FILE = "data/raw/papers.csv"

# Create the documents folder if it does not already exist.
os.makedirs(PAPER_DIR, exist_ok=True)

# Create the raw data folder for storing the metadata.
os.makedirs("data/raw", exist_ok=True)

# Define the research papers selected for the project.
# Each dictionary contains the information of one research paper.
papers = [

    # Original research paper introducing the RAG approach.
    {
        "paper_id": "P001",
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "authors": "Patrick Lewis et al.",
        "year": 2020,
        "category": "RAG",
        "arxiv_id": "2005.11401"
    },

    # Research paper studying how LLMs process long contexts.
    {
        "paper_id": "P002",
        "title": "Lost in the Middle: How Language Models Use Long Contexts",
        "authors": "Nelson F. Liu et al.",
        "year": 2023,
        "category": "LLM Context",
        "arxiv_id": "2307.03172"
    },

    # Research paper exploring retrieval and self-reflection in RAG.
    {
        "paper_id": "P003",
        "title": "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
        "authors": "Akari Asai et al.",
        "year": 2023,
        "category": "RAG",
        "arxiv_id": "2310.11511"
    },

    # Research paper exploring corrective retrieval techniques.
    {
        "paper_id": "P004",
        "title": "Corrective Retrieval Augmented Generation",
        "authors": "Zhiying Xiong et al.",
        "year": 2024,
        "category": "RAG",
        "arxiv_id": "2401.15884"
    },

    # Survey paper discussing retrieval-augmented text generation.
    {
        "paper_id": "P005",
        "title": "A Survey on Retrieval-Augmented Text Generation for Large Language Models",
        "authors": "Yizheng Huang and Jimmy Huang",
        "year": 2024,
        "category": "RAG Survey",
        "arxiv_id": "2404.10981"
    },

    # Survey paper discussing RAG for AI-generated content.
    {
        "paper_id": "P006",
        "title": "Retrieval-Augmented Generation for AI-Generated Content: A Survey",
        "authors": "Penghao Zhao et al.",
        "year": 2024,
        "category": "RAG Survey",
        "arxiv_id": "2402.19473"
    },

    # Research paper focused on evaluating RAG systems.
    {
        "paper_id": "P007",
        "title": "RAGCHECKER: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation",
        "authors": "Dongyu Ru et al.",
        "year": 2024,
        "category": "RAG Evaluation",
        "arxiv_id": "2408.08067"
    },

    # Research paper discussing improvements in text embeddings.
    {
        "paper_id": "P008",
        "title": "Improving Text Embeddings with Large Language Models",
        "authors": "Liang Wang et al.",
        "year": 2024,
        "category": "Embeddings",
        "arxiv_id": "2401.00368"
    }
]


# This function downloads an individual research paper from arXiv.
def download_pdf(arxiv_id, output_path):

    # Construct the PDF download URL using the paper's arXiv ID.
    url = f"https://arxiv.org/pdf/{arxiv_id}"

    # Send an HTTP request to download the PDF.
    response = requests.get(url, timeout=60)

    # Raise an exception if the download request is unsuccessful.
    response.raise_for_status()

    # Open the destination file in binary writing mode.
    with open(output_path, "wb") as file:

        # Write the downloaded PDF content into the local file.
        file.write(response.content)


# Create a list to store metadata of successfully collected papers.
metadata = []

# Inform the user that the dataset collection process has started.
print("\nDownloading ResearchMind paper corpus...\n")

# Iterate through the selected papers while displaying progress.
for paper in tqdm(papers):

    # Use the unique paper ID as the PDF filename.
    filename = f"{paper['paper_id']}.pdf"

    # Construct the local path for storing the PDF.
    output_path = os.path.join(PAPER_DIR, filename)

    # Handle possible errors during the downloading process.
    try:

        # Check whether the paper has already been downloaded.
        if not os.path.exists(output_path):

            # Download the paper only if it is not available locally.
            download_pdf(paper["arxiv_id"], output_path)

        # Add the local PDF location to the paper metadata.
        paper["pdf_path"] = output_path

        # Store the original arXiv webpage for future reference.
        paper["source_url"] = (
            f"https://arxiv.org/abs/{paper['arxiv_id']}"
        )

        # Add the successfully collected paper to the metadata list.
        metadata.append(paper)

    # Handle any errors without stopping the entire collection process.
    except Exception as error:

        # Display the paper ID and the reason for the failure.
        print(f"\nFailed to download {paper['paper_id']}: {error}")

# Convert the collected paper metadata into a DataFrame.
metadata_df = pd.DataFrame(metadata)

# Save the metadata as a CSV file without row indexes.
metadata_df.to_csv(METADATA_FILE, index=False)

# Display a message after the collection process is completed.
print("\n----------------------------------------")
print("ResearchMind dataset created successfully!")
print("----------------------------------------")

# Display the number of papers successfully collected.
print(f"\nPapers downloaded: {len(metadata_df)}")

# Display the location of the saved metadata.
print(f"Metadata saved to: {METADATA_FILE}")

# Display the folder containing the research paper PDFs.
print(f"PDFs saved to: {PAPER_DIR}/")