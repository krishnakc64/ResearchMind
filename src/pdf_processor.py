"""
This file is responsible for extracting text from the research
papers downloaded for the ResearchMind project. Since the research
papers are available in PDF format, we need to convert them into
text before performing any further processing.

I used the PyMuPDF library to extract text from each page separately.
Along with the extracted text, I also store information such as
the paper ID, title, authors, publication year and page number.
This information helps the system provide source citations when
generating answers to research questions.
"""

# Import os to manage file paths and directories.
import os

# Import PyMuPDF to open and extract text from PDF documents.
import fitz

# Import pandas to handle structured data and CSV files.
import pandas as pd

# Folder containing the downloaded research papers.
PDF_FOLDER = "documents"

# Folder where the extracted text will be stored.
OUTPUT_FOLDER = "data/processed"

# CSV file containing information about the research papers.
METADATA_FILE = "data/raw/papers.csv"

# Create the output folder if it does not already exist.
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# This function extracts text from an individual PDF document.
def extract_text_from_pdf(pdf_path):

    # Open the PDF document using PyMuPDF.
    document = fitz.open(pdf_path)

    # Create a list to store text from each page.
    pages = []

    # Go through every page in the PDF document.
    for page_number, page in enumerate(document):

        # Extract the readable text from the current page.
        text = page.get_text("text")

        # Store the extracted text along with its page number.
        pages.append({

            # Add one because Python indexing starts from zero.
            "page_number": page_number + 1,

            # Store the extracted page content.
            "text": text
        })

    # Close the PDF document to release system resources.
    document.close()

    # Return the extracted pages.
    return pages


# This function processes all the downloaded research papers.
def process_all_papers():

    # Load the metadata of the available research papers.
    metadata = pd.read_csv(METADATA_FILE)

    # Create a list to collect extracted text from all papers.
    all_documents = []

    # Iterate through each research paper in the metadata.
    for _, paper in metadata.iterrows():

        # Get the unique ID of the current paper.
        paper_id = paper["paper_id"]

        # Construct the path of the corresponding PDF file.
        pdf_path = os.path.join(PDF_FOLDER, f"{paper_id}.pdf")

        # Check whether the PDF file exists.
        if not os.path.exists(pdf_path):

            # Display a message if the PDF is missing.
            print(f"PDF not found: {pdf_path}")

            # Skip the missing paper and continue with the next one.
            continue

        # Display the ID of the paper currently being processed.
        print(f"Processing {paper_id}...")

        # Extract text from every page of the current paper.
        pages = extract_text_from_pdf(pdf_path)

        # Process each extracted page.
        for page in pages:

            # Ignore pages that do not contain readable text.
            if page["text"].strip():

                # Store the page content and its related metadata.
                all_documents.append({

                    # Unique identification number of the paper.
                    "paper_id": paper_id,

                    # Original title of the research paper.
                    "title": paper["title"],

                    # Authors who published the paper.
                    "authors": paper["authors"],

                    # Publication year of the research paper.
                    "year": paper["year"],

                    # Category to which the paper belongs.
                    "category": paper["category"],

                    # Page number for future source references.
                    "page_number": page["page_number"],

                    # Remove unnecessary whitespace from the text.
                    "text": page["text"].strip()
                })

    # Define the location of the final processed CSV file.
    output_path = os.path.join(OUTPUT_FOLDER, "papers_text.csv")

    # Convert the extracted information into a DataFrame.
    output_df = pd.DataFrame(all_documents)

    # Save the extracted information without DataFrame row indexes.
    output_df.to_csv(output_path, index=False)

    # Display a message after processing is completed.
    print("\n----------------------------------------")
    print("PDF processing complete!")
    print("----------------------------------------")

    # Display the total number of extracted pages.
    print(f"Pages extracted: {len(output_df)}")

    # Display the location of the processed file.
    print(f"Saved to: {output_path}")


# Execute the PDF processing function when running this file directly.
if __name__ == "__main__":
    process_all_papers()