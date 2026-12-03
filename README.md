# ResearchMind

### An LLM-Based Research Assistant for Understanding and Comparing Scientific Papers

## Introduction

ResearchMind is a project we developed as part of my Generative AI coursework. Reading multiple research papers and finding the required information can take a lot of time, especially when different papers discuss similar topics using different methods. The main idea behind this project is to make this process easier by developing an application where users can ask research questions and receive answers along with supporting evidence from scientific papers.

The project uses Retrieval-Augmented Generation (RAG) to retrieve relevant information before generating an answer. we used the Qwen3 4B language model through Ollama to run the application locally without depending on paid APIs. The user interface is developed using Streamlit, which allows users to interact with the system and explore the retrieved research sources.

## Project Objectives

- Develop an AI-powered research assistant using RAG.
- Extract and process information from scientific research papers.
- Implement semantic search using text embeddings.
- Store and retrieve relevant research information using FAISS.
- Generate answers using a locally running language model.
- Provide supporting evidence with paper IDs and page numbers.
- Support research paper comparison.
- Develop a simple and interactive web application.

## Features

- Research question answering
- PDF text extraction and preprocessing
- Semantic similarity search
- Research paper comparison
- Evidence-based answer generation
- Paper and page number citations
- Retrieved source visualization
- Local LLM execution
- Interactive Streamlit interface
- No paid API key required

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Main programming language |
| PyMuPDF | PDF text extraction |
| Pandas | Data processing |
| NumPy | Numerical operations and embedding storage |
| Sentence Transformers | Text embedding generation |
| MiniLM-L6-v2 | Semantic text representation |
| FAISS | Vector database and similarity search |
| Ollama | Local language model execution |
| Qwen3 4B | Answer generation |
| Streamlit | Web application development |
| arXiv | Research paper collection |

## System Architecture

```mermaid
flowchart TD
    A[Research Paper PDFs] --> B[PDF Text Extraction]
    B --> C[Text Preprocessing]
    C --> D[Text Chunking]
    D --> E[MiniLM Embeddings]
    E --> F[FAISS Vector Database]

    G[User Question] --> H[Question Embedding]
    H --> I[Semantic Similarity Search]
    F --> I

    I --> J[Retrieve Top 5 Chunks]
    J --> K[Context and Prompt Construction]
    G --> K
    K --> L[Local Qwen3 4B Model]
    L --> M[Generated Answer]
    M --> N[Streamlit Application]
    J --> N
```

## Project Workflow

### 1. Research Paper Collection

The dataset collection script defines eight research papers from arXiv related to Retrieval-Augmented Generation, large language models, text embeddings and RAG evaluation.

The available research papers are downloaded and stored in the documents folder. Their metadata, including paper ID, title, authors, publication year and source URL, is saved in a CSV file.

### 2. Data Preprocessing

The research papers are processed using PyMuPDF to extract text from each PDF page.

The extracted text is stored along with the original paper information and page numbers. Empty pages are ignored during preprocessing.

### 3. Text Chunking

The extracted text is divided into smaller sections called chunks.

The following configuration is used:

| Parameter | Value |
|-----------|-------|
| Chunk size | 500 words |
| Chunk overlap | 100 words |
| Chunking method | Sliding window within each page |

The overlap helps maintain continuity between consecutive chunks and reduces the possibility of losing important information.

### 4. Embedding Generation

The text chunks are converted into numerical vectors using the pretrained all-MiniLM-L6-v2 embedding model.

Each text embedding contains 384 dimensions. These numerical representations help the system identify similarities between research content and user questions.

### 5. Vector Database

The generated embeddings are stored using FAISS.

The project uses IndexFlatIP with normalized embeddings to perform similarity search. When a user enters a question, FAISS identifies the five most similar research paper chunks.

### 6. Retrieval-Augmented Generation

The retrieved research chunks are combined into a structured context containing paper information, page numbers and supporting text.

The context and user question are passed to the local Qwen3 4B model. The model is instructed to generate answers based on the available research evidence.

### 7. User Interface

The Streamlit application allows users to enter research questions and view generated answers.

Users can also expand the retrieved research sources to examine the paper information, similarity scores and supporting evidence.

## Dataset

The project uses a selected collection of eight research papers.

| Paper ID | Research Paper |
|----------|----------------|
| P001 | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks |
| P002 | Lost in the Middle: How Language Models Use Long Contexts |
| P003 | Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection |
| P004 | Corrective Retrieval Augmented Generation |
| P005 | A Survey on Retrieval-Augmented Text Generation for Large Language Models |
| P006 | Retrieval-Augmented Generation for AI-Generated Content: A Survey |
| P007 | RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation |
| P008 | Improving Text Embeddings with Large Language Models |

The research papers are collected from arXiv using the dataset download script.

The original research papers belong to their respective authors. PDF files and derived text are included in the repository only where redistribution is permitted.

## Project Structure

```text
ResearchMind/
│
├── app.py
├── download_papers.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── pdf_processor.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vector_db.py
│   ├── retriever.py
│   ├── llm.py
│   └── rag.py
│
├── data/
│   ├── raw/
│   │   └── papers.csv
│   ├── processed/
│   │   ├── papers_text.csv
│   │   └── paper_chunks.csv
│   └── evaluation/
│
├── documents/
│
├── embeddings/
│   └── chunk_embeddings.npy
│
├── vector_store/
│   ├── researchmind.index
│   └── chunks_metadata.csv
│
├── screenshots/
│
└── presentation/
```

Some folders and files are automatically generated when the data processing pipeline is executed.

## Python File Description

| File | Description |
|------|-------------|
| download_papers.py | Downloads research papers and creates metadata |
| pdf_processor.py | Extracts text from research paper PDFs |
| chunker.py | Divides extracted text into smaller chunks |
| embeddings.py | Generates numerical text embeddings |
| vector_db.py | Creates and stores the FAISS vector index |
| retriever.py | Retrieves relevant research paper chunks |
| llm.py | Communicates with the local Qwen3 model |
| rag.py | Connects retrieval and answer generation |
| app.py | Provides the Streamlit user interface |

## System Requirements

- Windows, Linux or macOS
- Python
- Git
- Ollama
- 16 GB RAM recommended
- Sufficient storage for Python libraries and AI models
- Internet connection for initial setup
- Visual Studio Code (optional)

A dedicated GPU is not mandatory. However, the response generation time depends on the available system resources.

## Installation and Setup

The following instructions are based on Windows PowerShell.

### Step 1: Clone the Repository

```bash
git clone https://github.com/krishnakc64/ResearchMind.git
cd ResearchMind
```

### Step 2: Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source .venv/bin/activate
```

If PowerShell blocks the virtual environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the virtual environment again.

### Step 3: Install Required Libraries

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

If the requirements file is not available, install the main dependencies manually:

```bash
python -m pip install streamlit pandas numpy requests tqdm pymupdf sentence-transformers faiss-cpu
```

### Step 4: Install Ollama

Download and install Ollama from:

https://ollama.com/download

Verify the installation:

```bash
ollama --version
```

### Step 5: Download the Qwen3 Model

```bash
ollama pull qwen3:4b
```

Check the available models:

```bash
ollama list
```

Make sure the Ollama service is running.

If it is not already running, open a separate terminal and execute:

```bash
ollama serve
```

The application communicates with Ollama through the following local API endpoint:

```text
http://localhost:11434/api/chat
```

### Step 6: Download the Embedding Model

Run the following command to download and cache the MiniLM embedding model:

```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2'); print('Embedding model ready')"
```

This step is required when setting up the project on a new computer.

## Running the Complete Data Processing Pipeline

If the processed datasets and FAISS vector database are not available, run the following commands in order.

### Step 1: Download Research Papers

```bash
python download_papers.py
```

This creates the research paper dataset and metadata file.

### Step 2: Extract PDF Text

```bash
python -m src.pdf_processor
```

This generates:

```text
data/processed/papers_text.csv
```

### Step 3: Create Text Chunks

```bash
python -m src.chunker
```

This generates:

```text
data/processed/paper_chunks.csv
```

### Step 4: Generate Embeddings

```bash
python -m src.embeddings
```

This generates:

```text
embeddings/chunk_embeddings.npy
```

### Step 5: Create the FAISS Vector Database

```bash
python -m src.vector_db
```

This generates:

```text
vector_store/researchmind.index
vector_store/chunks_metadata.csv
```

Make sure each step is completed successfully before running the next command.

If the FAISS index and its matching metadata are already available, the data processing pipeline does not need to be executed again.

## Running the Application

Make sure Ollama is running and the Qwen3 4B model is available.

Run the following command from the project root:

```bash
python -m streamlit run app.py --server.fileWatcherType none
```

Open the following URL in your browser:

http://localhost:8501

Enter a research question and click the Ask ResearchMind button.

The system retrieves relevant research evidence and generates an answer using the local language model.

## Testing the Project

### Test Semantic Retrieval

```bash
python -m src.retriever
```

This displays the retrieved research paper chunks, similarity scores, paper IDs and page numbers.

### Test the Complete RAG Pipeline

```bash
python -m src.rag
```

This allows users to ask research questions directly from the terminal.

Enter `exit` to stop the program.

## Example Research Questions

### General Research Questions

- What is Retrieval-Augmented Generation?
- How does Retrieval-Augmented Generation work?
- What are the major limitations of RAG?
- How does semantic search improve information retrieval?

### Research Paper Comparison

- What are the differences between Self-RAG and Corrective RAG?
- Compare traditional RAG, Self-RAG and Corrective RAG.
- How do Self-RAG and Corrective RAG address unreliable retrieval?
- Compare the advantages and limitations of different RAG approaches.

### Research Findings

- What does the Lost in the Middle paper explain about long contexts?
- What are the challenges involved in evaluating RAG systems?
- How can text embeddings improve semantic retrieval?

## Application Screenshots

### 1. ResearchMind Home Page

<!-- Add the actual application home page screenshot here. -->

<!-- ![ResearchMind Home Page](screenshots/home_page.png) -->

### 2. Data Preprocessing Output

<!-- Add the terminal screenshot showing PDF extraction results. -->

<!-- ![PDF Preprocessing](screenshots/pdf_preprocessing.png) -->

### 3. Text Chunking Output

<!-- Add the terminal screenshot showing the number of generated chunks. -->

<!-- ![Text Chunking](screenshots/text_chunking.png) -->

### 4. Embedding Generation

<!-- Add the screenshot showing the embedding count and dimensions. -->

<!-- ![Embedding Generation](screenshots/embedding_output.png) -->

### 5. FAISS Vector Database

<!-- Add the screenshot showing the embedding shape and stored vectors. -->

<!-- ![FAISS Database](screenshots/faiss_output.png) -->

### 6. Research Question Answering

<!-- Add the actual Streamlit answer with citations. -->

<!-- ![Research Answer](screenshots/research_answer.png) -->

### 7. Retrieved Research Sources

<!-- Add an expanded research source showing evidence and similarity score. -->

<!-- ![Retrieved Sources](screenshots/retrieved_sources.png) -->

### 8. Research Paper Comparison

<!-- Add the generated comparison between Self-RAG and Corrective RAG. -->

<!-- ![Paper Comparison](screenshots/paper_comparison.png) -->

## Evaluation

The project can be evaluated by comparing answers generated by the local language model with and without retrieved research evidence.

The following criteria can be considered during evaluation:

| Evaluation Metric | Description |
|-------------------|-------------|
| Answer Correctness | Checks whether the generated answer is factually correct |
| Faithfulness | Checks whether the answer is supported by retrieved evidence |
| Citation Accuracy | Checks whether the cited paper and page numbers are correct |
| Retrieval Relevance | Measures how relevant the retrieved chunks are to the question |
| Response Time | Measures the time required to generate an answer |
| Hallucination | Checks whether the model generates unsupported information |

Actual numerical results will be added after completing and verifying the evaluation.

<!-- ![Evaluation Results](screenshots/evaluation_results.png) -->

## Challenges Faced

During the development of this project, one of the main challenges was running a language model locally with limited computing resources. Since the project uses a local model, the response generation time depends on the available hardware.

Another challenge was selecting a suitable chunk size and maintaining the connection between the retrieved text and the original research paper. Preserving the paper IDs and page numbers was important because the application provides supporting references along with the generated answer.

I also worked on connecting the different components, including PDF processing, embeddings, FAISS, Ollama and Streamlit, into a single working pipeline.

## Limitations

- The current dataset contains a limited collection of research papers.
- Response generation may be slower on computers without dedicated GPUs.
- Longer text chunks may be truncated by the embedding model.
- The system retrieves a fixed number of research chunks.
- Retrieved information may not always be relevant to the question.
- Generated answers and citations still require verification.
- The current system does not guarantee completely hallucination-free answers.
- Research paper comparison depends on whether relevant evidence from both papers is retrieved.

## Future Improvements

In the future, we would like to improve this project by adding more features and increasing the size of the research paper collection.

Some possible improvements include:

- Allow users to upload their own research papers.
- Support larger research paper collections.
- Improve chunking and retrieval strategies.
- Add hybrid search and reranking methods.
- Provide more structured research paper comparisons.
- Generate automatic research paper summaries.
- Identify possible research gaps.
- Improve citation verification.
- Conduct a larger evaluation of the RAG system.
- Improve application performance and response time.

## Learning Outcomes

Through this project, we gained practical experience in developing a Retrieval-Augmented Generation application using Python.

we learned how to extract and process information from PDF documents, generate text embeddings, perform semantic similarity search and connect retrieved information to a local language model.

The project also helped us understand the importance of data preprocessing, prompt engineering, retrieval quality and source verification when developing applications using large language models.

## Conclusion

ResearchMind demonstrates how Retrieval-Augmented Generation can be used to support research paper understanding and question answering.

Instead of depending only on the knowledge of a language model, the system retrieves information from scientific research papers and provides the retrieved evidence to the model before generating an answer.

Developing this project helped me understand how different Generative AI technologies can work together to solve a practical problem. It also gave me experience in building an end-to-end AI application without depending on paid language model APIs.

## Author

1. **Krishna Chaithanya Reddy Kuncham** (MA25056) – [GitHub Profile](https://github.com/krishnakc64)

2. **Sandeep Naidu Penta** (PV38057) – [GitHub Profile](https://github.com/sandeepnaidupenta)

Master's in Professional Studies - Data Science

University of Maryland, Baltimore County (UMBC)

## Acknowledgements

This project was developed as part of my Generative AI coursework at the University of Maryland, Baltimore County.

We would like to acknowledge the researchers and developers behind the scientific research papers, FAISS, Sentence Transformers, Ollama, Qwen3, PyMuPDF and Streamlit, which made the development of this project possible.

This project is developed for academic and educational purposes.
