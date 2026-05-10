# GroundTruth: CSC 7644 RAG Study Assistant

## 1. Project Title and Overview

**GroundTruth** is a course-specific Retrieval-Augmented Generation (RAG) study assistant built over the CSC 7644 course materials. The application helps users ask questions about the course, retrieve relevant passages from the assigned PDFs and slide decks, and return citation-grounded answers with source document and page references.

This project addresses a practical study problem: CSC 7644 covers multiple advanced LLM topics across many documents, so students often spend too much time manually searching through slides and PDFs to find definitions, methods, and examples. GroundTruth provides a single interface for grounded question answering over the course corpus instead of relying on a prompt-only chatbot that may hallucinate. This application was developed as the **final project for CSC 7644: Applied LLM Development**.

---

## 2. Key Features / Capabilities

- Answers course-specific questions over CSC 7644 PDFs and slide decks using a RAG pipeline.
- Retrieves the top relevant text chunks before answering.
- Returns citation-grounded responses with **source document** and **page number**.
- Supports a **local extractive evidence mode** for smoke tests and debugging.
- Supports **LLM-based synthesis** using a local Ollama model for final answers.
- Supports a **prompt-only baseline mode** for evaluation against the RAG pipeline.
- Provides a **Streamlit web interface** for interactive querying.
- Includes evaluation scripts for retrieval quality, groundedness review, latency, and baseline comparison.

---

## 3. Tech Stack and Architecture (High-Level)

### Models, APIs, and Frameworks

- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Local LLM backend:** `qwen2.5:3b` via **Ollama**
- **UI framework:** **Streamlit**
- **PDF parsing:** `pypdf`
- **Similarity / retrieval utilities:** `scikit-learn`, `numpy`
- **Programming language:** Python 3

### High-Level Architecture

GroundTruth uses a simple closed-corpus RAG workflow:

1. Course PDFs are loaded and cleaned.
2. Each document is split into smaller text chunks with source/page metadata.
3. Each chunk is embedded using a sentence-transformer model.
4. At query time, the user question is embedded and compared against the stored chunk embeddings.
5. The top retrieved chunks are passed into the answer generator.
6. The generator returns either:
   - a local extractive evidence-grounded answer, or
   - a synthesized answer using a local Ollama model.
7. The Streamlit app displays the answer along with retrieved evidence and citations.

### Main Components

- **Data loader / ingestion:** loads PDFs, removes repeated Moodle boilerplate, and prepares page text.
- **Retriever:** builds the embedding index and retrieves top-k chunks for a question.
- **Generator:** creates either a grounded RAG answer or a prompt-only baseline answer.
- **UI:** Streamlit front end for user interaction.
- **Evaluation scripts:** run batch evaluation and save outputs for manual scoring.

---

## 4. Setup Instructions

These instructions assume a **Windows machine** and a **conda-based Python environment**, since that is how the project was developed. The same logic should work on Linux/macOS with minor path changes.

### Prerequisites

- Python 3.10+ recommended
- Conda or Miniconda installed
- Git installed
- Ollama installed locally
- Course PDFs available locally in a folder

### Step 1: Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### Step 2: Create or activate a conda environment

```bash
conda create -n csenv1 python=3.11 -y
conda activate csenv1
```

If you already have a working environment, activate it instead.

### Step 3: Install Python dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Install and prepare Ollama

Install Ollama from the official website, then pull the model used in this project:

```bash
"%LOCALAPPDATA%\Programs\Ollama\ollama.exe" pull qwen2.5:3b
```

To verify installation:

```bash
"%LOCALAPPDATA%\Programs\Ollama\ollama.exe" ls
```

### Step 5: Prepare the course documents

Create a folder named `course_docs/` in the project root and place the CSC 7644 course PDFs inside it.

Example:

```text
course_docs/
  Module 1 Resources _ LSU Moodle 4.5.pdf
  Module 2 Resources _ LSU Moodle 4.5.pdf
  ...
  Module 7 Resources _ LSU Moodle 4.5.pdf
```

### Step 6: Configure environment variables

Copy the example environment file:

```bash
copy .env.example .env
```

Then edit `.env` if needed.

#### Environment variables used by this project

- `OLLAMA_MODEL` — optional; defaults to `qwen2.5:3b`
- `OPENAI_API_KEY` — optional; only needed if you want to use OpenAI instead of the local Ollama fallback

Example `.env` values:

```env
OLLAMA_MODEL=qwen2.5:3b
OPENAI_API_KEY=
```

**Important:** This project does **not** require an OpenAI API key to run the final local version. The final implementation uses a local Ollama model. Do **not** commit `.env` or any real secrets to GitHub.

---

## 5. Running the Application

### Build the retrieval index

Run this first to ingest and index the course documents:

```bash
python main.py build --docs_dir ./course_docs --index_path ./artifacts/groundtruth_index.pkl --chunk_size 250 --overlap 40
```

### Run a CLI query

```bash
python main.py query --index_path ./artifacts/groundtruth_index.pkl --question "What is retrieval-augmented generation?"
```

### Run a synthesized query with the local LLM backend

```bash
python main.py query --index_path ./artifacts/groundtruth_index.pkl --question "What is retrieval-augmented generation?" --use_openai
```

In the final local setup, the `--use_openai` flag triggers synthesized answer generation and automatically falls back to Ollama when no valid OpenAI API key is present.

### Launch the Streamlit web application

```bash
streamlit run app/ui.py
```

After the server starts, open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

### How a user interacts with the app

- Open the Streamlit interface in the browser.
- Enter a course-specific question.
- The system retrieves the top relevant chunks.
- The app displays:
  - the answer,
  - the retrieved passages,
  - the source document name,
  - and page numbers.

### Run evaluation

```bash
python evaluation/run_eval.py --index_path ./artifacts/groundtruth_index.pkl --questions_csv ./evaluation/eval_questions.csv --out_csv ./evaluation/eval_results.csv --mode both
```

This generates evaluation results for both RAG and baseline modes.

---

## 6. Repository Organization

```text
app/
  __init__.py          # package marker
  ingest.py            # PDF loading, cleaning, and chunking
  retriever.py         # embedding-based retrieval and index handling
  generator.py         # grounded answer generation and baseline generation
  ui.py                # Streamlit application

evaluation/
  eval_questions.csv   # evaluation questions and expected source labels
  run_eval.py          # batch evaluation script
  eval_results.csv     # generated evaluation output (created after running eval)

course_docs/           # local CSC 7644 PDFs used as the corpus
artifacts/             # generated index files and local artifacts

main.py                # CLI entry point for build/query
requirements.txt       # Python dependencies
.env.example           # example environment variable file
README.md              # project documentation
```

### Quick file guide

- `app/ingest.py` — where course PDFs are parsed and cleaned.
- `app/retriever.py` — where embeddings are created and top-k chunks are retrieved.
- `app/generator.py` — where RAG answers and baseline answers are produced.
- `app/ui.py` — where the Streamlit interface is defined.
- `main.py` — easiest place to run build and query commands from the terminal.
- `evaluation/run_eval.py` — batch evaluation over a CSV of questions.
- `evaluation/eval_questions.csv` — the hand-labeled or partially labeled evaluation set.

---

## 7. Attributions and Citations

This project was built for coursework and uses/adapts ideas from official documentation and course materials. Any external logic adapted from examples should be cited in code comments where applicable.

### External tools, libraries, and documentation referenced

- **Ollama documentation** for local model setup and CLI usage
- **Sentence Transformers documentation** for local embedding models
- **Streamlit documentation** for the web interface
- **pypdf documentation** for PDF parsing
- **scikit-learn documentation** for similarity computations

### Academic context

The project idea, evaluation design, and scoped system requirements were developed from the CSC 7644 final project process and the author’s approved midterm proposal. The CSC 7644 course materials themselves are the underlying corpus for the RAG pipeline and are used only for this academic project.

If any code is directly adapted from a tutorial, GitHub repository, or documentation example, cite that source clearly in the relevant file comments and in this README.
