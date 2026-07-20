# Large Language Models (LLM) Assignment - Complete Project

A modular, clean, PEP-8 compliant Python project implementing core LLM engineering concepts:
1. **Q1. LLM Workflow** (Basic prompt/completion using official free/paid LLM SDKs).
2. **Q2. Prompt Chaining** (Multi-step sequential workflow: Topic $\rightarrow$ Summary $\rightarrow$ Key Points $\rightarrow$ Questions).
3. **Q3. Agentic AI** (Autonomous Python AI agent with Planning, Sequential Execution, and Synthesis).
4. **Q4. RAG-Based QA** (Retrieval-Augmented Generation using document loading, chunking, ChromaDB vector store, semantic search, and grounded QA).

---

## 🎁 Supported FREE APIs & Backends

The codebase includes built-in auto-detection for multiple **100% FREE** API providers and local models:
1. **Google Gemini API (100% Free)**: Get key from [Google AI Studio](https://aistudio.google.com/)
2. **Groq API (100% Free - Ultra-Fast)**: Get key from [Groq Console](https://console.groq.com/)
3. **Local Ollama (100% Free & Offline)**: Download and run models locally from [Ollama.com](https://ollama.com/)
4. **OpenAI API**: Standard OpenAI platform support.

---

## 📁 Project Directory Structure

```text
llm_assignment_project/
├── .env.example              # Template for Free API keys (Gemini, Groq, OpenAI, Ollama)
├── .gitignore                # Ignores .env, venv, Chroma cache, __pycache__
├── requirements.txt          # Third-party dependencies
├── README.md                 # Setup guide, execution commands, and sample I/O
├── ASSIGNMENT_REPORT.md      # Submission-ready academic markdown report
├── q1_llm_workflow/          # Q1 Module: LLM Workflow
│   ├── __init__.py
│   └── main.py
├── q2_prompt_chaining/       # Q2 Module: Prompt Chaining
│   ├── __init__.py
│   └── main.py
├── q3_agentic_ai/            # Q3 Module: Agentic AI Agent
│   ├── __init__.py
│   └── main.py
└── q4_rag_qa/                # Q4 Module: RAG Question Answering
    ├── __init__.py
    ├── sample_document.txt   # Default text document for testing RAG
    └── main.py
```

---

## ⚙️ Installation & Setup Guide

### 1. Prerequisites
- **Python 3.11+** installed on your system.
- Any one of the free API keys listed above (or local Ollama).

### 2. Clone / Open Project Directory
Navigate to the project directory:
```bash
cd llm_assignment_project
```

### 3. Create & Activate Virtual Environment
- **Windows (PowerShell)**:
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate
  ```
- **macOS / Linux**:
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### 4. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Configure API Key (.env)
1. Copy `.env.example` to `.env`:
   - **Windows**: `copy .env.example .env`
   - **macOS/Linux**: `cp .env.example .env`
2. Insert any free API key into `.env`:
   ```env
   # Example: Google Gemini Free API Key
   GEMINI_API_KEY=AIzaSyYourActualGeminiApiKeyHere

   # OR Groq Free API Key
   GROQ_API_KEY=gsk_YourActualGroqApiKeyHere
   ```

---

## 🚀 Execution Instructions

### Question 1: LLM Workflow (Q1)
```bash
python -m q1_llm_workflow.main
```

### Question 2: Prompt Chaining (Q2)
```bash
python -m q2_prompt_chaining.main
```

### Question 3: Agentic AI Workflow (Q3)
```bash
python -m q3_agentic_ai.main
```

### Question 4: RAG-Based Question Answering (Q4)
```bash
python -m q4_rag_qa.main
```
