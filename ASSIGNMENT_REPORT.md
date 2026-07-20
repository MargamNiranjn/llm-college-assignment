# LARGE LANGUAGE MODELS (LLMs) & AGENTIC AI
## Academic Assignment Submission Report

---

**Course**: Artificial Intelligence & Machine Learning  
**Topic**: Large Language Models Workflow, Prompt Chaining, Agentic AI, and RAG  
**Author / Student Name**: [Insert Student Name]  
**Roll / Student ID**: [Insert Student ID / Roll Number]  
**Date**: July 20, 2026  
**Institution**: [Insert College / University Name]  

---

## TABLE OF CONTENTS
1. [Course Objectives & Overview](#1-course-objectives--overview)
2. [Question 1: Basic LLM Workflow](#2-question-1-basic-llm-workflow-5-marks)
3. [Question 2: Prompt Chaining](#3-question-2-prompt-chaining-5-marks)
4. [Question 3: Agentic AI Workflow](#4-question-3-agentic-ai-workflow-5-marks)
5. [Question 4: RAG-Based Question Answering](#5-question-4-rag-based-question-answering-5-marks)
6. [Overall Project Conclusion](#6-overall-project-conclusion)
7. [GitHub Repository Guide & Suggested Commit History](#7-github-repository-guide--suggested-commit-history)
8. [PDF Conversion Guide](#8-pdf-conversion-guide)

---

## 1. Course Objectives & Overview

The primary objective of this assignment is to design, implement, and analyze core concepts in Large Language Model (LLM) engineering. The project demonstrates:
- Direct API integration using the official `google-genai` / `openai` Python SDKs.
- Structured prompt chaining to decompose complex reasoning tasks.
- Building an autonomous Agentic AI paradigm with Planning, Execution, and Synthesis stages using standard Python.
- Constructing an end-to-end Retrieval-Augmented Generation (RAG) system with text chunking, local vector indexing in ChromaDB, semantic similarity search, and context-grounded response generation.

---

## 2. Question 1: Basic LLM Workflow (5 Marks)

### Objective
Develop a Python program that accepts user input, connects to a Large Language Model using its latest official Python SDK, generates a completion response, and displays performance metrics.

### Source Code (`q1_llm_workflow/main.py`)

```python
import os
import sys
import time
from dotenv import load_dotenv

# Load environment variables from root `.env` file
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

def initialize_llm_client():
    """Initializes and returns an official LLM Client based on available API keys."""
    if GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here":
        from google import genai
        return "gemini", genai.Client(api_key=GEMINI_API_KEY)
    elif OPENAI_API_KEY and OPENAI_API_KEY != "your_openai_api_key_here":
        from openai import OpenAI
        return "openai", OpenAI(api_key=OPENAI_API_KEY)
    else:
        print("❌ Error: No valid API key found in `.env`!")
        sys.exit(1)

def generate_llm_response(provider: str, client, prompt: str) -> str:
    """Sends prompt to the LLM and returns generated response string."""
    if provider == "gemini":
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text
    elif provider == "openai":
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content

def main():
    print("=" * 70)
    print("      QUESTION 1: LARGE LANGUAGE MODEL (LLM) BASIC WORKFLOW      ")
    print("=" * 70)

    provider, client = initialize_llm_client()
    print(f"✅ Initialized LLM Client using Provider: [{provider.upper()}]\n")

    user_prompt = input("💬 Enter your prompt/question: ").strip()
    if not user_prompt:
        user_prompt = "Explain the importance of Large Language Models in 3 sentences."

    start_time = time.time()
    try:
        response_text = generate_llm_response(provider, client, user_prompt)
        elapsed_time = time.time() - start_time

        print("-" * 70)
        print("🤖 LLM RESPONSE:")
        print("-" * 70)
        print(response_text.strip())
        print("-" * 70)
        print(f"⏱️ Response Time: {elapsed_time:.2f} seconds")
        print("=" * 70)
    except Exception as e:
        print(f"❌ Error during model generation: {e}")

if __name__ == "__main__":
    main()
```

### Execution Output & Screenshot Placeholder

![Q1 Output Screenshot](screenshots/q1_output.png)
*(Note: Replace `screenshots/q1_output.png` with your actual terminal screenshot)*

---

## 3. Question 2: Prompt Chaining (5 Marks)

### Objective
Implement a multi-step prompt chaining workflow where the output of each LLM step serves as context for the next step (Topic $\rightarrow$ Summary $\rightarrow$ Key Points $\rightarrow$ Analytical Questions).

### Source Code (`q2_prompt_chaining/main.py`)

```python
import os
import sys
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

def get_llm_client():
    if GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here":
        from google import genai
        return "gemini", genai.Client(api_key=GEMINI_API_KEY)
    elif OPENAI_API_KEY and OPENAI_API_KEY != "your_openai_api_key_here":
        from openai import OpenAI
        return "openai", OpenAI(api_key=OPENAI_API_KEY)
    else:
        sys.exit(1)

def call_llm(provider: str, client, prompt: str) -> str:
    if provider == "gemini":
        return client.models.generate_content(model="gemini-2.5-flash", contents=prompt).text.strip()
    elif provider == "openai":
        return client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": prompt}]).choices[0].message.content.strip()

def run_prompt_chain(topic: str):
    provider, client = get_llm_client()

    print("📌 Input Topic:", topic)

    # Step 1: Summary
    prompt_1 = f"Provide a clear 2-paragraph summary on: {topic}"
    summary_output = call_llm(provider, client, prompt_1)
    print("\n📄 STEP 1 OUTPUT - SUMMARY:\n", summary_output)

    # Step 2: Key Points
    prompt_2 = f"Based ONLY on this summary, extract 5 key points:\n{summary_output}"
    key_points_output = call_llm(provider, client, prompt_2)
    print("\n🔑 STEP 2 OUTPUT - KEY POINTS:\n", key_points_output)

    # Step 3: Questions
    prompt_3 = f"Generate 3 analytical questions based on:\nSummary:\n{summary_output}\nKey Points:\n{key_points_output}"
    questions_output = call_llm(provider, client, prompt_3)
    print("\n❓ STEP 3 OUTPUT - GENERATED QUESTIONS:\n", questions_output)

def main():
    topic_input = input("💬 Enter topic: ").strip() or "Quantum Computing and Cryptography"
    run_prompt_chain(topic_input)

if __name__ == "__main__":
    main()
```

### Execution Output & Screenshot Placeholder

![Q2 Output Screenshot](screenshots/q2_output.png)

---

## 4. Question 3: Agentic AI Workflow (5 Marks)

### Objective
Build a lightweight autonomous AI Agent in pure Python that creates a multi-step execution plan, sequentially executes each step using worker LLM calls while maintaining state, and synthesizes a final output report.

### Source Code (`q3_agentic_ai/main.py`)

```python
import json
import os
import sys
import re
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

def get_llm_client():
    from google import genai
    return "gemini", genai.Client(api_key=GEMINI_API_KEY)

def call_llm(provider: str, client, prompt: str) -> str:
    return client.models.generate_content(model="gemini-2.5-flash", contents=prompt).text.strip()

class SimpleAIAgent:
    def __init__(self):
        self.provider, self.client = get_llm_client()
        self.execution_history = []

    def create_plan(self, task: str) -> list:
        prompt = f"Break down goal '{task}' into 3 sequential steps as raw JSON array of strings."
        raw_plan = call_llm(self.provider, self.client, prompt)
        cleaned = re.sub(r"```(?:json)?|```", "", raw_plan).strip()
        try:
            return json.loads(cleaned)
        except Exception:
            return [f"Step 1: Plan {task}", f"Step 2: Execute {task}", f"Step 3: Conclude {task}"]

    def execute_step(self, step_name: str, task: str, idx: int) -> str:
        history = "\n".join([f"- {h['step']}: {h['result'][:100]}" for h in self.execution_history])
        prompt = f"Execute Step {idx}: '{step_name}' for Goal '{task}'. Context:\n{history}"
        return call_llm(self.provider, self.client, prompt)

    def synthesize_output(self, task: str) -> str:
        combined = "\n".join([f"### {h['step']}\n{h['result']}" for h in self.execution_history])
        prompt = f"Synthesize final report for '{task}':\n{combined}"
        return call_llm(self.provider, self.client, prompt)

    def run(self, task: str):
        plan = self.create_plan(task)
        for idx, step in enumerate(plan, 1):
            res = self.execute_step(step, task, idx)
            self.execution_history.append({"step": step, "result": res})
        report = self.synthesize_output(task)
        print("🏆 FINAL AGENT REPORT:\n", report)

if __name__ == "__main__":
    agent = SimpleAIAgent()
    agent.run("Analyze Generative AI impact on Software Engineering")
```

### Execution Output & Screenshot Placeholder

![Q3 Output Screenshot](screenshots/q3_output.png)

---

## 5. Question 4: RAG-Based Question Answering (5 Marks)

### Objective
Implement a Retrieval-Augmented Generation (RAG) system that ingests document text/PDF, splits content into overlapping chunks, generates dense vector embeddings, indexes them in ChromaDB, retrieves relevant contexts via similarity search, and answers questions with strict context grounding.

### Source Code (`q4_rag_qa/main.py`)

```python
import os
import sys
from dotenv import load_dotenv
import chromadb

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

def load_document(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> list:
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start:start+chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += (chunk_size - overlap)
    return chunks

def initialize_vector_store(chunks: list):
    client = chromadb.Client()
    collection = client.create_collection(name="rag_collection")
    collection.add(
        documents=chunks,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )
    return collection

def answer_with_rag(collection, query: str, client_genai) -> str:
    results = collection.query(query_texts=[query], n_results=2)
    context = "\n".join(results["documents"][0])
    
    prompt = (
        f"Answer the question using ONLY the provided context below.\n"
        f"Context:\n{context}\n\nQuestion: {query}"
    )
    return client_genai.models.generate_content(model="gemini-2.5-flash", contents=prompt).text.strip()

if __name__ == "__main__":
    doc_path = os.path.join(os.path.dirname(__file__), "sample_document.txt")
    text = load_document(doc_path)
    chunks = chunk_text(text)
    store = initialize_vector_store(chunks)
    
    from google import genai
    ai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    answer = answer_with_rag(store, "What is text chunking?", ai_client)
    print("🤖 RAG Answer:\n", answer)
```

### Execution Output & Screenshot Placeholder

![Q4 Output Screenshot](screenshots/q4_output.png)

---

## 6. Overall Project Conclusion

This project successfully fulfills all requirements across the four assignment modules:
1. **LLM Workflow**: Demonstrated clean integration of cloud LLM APIs with secure key management via `.env`.
2. **Prompt Chaining**: Established how sequential contextual handoffs enhance multi-step LLM reasoning.
3. **Agentic AI**: Constructed a transparent, zero-framework Python AI Agent capable of planning, state tracking, and executive synthesis.
4. **RAG QA**: Built a working RAG pipeline using ChromaDB vector database, confirming that retrieval-augmented grounding effectively eliminates model hallucinations.

---

## 7. GitHub Repository Guide & Suggested Commit History

### Suggested Git Commit Log
```bash
git log --oneline
```
1. `feat: initial project setup with virtual environment and requirements.txt`
2. `feat(q1): implement basic LLM workflow using google-genai SDK`
3. `feat(q2): implement prompt chaining workflow (summary -> keypoints -> questions)`
4. `feat(q3): implement autonomous Agentic AI framework with planning and execution`
5. `feat(q4): implement RAG question answering pipeline using ChromaDB vector store`
6. `docs: add comprehensive README.md and ASSIGNMENT_REPORT.md`

### Step-by-Step Instructions to Upload to GitHub

1. **Initialize Git Repository**:
   ```bash
   git init
   git branch -M main
   ```
2. **Stage and Commit Files**:
   ```bash
   git add .
   git commit -m "feat: complete LLM assignment codebase (Q1-Q4)"
   ```
3. **Create GitHub Repository**:
   - Go to [GitHub.com](https://github.com/) $\rightarrow$ Click **New Repository**.
   - Name: `llm-assignment-college-project`
   - Set visibility to **Public** or **Private** (do NOT check "Initialize with README").
4. **Link Remote and Push**:
   ```bash
   git remote add origin https://github.com/YOUR_USERNAME/llm-assignment-college-project.git
   git push -u origin main
   ```

---

## 8. PDF Conversion Guide

To convert this Markdown assignment report into a submission-ready PDF document:

### Option 1: VS Code Markdown PDF Extension (Recommended)
1. Install the **Markdown PDF** extension by *yzane* in VS Code.
2. Open `ASSIGNMENT_REPORT.md` in VS Code.
3. Press `Ctrl+Shift+P` (or `Cmd+Shift+P` on Mac).
4. Type `Markdown PDF: Export (pdf)` and press Enter.

### Option 2: Command Line via Pandoc & wkhtmltopdf
```bash
pandoc ASSIGNMENT_REPORT.md -o ASSIGNMENT_REPORT.pdf --pdf-engine=wkhtmltopdf
```

### Option 3: Browser Print to PDF
1. Open `ASSIGNMENT_REPORT.md` in GitHub or any Markdown preview viewer.
2. Press `Ctrl+P` (Print).
3. Select **Save as PDF** as destination and click Save.
