<div align="center">

# 🧭 Corrective RAG (CRAG)

### Retrieve thoughtfully. Correct what you find. Ground answers in better evidence.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-enabled-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-workflows-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/langgraph)
[![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![RAG](https://img.shields.io/badge/AI-RAG-8A2BE2)](#-project-overview)
[![License](https://img.shields.io/badge/License-see%20LICENSE-blue.svg)](LICENSE)

![Animated Corrective RAG banner](https://capsule-render.vercel.app/api?type=waving&color=0:172554,50:2563EB,100:7C3AED&height=180&section=header&text=Retrieve%20%E2%86%92%20Evaluate%20%E2%86%92%20Correct&fontSize=28&fontColor=FFFFFF&animation=fadeIn)

</div>

## 🌈 🧠 Project Overview

Retrieval-Augmented Generation (RAG) grounds a language model's response in retrieved documents. A basic RAG pipeline, however, often assumes its top search results are relevant and sufficient. Poor, incomplete, or misleading retrieval can therefore lead to unsupported answers and hallucinations.

**Corrective RAG (CRAG)** adds evaluation and corrective actions to that retrieval loop. This repository builds the idea incrementally in six Jupyter notebooks: starting with a standard RAG baseline, then refining evidence, assessing retrieval quality, and selectively using query rewriting and web search. The goal is to make the evidence supplied to generation more useful—not to guarantee that every answer is correct.

## 🏗️ System Architecture

The evaluator classifies retrieved evidence as **Correct**, **Incorrect**, or **Ambiguous**. Correct evidence is refined, incorrect evidence triggers a rewritten-query web search, and ambiguous evidence combines both sources. Every branch converges on a final knowledge-stripping/refinement step before generation.

```mermaid
flowchart TD
	A[👤 User Query] --> B[🔎 Vector DB Retrieval]
	B --> C[🧪 Retrieval Evaluator]
	C -->|Correct| D[🧹 Refine Internal Documents]
	C -->|Incorrect| E[✍️ Rewrite Query]
	E --> F[🌐 External Web Search]
	C -->|Ambiguous| G[🧹 Refine Internal Documents]
	C -->|Ambiguous| H[✍️ Rewrite Query]
	H --> I[🌐 External Web Search]
	D --> J[🧩 Combine Evidence]
	F --> J
	G --> J
	I --> J
	J --> K[🪶 Final Knowledge Strip]
	K --> L[🤖 LLM Generation]
	L --> M[💬 Grounded Response]
```

## 🎨 ⚙️ Core Techniques

- 🧪 **Retrieval evaluator:** Grades retrieved documents as correct, incorrect, or ambiguous relative to the query. Its assessment determines whether internal evidence can be used alone or needs supplementation.
- 🧹 **Knowledge refinement (decompose, then recompose):** Breaks retrieved material into useful information units, removes irrelevant strips/noise, and recomposes a cleaner context for generation. This reduces distraction but depends on the quality of the extraction/refinement step.
- ✍️ **Query rewriting:** Rephrases the user's question to better express search intent and improve web-search results when the original query is poorly suited to search.
- 🌐 **Dynamic web-search fallback:** Invokes an external search provider (for example, Tavily or Google, depending on notebook configuration) when internal knowledge is insufficient or graded incorrect. Ambiguous retrieval can use both refined internal evidence and web results.

## 🌟 ⚖️ CRAG vs. Simple RAG

| Dimension | 📄 Simple RAG | 🧭 Corrective RAG |
|---|---|---|
| 🎯 Accuracy | Depends heavily on initial retrieval quality. | Can improve evidence quality by evaluating and correcting weak retrieval. |
| 🌀 Hallucination risk | Irrelevant or incomplete context may be passed directly to the model. | Refinement and fallback can reduce unsupported-context risk; they do not eliminate hallucinations. |
| 🛟 Fallback | Typically no explicit recovery path when retrieval fails. | Can rewrite the query and search external sources when warranted. |
| 🌍 External knowledge | Usually limited to the indexed corpus. | Can supplement internal knowledge with web results, subject to configuration and source quality. |
| 🔄 Adaptability | A fixed retrieve-then-generate path. | Branches based on an evaluator's assessment of retrieved evidence. |
| ⏱️ Operational cost | Fewer steps and generally lower latency/cost. | Additional grading, refinement, rewriting, and possibly web-search calls. |

## 🧩 Project Complexities & Trade-offs

- ⏱️ **Latency grows with the workflow:** Retrieval evaluation and refinement add model steps; query rewriting and web search add network round trips. Ambiguous retrieval can use both internal and external evidence, making that path longer than baseline RAG.
- 🧠 **Evidence quality is hard to judge:** The evaluator must distinguish relevant, irrelevant, and uncertain material. Poor prompts or calibration can reject useful evidence or pass weak evidence through.
- 🧹 **Refinement may lose context:** Decomposing and stripping text can remove noise, but extraction mistakes may also discard qualifications or details needed for a faithful answer.
- 🌐 **External results vary:** Search can return stale, contradictory, irrelevant, or low-quality pages. Web evidence needs scrutiny and should not automatically override the local corpus.
- 🔀 **Branching increases implementation complexity:** Correct, incorrect, and ambiguous outcomes must converge on appropriate evidence and generation. Empty retrievals, malformed state, and failed searches need handling.
- 💳 **Resource use increases:** Grading and refinement require additional model calls and tokens; web search may have separate usage limits or fees.
- 🔐 **Runtime dependencies affect reliability:** Credentials, network access, rate limits, and provider changes can interrupt notebook execution.
- 🧭 **No correctness guarantee:** Answer quality still depends on source quality, evaluator behavior, and the generation model.

## 🗂️ Repository Structure & Notebook Walkthrough

```text
📦 Corrective-RAG/
├── 📓 1_basic_rag.ipynb                 # Standard RAG baseline
├── 📓 2_retrieval_refinement.ipynb      # Refine retrieved knowledge and strip noise
├── 📓 3_retrieval_evaluator.ipynb        # Grade evidence: Correct / Incorrect / Ambiguous
├── 📓 4_web_search_refinement.ipynb      # Use web search when internal evidence is weak
├── 📓 5_query_rewrite.ipynb              # Rewrite queries for better search results
├── 📓 6_ambiguous.ipynb                  # Combine internal and external evidence
├── 📁 documents/                         # Source knowledge base
├── 📄 requirements.txt                   # Python dependencies
├── 📄 LICENSE                            # Project license
└── 📄 Readme.md                           # Project guide
```

### 📓 Notebook sequence

1. 🧱 **`1_basic_rag.ipynb`** — Establishes a standard retrieve-and-generate baseline.
2. 🧹 **`2_retrieval_refinement.ipynb`** — Refines retrieved documents by removing irrelevant strips and noise.
3. 🧪 **`3_retrieval_evaluator.ipynb`** — Adds lightweight Correct / Incorrect / Ambiguous retrieval grading.
4. 🌐 **`4_web_search_refinement.ipynb`** — Uses external search when internal knowledge is insufficient or incorrect.
5. ✍️ **`5_query_rewrite.ipynb`** — Rewrites questions to improve search-engine performance.
6. 🔀 **`6_ambiguous.ipynb`** — Handles ambiguous retrieval by combining refined internal knowledge with web results.

## 🚀 Installation & Setup

### 1. 📥 Clone the repository

Replace the example repository URL with the URL for your fork or project repository.

```bash
git clone https://github.com/<YOUR-USERNAME>/Corrective-RAG.git
cd Corrective-RAG
```

### 2. 🐍 Create and activate a virtual environment

```bash
python -m venv myenv
```

```bash
# macOS / Linux
source myenv/bin/activate

# Windows PowerShell
myenv\Scripts\Activate.ps1
```

### 3. 📦 Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. 📒 Launch Jupyter

```bash
jupyter notebook
```

Open the notebooks in order, beginning with `1_basic_rag.ipynb`. Confirm that `documents/` contains the expected source files. Notebooks that use hosted model or search services require the relevant credentials in your environment.

## 🛡️ Responsible Use

- 🔍 Review retrieved sources and generated responses, especially when web search is enabled.
- 🔒 Never expose API keys or sensitive documents in notebooks committed to the repository.
- 📚 Follow the licenses and usage terms of the source documents, model providers, and search services you use.

## 📄 License

This project is distributed under the terms described in [`LICENSE`](LICENSE).
