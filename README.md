# Adaptive RAG with Multi-Source Synthesis & Hallucination Grading

An advanced, adaptive Retrieval-Augmented Generation (RAG) agent built with **LangGraph**, **LangChain**, and **Gemini 2.5 Flash**. This system dynamically routes user questions based on semantic vector database proximity thresholds, evaluates generations for hallucinations, cross-references secondary answers via web search when necessary, and synthesizes mixed data sources into a final cohesive output.

---

## Architecture Overview

The agent is designed as a stateful graph that implements control loops for information verification:


```

```
           [ User Input ]
                  │
                  ▼
           ┌─────────────┐
           │  Retrieve   │
           └──────┬──────┘
                  │
         ┌────────┴────────┐
         ▼ < Threshold     ▼ >= Threshold
     ┌───────┐         ┌───────┐
     │  RAG  │         │  Web  │
     └───┬───┘         └───┬───┘
         │                 │
         ▼                 ▼
 ┌───────────────┐ ┌───────────────┐
 │ Hallucination │ │  Web Grader   │
 │    Grader     │ └───────┬───────
 └───────┬───────┘         │
         │                 ├───────────────┐
   Yes   │   No            ▼ Useful=Yes    ▼ Useful=No
┌────────┴────────┐   ┌───────────────┐ ┌───────────────┐
│  Finalize RAG   │   │  Synthesize   │ │   Fallback    │
└────────┬────────┘   └───────┬───────┘ └───────┬───────┘
         │                    │                 │
         ▼                    ▼                 ▼
      [ END ]              [ END ]           [ END ]

```

```

1. **Retrieve**: Queries a local FAISS vector index using `all-MiniLM-L6-v2` embeddings. 
2. **Route (Proximity)**: If the vector distance score is below `1.0`, the system routes to the local knowledge base. Otherwise, it defaults directly to Web Search.
3. **Hallucination Grader**: If local retrieval is used, a structured output checker validates whether the LLM's generated response is fully supported by the document source. If it fails, it falls back to Web Search.
4. **Web Grader & Synthesizer**: Web results are verified for utility. Relevant data is combined with any partial local RAG answers using a synthesis engine to form a complete response. If web data is unhelpful, a clean structured JSON fallback is produced.

---

## 🛠️ Tech Stack

* **Orchestration:** LangGraph (StateGraph)
* **LLM Engine:** ChatGoogleGenerativeAI (`gemini-2.5-flash`)
* **Vector Database:** FAISS
* **Embeddings:** HuggingFaceEmbeddings (`sentence-transformers/all-MiniLM-L6-v2`)
* **Web Search:** DuckDuckGo Search API
* **Structured Output & Validation:** Pydantic v2

---

## Getting Started

### Prerequisites

Ensure you have Python 3.10+ installed on your system.

### Installation

1. Clone the repository:
   
   
2. Install the required dependencies:
```bash
pip install langgraph langchain-core langchain-google-genai langchain-community langchain-text-splitters faiss-cpu sentence-transformers pydantic

```


3. Configure your API credentials as environment variables:
```bash
export GOOGLE_API_KEY="your-gemini-api-key"

```


4. Place your internal source text data file (e.g., `84.txt.utf-8`) into the root directory of the project.


---

## State Configuration

The system manages conversational context explicitly using an isolated graph state schema:

| State Key | Type | Description |
| --- | --- | --- |
| `messages` | `list[BaseMessage]` | Complete append-only message sequence tracking history. |
| `retrieved_docs` | `list[str]` | Local context document text chunks parsed during the retrieval stage. |
| `retrieval_score` | `float` | The lowest float distance value calculated during similarity search. |
| `hallucination_score` | `str` | Binary check result (`yes` / `no`) validating document fidelity. |
| `web_search_useful` | `str` | Binary metric grading web page snippet context applicability. |
| `rag_answer` | `str` | Temporary storage for raw generated internal candidate text answers. |

