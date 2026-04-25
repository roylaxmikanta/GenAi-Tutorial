<div align="center">

# 🤖 GenAI Tutorial — Complete LangChain & GenAI Mastery

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3%2B-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white)](https://python.langchain.com/)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4-412991?style=for-the-badge&logo=openai&logoColor=white)](https://openai.com/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FF9A00?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLMs-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](./LICENSE)

> **A comprehensive, hands-on repository covering the complete Generative AI development stack** — from foundational LLM concepts to production-ready AI Agents, built with LangChain, OpenAI, HuggingFace, and Ollama.

[📚 Explore Modules](#-curriculum-overview) • [🚀 Quick Start](#-quick-start) • [🗺️ Learning Roadmap](#-genai-learning-roadmap) • [🏗️ Architecture](#-rag-pipeline-architecture)

</div>

---

## 🌟 What You'll Learn

```
┌─────────────────────────────────────────────────────────────────┐
│                    GENERATIVE AI STACK                          │
├──────────────────────┬──────────────────────────────────────────┤
│  🧠 FOUNDATION        │  LLMs • Chat Models • Embeddings         │
│  🔧 CORE FRAMEWORK   │  LangChain • Runnables • LCEL            │
│  💬 PROMPT CRAFT     │  Templates • Few-Shot • Memory           │
│  📤 OUTPUT CONTROL   │  Parsers • Structured Output             │
│  🔗 CHAINS           │  Sequential • Parallel • Conditional     │
│  📄 DATA INGESTION   │  Document Loaders • Text Splitters        │
│  🗄️  KNOWLEDGE STORE │  Vector Stores • ChromaDB                │
│  🔍 RETRIEVAL        │  Retrievers • RAG Pipelines              │
│  🤖 AGENTS           │  Tool Calling • AI Agents                │
└──────────────────────┴──────────────────────────────────────────┘
```

---

## 🗺️ GenAI Learning Roadmap

```
BEGINNER ──────────────────────────────────────────────► ADVANCED
    │                                                         │
    ▼                                                         ▼

[1] What is GenAI?          [5] LangChain Models       [14] Vector Stores
    └── LLMs vs Chat            ├── LLMs                     └── ChromaDB
    └── Tokens & Context        ├── Chat Models
    └── Prompt Engineering      └── Embeddings           [15-16] Retrievers
                                                              ├── Basic
[2] Transformer Architecture [6] Prompts                     ├── MMR
    └── Attention Mechanism    ├── PromptTemplate             └── Contextual
    └── Encoder-Decoder        ├── ChatPromptTemplate
    └── Self-Attention         ├── FewShot Prompts       [20] AI Agents
                               └── Memory/History             ├── Tool Calling
[3] Model Providers                                           ├── ReAct Loop
    ├── OpenAI (GPT-4o)    [7] Structured Output              └── Multi-Agent
    ├── Anthropic Claude       ├── Pydantic
    ├── Google Gemini          ├── TypedDict             [∞] Production
    ├── HuggingFace            └── JSON Schema               ├── LangSmith
    └── Ollama (Local)                                        ├── Monitoring
                           [8] Output Parsers                 └── Deployment
[4] Ollama Deep Dive           ├── StrOutputParser
    ├── Local Models           ├── JsonOutputParser
    ├── Custom Modelfile       ├── PydanticOutputParser
    └── REST API               └── StructuredOutputParser

                          [9] Chains
                              ├── SimpleChain
                              ├── SequentialChain
                              ├── ParallelChain
                              └── ConditionalChain

                         [10-11] Runnables (LCEL)
                              ├── RunnableLambda
                              ├── RunnableParallel
                              └── RunnablePassthrough

                         [12] Document Loaders
                              ├── PDF • Text • CSV
                              └── Web / Directory

                         [13] Text Splitters
                              ├── Length-Based
                              ├── Structure-Based
                              ├── Markdown-Based
                              └── Semantic-Based
```

---

## 🏗️ RAG Pipeline Architecture

```
                        ┌──────────────────────────────────────┐
                        │         RAG PIPELINE FLOW            │
                        └──────────────────────────────────────┘

  RAW DATA                INDEXING PHASE               RETRIEVAL PHASE
  ─────────               ──────────────               ───────────────
  
  📄 PDF          ──►  [Document Loader]  ──►  Chunks  ──►  [Vector Store]
  📝 Text         ──►  [Text Splitter  ]  ──►  Chunks  ──►  [ChromaDB    ]
  🌐 Web          ──►  [Web Loader     ]  ──►  Chunks  ──►  [FAISS       ]
  📊 CSV          ──►  [CSV Loader     ]  ──►  Chunks  ──►  [Pinecone    ]
                             │                                    │
                             ▼                                    ▼
                      [Embedding Model]               [Similarity Search]
                      ├── OpenAI Ada                  ├── MMR Retrieval
                      ├── HF Sentence-Trans           └── Contextual Comp.
                      └── Ollama Embeddings
                                                             │
                                                             ▼
  USER QUERY  ──►  [Embed Query]  ──►  [Retriever]  ──►  [LLM Chain]  ──►  ANSWER
                                                             │
                                                    [Relevant Context]
                                                    [from Vector Store]
```

---

## 📦 Curriculum Overview

### 📁 Module 5 — LangChain Models
> *Foundation: Working with different AI model types*

| Sub-Module | Files | Concepts |
|---|---|---|
| `1.LLMs/` | `1_llm_demo.py` | Basic LLM invocation, text completion |
| `2.ChartModels/` | `1_openai.py` `2_anthropic.py` `3_google.py` `4_hf_api.py` `5_hf_local.py` | Multi-provider chat model integration |
| `3.EmbeddedModels/` | `1_query.py` `2_docs.py` `3_hf_local.py` `4_similarity.py` | Text → Vector embeddings & cosine similarity |

```
MODEL TYPES AT A GLANCE
─────────────────────────────────────────────────────────────
  LLM (text-in → text-out)     │  ChatModel (messages → message)
  ──────────────────────────── │  ──────────────────────────────
  • Best for: completion tasks  │  • Best for: conversations
  • Examples: GPT-3, Llama     │  • Examples: GPT-4o, Claude 3
                                │
  Embedding Model (text → vec)
  ─────────────────────────────
  • Converts text to numbers (768–3072 dimensions)
  • Used for semantic search, similarity
  • Examples: text-embedding-ada-002, all-MiniLM
```

---

### 📁 Module 6 — LangChain Prompts
> *The art and science of talking to AI*

| File | What It Demonstrates |
|---|---|
| `prompt_template.py` | Basic `PromptTemplate` with variables |
| `chat_prompt_template.py` | `ChatPromptTemplate` with system/human/ai roles |
| `message_placeholder.py` | Dynamic message injection with `MessagesPlaceholder` |
| `messages.py` | HumanMessage, AIMessage, SystemMessage types |
| `chatbot.py` | Full stateful chatbot with memory |
| `prompt_ui.py` | Streamlit UI for prompt experimentation |
| `temperature.py` | Controlling creativity via temperature |
| `prompt_generator.py` | Dynamic prompt generation |
| `template.json` | JSON-based prompt storage & loading |

```
PROMPT TEMPLATE ANATOMY
───────────────────────────────────────────────
  SystemMessage  →  "You are a helpful assistant..."
  HumanMessage   →  "Translate {text} to {language}"
  AIMessage      →  [Model Response]
  MessagesPlaceholder → {chat_history}  (memory injection)
───────────────────────────────────────────────
```

---

### 📁 Module 7 — Structured Output
> *Getting reliable, typed data back from LLMs*

| File | Schema Type | Use Case |
|---|---|---|
| `pydantic_demo.py` | `Pydantic BaseModel` | Type-safe output with validation |
| `typeddict_demo.py` | `TypedDict` | Lightweight dict-based schema |
| `with_structured_output_json.py` | `JSON Schema` | Raw JSON schema definition |
| `with_structured_output_typeddict.py` | `TypedDict` | `.with_structured_output()` pattern |
| `#with_structured_output_pydantic.py` | `Pydantic` | Full Pydantic extraction pipeline |

```
OUTPUT RELIABILITY SPECTRUM
────────────────────────────────────────────────────────
  Raw String  ◄──────────────────────────────►  Pydantic
  (no schema)    JSON Schema    TypedDict      (validated)
      ↓               ↓             ↓               ↓
  Unpredictable   Flexible    Lightweight    Type-Safe +
                                            Auto-Validated
```

---

### 📁 Module 8 — Output Parsers
> *Post-processing and transforming model output*

| File | Parser | Output Type |
|---|---|---|
| `stroutputparser.py` | `StrOutputParser` | Clean string |
| `stroutputparser1.py` | `StrOutputParser` (chained) | Streamed string |
| `jsonoutputparser.py` | `JsonOutputParser` | Python dict |
| `pydanticoutputparser.py` | `PydanticOutputParser` | Validated object |
| `structuredoutputparser.py` | `StructuredOutputParser` | Multi-field schema |

---

### 📁 Module 9 — LangChain Chains
> *Composing multi-step AI workflows*

```
CHAIN PATTERNS
═══════════════════════════════════════════════════════════

  SEQUENTIAL CHAIN             PARALLEL CHAIN
  ────────────────             ──────────────
  Input                        Input
    │                           ├──► [Chain A] ──┐
    ▼                           ├──► [Chain B] ──┼──► [Merge] ──► Output
  [Prompt]                      └──► [Chain C] ──┘
    │
    ▼                        CONDITIONAL CHAIN
  [LLM]                      ─────────────────
    │                        Input ──► [Router]
    ▼                                    │
  [Parser]                         ┌────┴────┐
    │                              ▼         ▼
    ▼                           [Chain A] [Chain B]
  Output                        (if X)    (if Y)
```

| File | Pattern |
|---|---|
| `simple_chain.py` | Basic LLM Chain (prompt → LLM → parser) |
| `sequential_chain.py` | Output of one chain feeds next |
| `parallel_chain.py` | Multiple chains run simultaneously |
| `conditional_chain.py` | Dynamic routing based on content |

---

### 📁 Module 10-11 — Runnables (LCEL)
> *LangChain Expression Language — the modern way to compose AI pipelines*

```
LCEL COMPOSITION OPERATORS
─────────────────────────────────────────────────────────────
  pipe operator  →  prompt | llm | parser
                     A     | B  | C
                     └─────┴────┘
                       Sequential

  RunnableParallel  →  { "key1": chain_a, "key2": chain_b }
                         Both run simultaneously → merged dict

  RunnablePassthrough → Passes input through unchanged (for RAG)

  RunnableLambda → Wraps any Python function as a Runnable
```

| Sub-folder | Contents |
|---|---|
| `Runnables1/` | `simple_llm.py`, `llmchain.py`, `pdf_reader.py`, `retrievalQAchain.py` |
| `Runnables2/` | Advanced runnable compositions & colab notebook |

---

### 📁 Module 12 — Document Loaders
> *Ingesting data from any source*

```
SUPPORTED DATA SOURCES
──────────────────────────────────────────────────────────
  📄 PDF Files      →  pdf_loader.py       (PyPDFLoader)
  📝 Text Files     →  text_loader.py      (TextLoader)
  📊 CSV Files      →  csv_loader.py       (CSVLoader)
  📁 Directories    →  directory_loader.py (DirectoryLoader)
  🌐 Web Pages      →  wabbase_loader.py   (WebBaseLoader)
──────────────────────────────────────────────────────────
  Sample Data: cricket.txt, Social_Network_Ads.csv, dl-curriculum.pdf
```

---

### 📁 Module 13 — Text Splitters
> *Chunking documents intelligently for vector storage*

| File | Strategy | Best For |
|---|---|---|
| `length_based.py` | Fixed character/token count | General purpose |
| `text_structure_based.py` | Split on `\n\n`, `\n`, ` ` | Natural paragraphs |
| `markdown_splitting.py` | Split on `#`, `##`, `###` headings | Markdown docs |
| `python_code_splitting.py` | Split on functions/classes | Source code |
| `semantic_meaning_based.py` | Embedding similarity | Best semantic chunks |

```
CHUNKING STRATEGY COMPARISON
──────────────────────────────────────────────────────────────
  Method           │ Speed  │ Quality │ Preserves Context
  ─────────────────┼────────┼─────────┼──────────────────
  Length-Based     │ ★★★★★  │  ★★☆    │ ★★☆
  Structure-Based  │ ★★★★☆  │  ★★★    │ ★★★
  Markdown         │ ★★★★☆  │  ★★★★   │ ★★★★
  Code-Based       │ ★★★★☆  │  ★★★★   │ ★★★★★
  Semantic         │ ★★☆☆☆  │  ★★★★★  │ ★★★★★
──────────────────────────────────────────────────────────────
```

---

### 📁 Module 14 — Vector Stores
> *Storing and searching document embeddings at scale*

| Technology | File | Description |
|---|---|---|
| ChromaDB | `langchain-chroma.ipynb` | Local persistent vector DB with LangChain |

```
HOW VECTOR SEARCH WORKS
────────────────────────────────────────────────────────────
  Document: "Python is a programming language"
      │
      ▼  Embedding Model
  Vector: [0.12, -0.45, 0.78, 0.33, ...]  (1536 dimensions)
      │
      ▼  Store in ChromaDB / FAISS / Pinecone
  Database: { id: "doc1", vector: [...], metadata: {...} }

  At Query Time:
  Query: "What language to use?"
      │
      ▼  Same Embedding Model
  Query Vector: [0.15, -0.41, 0.80, 0.31, ...]
      │
      ▼  Cosine Similarity Search
  Top-K Results: [doc1 (0.95), doc3 (0.87), doc7 (0.82)]
────────────────────────────────────────────────────────────
```

---

### 📁 Module 15-16 — Retrievers
> *Smart strategies to fetch the most relevant context*

| File | Description |
|---|---|
| `langchain-retrievers.ipynb` | Basic, MMR, Contextual Compression, Multi-Query retrievers |

```
RETRIEVER TYPES
──────────────────────────────────────────────────────────────────
  Basic Similarity     → Top-K most similar documents
  MMR (Maximal         → Balances relevance + diversity
       Marginal Relevance)    (avoids redundant chunks)
  Contextual Compress  → LLM filters irrelevant parts of chunks
  Multi-Query          → Generates multiple query variants
                         to improve recall
──────────────────────────────────────────────────────────────────
```

---

### 📁 Module 20 — Building AI Agents
> *Autonomous AI that uses tools to solve complex tasks*

```
AI AGENT ARCHITECTURE (ReAct Loop)
────────────────────────────────────────────────────────────────────
  User Task
      │
      ▼
  ┌─────────────────────────────────────────────┐
  │                  AGENT LOOP                 │
  │                                             │
  │   [LLM Reasoning] ──► "I need to search"   │
  │         │                                   │
  │         ▼                                   │
  │   [Tool Selection] ──► search_tool(query)   │
  │         │                                   │
  │         ▼                                   │
  │   [Tool Execution] ──► returns result       │
  │         │                                   │
  │         ▼                                   │
  │   [Observe Result] ──► "Now I know..."      │
  │         │                                   │
  │         └──► Repeat until task complete     │
  └─────────────────────────────────────────────┘
      │
      ▼
  Final Answer
────────────────────────────────────────────────────────────────────
  Tools: Web Search │ Calculator │ Python REPL │ Custom APIs
```

---

### 🎯 Bonus — Ollama Deep Dive (Local LLMs)
> *Run powerful LLMs 100% locally — no API keys needed*

| File | Description |
|---|---|
| `Ollama.ipynb` | Core Ollama usage — pull, run, chat |
| `Ollama using Rest API.ipynb` | HTTP REST API calls to local models |
| `Ollama Using LangChain.ipynb` | Integrating Ollama with LangChain |
| `Ollama Cloud.ipynb` | Running Ollama models via cloud |
| `Tool Calling.ipynb` | Function/tool calling with local LLMs |
| `Modelfile.txt` | Custom model creation with Modelfile |

```
OLLAMA vs API PROVIDERS
──────────────────────────────────────────────────────────
  Feature          │ Ollama (Local)  │ OpenAI / Anthropic
  ─────────────────┼─────────────────┼───────────────────
  Cost             │  FREE ✅        │  Pay per token 💸
  Privacy          │  100% Local ✅  │  Data sent online
  Speed            │  Hardware-dep.  │  Fast (cloud)
  Models Available │  100+ (Llama,   │  GPT-4o, Claude
                   │  Mistral, Gemma)│  Gemini, etc.
  Internet Needed  │  No ✅          │  Yes
──────────────────────────────────────────────────────────
```

---

## 🚀 Quick Start

### Prerequisites

```bash
# Python 3.10 or higher
python --version

# Install core dependencies
pip install langchain langchain-openai langchain-community
pip install langchain-huggingface chromadb
pip install python-dotenv streamlit
```

### Environment Setup

Create a `.env` file in any module folder:

```env
OPENAI_API_KEY=your_openai_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here
GOOGLE_API_KEY=your_google_key_here
HUGGINGFACEHUB_API_TOKEN=your_hf_token_here
```

### Run Your First Chain

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Build a chain using LCEL (pipe operator)
llm    = ChatOpenAI(model="gpt-4o-mini")
prompt = ChatPromptTemplate.from_template("Explain {topic} in simple terms.")
parser = StrOutputParser()

chain = prompt | llm | parser

# Invoke
result = chain.invoke({"topic": "vector embeddings"})
print(result)
```

### Run Locally with Ollama (Free!)

```bash
# 1. Install Ollama from https://ollama.ai
# 2. Pull a model
ollama pull llama3.2

# 3. Use in Python
from langchain_community.llms import Ollama
llm = Ollama(model="llama3.2")
print(llm.invoke("What is RAG?"))
```

---

## 🛠️ Tech Stack

```
┌────────────────────────────────────────────────────────────┐
│                      TECHNOLOGY STACK                      │
├─────────────────────────┬──────────────────────────────────┤
│ Framework               │ LangChain 0.3+                   │
│ LLM Providers           │ OpenAI • Anthropic • Google      │
│                         │ HuggingFace • Ollama             │
│ Vector Databases        │ ChromaDB • FAISS                 │
│ Embedding Models        │ OpenAI Ada • all-MiniLM-L6-v2   │
│ UI Framework            │ Streamlit                        │
│ Notebook Environment    │ Jupyter • Google Colab           │
│ Output Validation       │ Pydantic v2                      │
│ Environment Management  │ python-dotenv                    │
└─────────────────────────┴──────────────────────────────────┘
```

---

## 📂 Repository Structure

```
GenAi-Tutorial/
│
├── 📁 5.LangChain_Model/          # LLMs, Chat Models, Embeddings
│   ├── 1.LLMs/
│   ├── 2.ChartModels/             # OpenAI, Anthropic, Google, HF
│   └── 3.EmbeddedModels/          # Embeddings & similarity
│
├── 📁 6.LangChain_Prompts/        # Prompt templates & chatbots
├── 📁 7.LangChain_Structured_Output/  # Pydantic, TypedDict, JSON
├── 📁 8.LangChain_Parsers/        # Output parsers
├── 📁 9.LangChain_Chains/         # Sequential, Parallel, Conditional
├── 📁 10-11.LangChain_Runnables/  # LCEL & Runnable primitives
│   ├── Runnables1/
│   └── Runnables2/
│
├── 📁 12.Document_Loader/         # PDF, Text, CSV, Web loaders
├── 📁 13.LangChain_Text Splitters/ # All chunking strategies
├── 📁 14.LangChain_Vector_Stores/ # ChromaDB integration
├── 📁 15-16.LangChain_Retrievers/ # Retriever patterns
├── 📁 20.Building_AI_Agent/       # ReAct agents with tools
│
├── 📄 GenAI Development Roadmap (2026).pdf
├── 📄 GenAi_LangChain #campusX.pdf
└── 📄 README.md
```

---

## 📈 Skill Progression Path

```
Week 1-2: Foundation
  └── [5] Models → [6] Prompts → [7] Structured Output → [8] Parsers

Week 3-4: Composition
  └── [9] Chains → [10-11] Runnables (LCEL)

Week 5-6: RAG Pipeline
  └── [12] Loaders → [13] Splitters → [14] Vector Stores → [15-16] Retrievers

Week 7-8: Agents & Production
  └── [20] AI Agents → Ollama (Local) → Deploy & Monitor
```

---

## 🤝 Contributing

Contributions are welcome! If you find a bug or want to add a new module:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/new-module`
3. Commit your changes: `git commit -m 'Add: new module on X'`
4. Push to the branch: `git push origin feature/new-module`
5. Open a Pull Request

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](./LICENSE) file for details.

---

<div align="center">

### ⭐ Star this repo if it helped you on your GenAI journey!

**Built with ❤️ for the AI community**

[![GitHub stars](https://img.shields.io/github/stars/roylaxmikanta/GenAi-Tutorial?style=social)](https://github.com/roylaxmikanta/GenAi-Tutorial)

</div>
