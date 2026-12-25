# Shiksha RAG



A retrieval-augmented question-answering backend for college-admissions information. It uses LangChain, FastAPI, ChromaDB, metadata-tagged document chunks, and hybrid retrieval to ground answers in institutional data.



## What it demonstrates



An ingestion and retrieval pipeline for structured institutional information. It retrieves relevant context for admissions questions, then evaluates retrieval changes against a test set that grew from 5 to 40 cases. Hybrid-retrieval tuning and adversarial checks target unsupported answers.



The project evaluation reached 100% retrieval accuracy on its 40-case test set after tuning. This result applies to that test set only; it is not a guarantee of accuracy on other questions or data.



## Stack



Python, FastAPI, LangChain, ChromaDB, and the OpenAI API.



## Repository map



The FastAPI application and health and question-answering endpoints are in api.py. Retrieval and answer logic are in rag_chain.py and hybrid_retriever.py. Data preparation and vector-store code are in build_documents.py, build_vectorstore.py, and rebuild_vectorstore.py. The evaluation workflow is in evaluate.py, and dependencies are pinned in requirements.txt.



## Run locally



Create and activate a Python virtual environment, then install dependencies with pip install -r requirements.txt. Set OPENAI_API_KEY in your environment. The API rebuilds its vector store on startup, so ensure the expected source data is available. Start the API with uvicorn api:app --reload. It exposes /health and accepts admissions questions at /ask. Do not commit API keys or private datasets.



## Related project



The user interface is in [Shiksha Chat](https://github.com/arnav20719/shiksha-chat), with a [live demo](https://shiksha-chat.vercel.app).
