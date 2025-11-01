# GenAI Customer Support Assistant

This project includes a medium-sized realistic FAQ dataset and a RAG pipeline.

Run:
1. pip install -r requirements.txt
2. python src/indexer.py --data data/sample_faqs.json
3. uvicorn src.api:app --reload --port 8000
4. streamlit run src/app_streamlit.py

Add your OpenAI key in config/keys.py or set OPENAI_API_KEY env var.
