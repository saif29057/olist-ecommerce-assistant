PY ?= python

.PHONY: install data db setup test app mcp eval eval-llm

install:        ## Install dependencies
	$(PY) -m pip install -r requirements.txt

data:           ## Download the Olist CSV files into data/raw
	$(PY) scripts/download_data.py

db:             ## Build the SQLite database data/olist.db
	PYTHONPATH=src $(PY) -m olist_assistant.db.loader

setup: install data db  ## Everything needed before running the app
	$(PY) scripts/train_router.py

test:           ## Unit + integration tests (no API key needed)
	$(PY) -m pytest -q

app:            ## Launch the Streamlit UI
	streamlit run app/streamlit_app.py

mcp:            ## Launch the MCP server (stdio)
	PYTHONPATH=src $(PY) -m olist_assistant.mcp_server

eval:           ## Benchmarks that need no LLM (retrieval, routers)
	$(PY) eval/run_retrieval_eval.py
	$(PY) eval/run_router_eval.py --routers keyword classifier

eval-llm:       ## Benchmarks that call the LLM (needs GROQ_API_KEY)
	$(PY) eval/run_router_eval.py --routers keyword classifier llm
	$(PY) eval/run_sql_eval.py
	$(PY) eval/run_answer_eval.py --sleep 2
