import os

# Never use the persistent LLM cache in tests (fake models must not replay real answers).
os.environ["LLM_CACHE"] = "0"
