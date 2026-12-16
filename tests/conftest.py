import os

# Tests inject fake LLMs whose scripted answers include the router's JSON decision,
# so they must not depend on the ROUTER / LLM_CACHE settings of the machine running them.
os.environ["LLM_CACHE"] = "0"   # fake models must never replay real cached answers
os.environ["ROUTER"] = "llm"
