import os
import sys

# Remove Spark contamination
SPARK_MARKERS = ("apache-spark", "py4j")
sys.path = [
p for p in sys.path
if not any(m in p.lower() for m in SPARK_MARKERS)
]

# Set USER_AGENT once
os.environ.setdefault(
"USER_AGENT",
"langgraph-rag/0.1 (local-dev)"
)