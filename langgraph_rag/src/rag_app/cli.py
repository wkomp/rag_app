# src/rag_app/cli.py
import os
import argparse
import asyncio
from rag_app.graph import build_graph
from rag_app.ingest import load_and_split
from rag_app.vectorstore import build_vectorstore
from rag_app.config import CHROMA_DIR

# --- Environment setup ---
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("USER_AGENT", "langgraph_rag_cli/1.0")


async def main_async(question: str, rebuild: bool = False):
	# Optionally rebuild the vectorstore
	if rebuild:
		print("Rebuilding vectorstore...")
		docs = load_and_split()
		build_vectorstore(docs)
		print(f"Vectorstore rebuilt at: {CHROMA_DIR}")

	graph = build_graph()

	full_response = await graph.ainvoke({"question": question})

	print("\n--- Answer ---\n")
	print(full_response.get("answer", ""), end="", flush=True)

	print("\n\n--- Source Documents ---\n")
	source_docs = full_response.get("documents", [])
	if source_docs:
		for i, doc in enumerate(source_docs, start=1):
			src = doc.metadata.get("source", "unknown source")
			content_preview = doc.page_content[:300].replace("\n", " ")
			print(f"[{i}] {src}")
			print(f"    {content_preview}...\n")
	else:
		print("No source documents retrieved.")

	print("\n------------------------\n")
	return  # Ensure function ends with return


def main():
	parser = argparse.ArgumentParser(description="RAG CLI")
	parser.add_argument("--question", type=str, required=True, help="Question for RAG system")
	parser.add_argument("--rebuild", action="store_true", help="Rebuild vectorstore first")
	args = parser.parse_args()
	asyncio.run(main_async(args.question, rebuild=args.rebuild))


if __name__ == "__main__":
	main()