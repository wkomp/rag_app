# src/rag_app/main.py
from rag_app.graph import build_graph

def run():
    app = build_graph()
    result = app.invoke(
        {
            "question": "What is reward hacking?",
            "context": [],
            "answer": "",
        }
    )
    print("\nANSWER:\n")
    print(result["answer"])

if __name__ == "__main__":
    run()