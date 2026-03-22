from pathlib import Path
import json

def load_rag_dataset(split="train"):
    """
    Loads local JSON files from open_ragbench and returns a list of texts (by sections)
    """
    # Path to local corpus (outside current project, at /home/mher/rag-project level)
    corpus_dir = Path(__file__).resolve().parents[3] / "open_ragbench" / "pdf" / "arxiv" / "corpus"
    print(f"Loading RAG dataset from {corpus_dir} (split={split})...")
    all_docs = []

    for json_file in corpus_dir.glob("*.json"):
        print(f"Loading {json_file}...")
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                # Assume each file contains a single object with "sections"
                text = ""
                for section in data.get("sections", []):
                    print(f"Processing section: {section.get('title', 'no title')}")
                    text += section.get("text", "") + "\n"
                if text.strip():
                    all_docs.append(text)
                else:
                    print(f"Warning: No text in {json_file}")
        except Exception as e:
            print(f"Error loading {json_file}: {e}")
            continue
    return all_docs