"""Download public Wikipedia articles (CC BY-SA 4.0) as plain text for JARVIS.

Run:  python fetch_corpus.py
Output: data/corpus/*.txt and data/corpus/SOURCES.txt
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

TITLES = [
    "Operating system", "Computer network", "Database", "Data structure",
    "Algorithm", "Compiler", "Computer memory", "Central processing unit",
    "Machine learning", "Neural network (machine learning)", "Logic gate",
    "Hamming code",
]
API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "JarvisCorpus/1.0 (https://github.com/VIVEKBENAL/Jarvis_Prototype)"}
# Reference-style sections add noise to triple extraction.
STOP = {"see also", "references", "notes", "further reading", "external links",
        "bibliography", "citations", "sources"}


def clean(text):
    kept = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("=="):
            if line.strip("= ").lower() in STOP:
                break
            continue
        if line:
            kept.append(line)
    return "\n".join(kept)


def fetch(title):
    query = urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": 1,
        "redirects": 1, "titles": title, "format": "json", "formatversion": 2,
    })
    request = urllib.request.Request(f"{API}?{query}", headers=HEADERS)
    with urllib.request.urlopen(request, timeout=30) as response:
        page = json.load(response)["query"]["pages"][0]
    text = clean(page.get("extract", ""))
    if not text:
        raise ValueError("no text returned")
    return page["title"], text


def main():
    out = Path("data/corpus")
    out.mkdir(parents=True, exist_ok=True)
    sources, failed = [], []
    for title in TITLES:
        try:
            real_title, text = fetch(title)
        except Exception as error:
            failed.append(title)
            print(f"FAILED  {title}: {error}")
        else:
            name = "".join(c if c.isalnum() else "_" for c in real_title).strip("_")
            (out / f"{name}.txt").write_text(text, encoding="utf-8")
            url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(real_title.replace(" ", "_"))
            sources.append(f"{real_title}: {url} (CC BY-SA 4.0)")
            print(f"OK      {real_title}: {len(text.split())} words")
        time.sleep(1)
    (out / "SOURCES.txt").write_text("\n".join(sources) + "\n", encoding="utf-8")
    print(f"Saved {len(sources)} of {len(TITLES)} articles to {out}")
    if failed:
        raise SystemExit("Some downloads failed. Run the script again.")


if __name__ == "__main__":
    main()
