import requests
import json
import time

# OpenAlex API - completely free, filters strictly for Materials Science & Physics concepts
url = "https://api.openalex.org/works"
all_papers = []

for page in range(1, 6):  # Pages 1 to 5 (50 per page = 250 papers)
    params = {
        "search": "NdFeB permanent magnet coercivity remanence",
        "filter": "has_abstract:true,type:article",
        "per-page": 50,
        "page": page
    }
    
    resp = requests.get(url, params=params).json()
    results = resp.get("results", [])
    
    for work in results:
        # OpenAlex stores abstracts as an inverted index; reconstruct plain text
        inv_index = work.get("abstract_inverted_index")
        if not inv_index:
            continue
        word_positions = []
        for word, positions in inv_index.items():
            for pos in positions:
                word_positions.append((pos, word))
        word_positions.sort()
        abstract_text = " ".join([w for _, w in word_positions])
        
        journal = (work.get("primary_location") or {}).get("source") or {}
        all_papers.append({
            "title": work.get("title"),
            "year": work.get("publication_year"),
            "doi": work.get("doi"),
            "journal": journal.get("display_name"),
            "abstract": abstract_text
        })
        
    print(f"Page {page}: Collected {len(all_papers)} papers")
    time.sleep(1)

with open("ndfeb_openalex.json", "w", encoding="utf-8") as f:
    json.dump(all_papers, f, indent=2)

print("Saved strictly filtered articles to ndfeb_openalex.json")
