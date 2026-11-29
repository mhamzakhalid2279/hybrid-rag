"""Download a small collection of well-known RAG / retrieval papers from arXiv into data/papers/."""
import time
from pathlib import Path

import requests

PAPERS = {
    "1706.03762": "attention_is_all_you_need",
    "2005.11401": "rag_lewis_2020",
    "2004.04906": "dense_passage_retrieval",
    "2004.12832": "colbert",
    "2212.10496": "hyde",
    "2307.03172": "lost_in_the_middle",
    "2310.11511": "self_rag",
    "2312.10997": "rag_survey_gao_2023",
    "2401.15884": "corrective_rag",
    "2403.14403": "adaptive_rag",
    "2404.16130": "graphrag",
}

out = Path(__file__).parent / "papers"
out.mkdir(exist_ok=True)
for arxiv_id, name in PAPERS.items():
    target = out / f"{name}.pdf"
    if target.exists():
        print(f"skip  {target.name}")
        continue
    try:
        r = requests.get(f"https://arxiv.org/pdf/{arxiv_id}", timeout=60,
                         headers={"User-Agent": "hybrid-rag-coursework"})
        r.raise_for_status()
        target.write_bytes(r.content)
        print(f"saved {target.name} ({len(r.content) // 1024} KB)")
    except requests.RequestException as e:
        print(f"FAILED {arxiv_id}: {e}")
    time.sleep(3)          # be polite to arXiv
