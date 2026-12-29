"""v4.3.0: Literature Intelligence adapter (PubMed E-utilities, Europe PMC & OpenAlex).

Never fabricates citations: when network access is disabled or unreachable, returns an
explicit ``status="offline_or_unreachable"`` payload with an empty list of papers.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any


class LiteratureIntelligenceClient:
    """Unified citation retriever across OpenAlex, Europe PMC, and PubMed."""

    def search(
        self,
        query: str,
        *,
        source: str = "openalex",
        limit: int = 5,
        allow_network: bool = False,
        timeout: int = 12,
    ) -> dict[str, Any]:
        q = query.strip()
        if not q:
            return {"query": q, "source": source, "status": "empty_query", "papers": [], "in_silico_only": True}
        if not allow_network:
            return {
                "query": q,
                "source": source,
                "status": "offline_network_disabled",
                "papers": [],
                "note": "Pass allow_network=True to query live OpenAlex/EuropePMC/PubMed APIs. No citations fabricated.",
                "in_silico_only": True,
            }

        try:
            src = source.lower()
            if src == "europepmc":
                url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={urllib.parse.quote(q)}&format=json&pageSize={int(limit)}"
                raw = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ASCLEPIA/4.3"}), timeout=timeout).read().decode("utf-8"))
                papers = [
                    {
                        "title": r.get("title"),
                        "year": r.get("pubYear"),
                        "doi": r.get("doi"),
                        "pmid": r.get("pmid"),
                        "journal": r.get("journalTitle"),
                        "source": "europepmc",
                    }
                    for r in raw.get("resultList", {}).get("result", [])[:limit]
                ]
            elif src == "pubmed":
                es = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term={urllib.parse.quote(q)}&retmode=json&retmax={int(limit)}"
                ids = json.loads(urllib.request.urlopen(urllib.request.Request(es, headers={"User-Agent": "ASCLEPIA/4.3"}), timeout=timeout).read().decode("utf-8")).get("esearchresult", {}).get("idlist", [])
                papers = []
                if ids:
                    sm = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id={','.join(ids)}&retmode=json"
                    sd = json.loads(urllib.request.urlopen(urllib.request.Request(sm, headers={"User-Agent": "ASCLEPIA/4.3"}), timeout=timeout).read().decode("utf-8")).get("result", {})
                    for pid in ids:
                        rec = sd.get(pid, {})
                        papers.append({"title": rec.get("title"), "year": rec.get("pubdate"), "pmid": pid, "journal": rec.get("fulljournalname"), "source": "pubmed"})
            else:
                url = f"https://api.openalex.org/works?search={urllib.parse.quote(q)}&per-page={int(limit)}"
                raw = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ASCLEPIA/4.3"}), timeout=timeout).read().decode("utf-8"))
                papers = [
                    {
                        "title": r.get("title"),
                        "year": r.get("publication_year"),
                        "doi": r.get("doi"),
                        "cited_by_count": r.get("cited_by_count"),
                        "source": "openalex",
                    }
                    for r in raw.get("results", [])[:limit]
                ]
            return {"query": q, "source": src, "status": "ok", "n_results": len(papers), "papers": papers, "in_silico_only": True}
        except Exception as exc:
            return {
                "query": q,
                "source": source,
                "status": "offline_or_unreachable",
                "error": f"{type(exc).__name__}: {exc}",
                "papers": [],
                "in_silico_only": True,
            }
