"""Módulo 1 — Retrieval (la "R" de RAG).

Implementación deliberadamente simple: chunking por secciones Markdown + BM25 en
Python puro. Sin embeddings ni base vectorial, para que el lab corra en cualquier
máquina y el comportamiento sea 100% reproducible en tests y evals.
(Ejercicio del lab: reemplazarlo por embeddings sin cambiar la interfaz `search`.)
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = set(
    """a al algo como con cual cuales cuando de del el ella en entre es esta este
    hay la las le les lo los mas me mi mis muy no o para pero por que se si sin sobre
    su sus tiene un una uno y ya yo tu te puedo puede cuanto cuanta cuantos donde
    hacer debo quiero saber cual""".split()
)


def normalize(text: str) -> list[str]:
    """minúsculas, sin tildes, sin stopwords, stemming muy básico (plurales)."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    tokens = re.findall(r"[a-z0-9]+", text)
    out = []
    for t in tokens:
        if t in STOPWORDS or len(t) < 2:
            continue
        if len(t) > 4 and t.endswith("es"):
            t = t[:-2]
        elif len(t) > 3 and t.endswith("s"):
            t = t[:-1]
        out.append(t)
    return out


@dataclass(frozen=True)
class Chunk:
    id: str        # ej: "seguridad#2"
    doc: str       # ej: "seguridad"
    title: str     # título de la sección
    text: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def chunk_markdown(doc_name: str, content: str) -> list[Chunk]:
    """Un chunk por sección '## '. El título se incluye en el texto (mejora el recall)."""
    chunks: list[Chunk] = []
    sections = re.split(r"^## ", content, flags=re.MULTILINE)[1:]
    for i, sec in enumerate(sections, start=1):
        title, _, body = sec.partition("\n")
        body = " ".join(body.split())
        if body:
            chunks.append(Chunk(id=f"{doc_name}#{i}", doc=doc_name, title=title.strip(), text=body))
    return chunks


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("No hay documentos para indexar")
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.tokens = [normalize(c.title + " " + c.text) for c in chunks]
        self.tf = [Counter(t) for t in self.tokens]
        self.avgdl = sum(len(t) for t in self.tokens) / len(self.tokens)
        df = Counter(term for toks in self.tokens for term in set(toks))
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def from_dir(cls, docs_dir: Path) -> "BM25Index":
        chunks: list[Chunk] = []
        for path in sorted(Path(docs_dir).glob("*.md")):
            chunks.extend(chunk_markdown(path.stem, path.read_text(encoding="utf-8")))
        return cls(chunks)

    def search(self, query: str, top_k: int = 3, min_score: float = 0.0) -> list[Hit]:
        q = normalize(query)
        hits = []
        for i, tf in enumerate(self.tf):
            dl = len(self.tokens[i])
            score = 0.0
            for term in q:
                if term not in tf:
                    continue
                f = tf[term]
                score += self.idf[term] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if score >= min_score and score > 0:
                hits.append(Hit(self.chunks[i], round(score, 3)))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
