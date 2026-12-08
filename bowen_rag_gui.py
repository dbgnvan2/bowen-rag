#!/usr/bin/env python3
"""
Bowen Theory RAG  —  Document Search & Analysis GUI
Search, index management, and LLM-powered report generation.
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog, messagebox
import importlib.util
import json
import os
import re
import threading
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
from scipy import sparse as sp_sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import citations  # shared citation-style formatting (no tkinter/streamlit deps)
import authority  # authority tiers and the rank-based boost (spec E11)
import exact_match  # exact term presence over the chunk text (spec E0-E5)
import index_fingerprint  # ties embed_matrix.npy to the chunk text it was built from

try:
    from sentence_transformers import SentenceTransformer
    EMBEDDING_AVAILABLE = True
except ImportError:
    EMBEDDING_AVAILABLE = False

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False

# ── Paths ──────────────────────────────────────────────────────────────────────
if getattr(sys, 'frozen', False):
    # Running as a PyInstaller bundle (.app)
    _BUNDLE_DIR = Path(sys._MEIPASS)
    BASE_DIR    = Path.home() / "Documents" / "BowenRAG"
    BASE_DIR.mkdir(parents=True, exist_ok=True)
else:
    _BUNDLE_DIR = Path(__file__).parent
    BASE_DIR    = Path(__file__).parent

SOURCE_DIR     = BASE_DIR / "source_files"
REFS_DIR       = _BUNDLE_DIR / "rag-document-search" / "references"
BUILD_PY       = _BUNDLE_DIR / "rag-document-search" / "scripts" / "build_index.py"
TRANSCRIPTS_PY = _BUNDLE_DIR / "process_transcripts.py"
OUT_DIR        = BASE_DIR / "outputs"
USER_REFS_DIR  = BASE_DIR / "references"   # writable; rebuild target in frozen mode
OUT_DIR.mkdir(parents=True, exist_ok=True)
SOURCE_DIR.mkdir(parents=True, exist_ok=True)

CLAUDE_MODELS = [
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "claude-fable-5-2",
]

OPENAI_MODELS = [
    "gpt-6.2-sol",
    "gpt-6.2-astra",
    "gpt-6-luna",
]

# Thinking depth for Claude and OpenAI models (low / medium / high / xhigh / max).
# Config, not code: set THINKING_EFFORT in .env or on Railway to change it.
THINKING_EFFORT = os.environ.get("THINKING_EFFORT", "high")
# Claude 5.x models only accept adaptive thinking; effort sets how deep it goes.
CLAUDE_THINKING = {"thinking": {"type": "adaptive"},
                   "output_config": {"effort": THINKING_EFFORT}}
# Thinking counts against max_tokens, so streamed calls get room for thinking plus a
# full report. Non-streamed calls stay at 16000: the SDK refuses larger non-streamed calls.
CLAUDE_STREAM_MAX_TOKENS = 64000
OPENAI_MAX_TOKENS = 32000   # max_completion_tokens; includes reasoning tokens


def estimate_tokens(text: str) -> int:
    """Rough token count: about 4 characters per token for English text."""
    return (len(text or "") + 3) // 4


def llm_status_text(provider: str, model: str, tokens: int) -> str:
    """Header line: provider/model, how it thinks, and tokens used this session."""
    thinking = {
        "claude":   f"adaptive, effort {THINKING_EFFORT}",
        "openai":   f"reasoning effort {THINKING_EFFORT}",
        "deepseek": "built into the model",
        "ollama":   "model default",
    }.get(provider, "unknown")
    return (f"{provider} · {model}  ·  thinking: {thinking}  ·  "
            f"~{tokens:,} tokens used this session (estimate, excludes thinking)")

OLLAMA_MODELS = [
    "qwen3.5:latest",
    "qwen3.5:4b",
    "qwen2.5:7b",
    "qwen2.5:14b",
    "llama3.2:latest",
    "mistral:latest",
]

DEEPSEEK_MODELS = [
    "deepseek-v4-flash",
    "deepseek-v4-pro",
]
DEEPSEEK_BASE_URL = "https://api.deepseek.com/anthropic"

# ── Authority tiers ─────────────────────────────────────────────────────────
# Editorial content: authority_tiers.yml (authority.DEFAULT_TIERS when the file is absent).
# The multiplier divides a result's rank, not its score (spec E11 option b; authority.py).
AUTHORITY_TIERS = tuple(authority.load_tiers(BASE_DIR / "authority_tiers.yml"))


def authority_boost(doc_name: str) -> float:
    return authority.boost_for(doc_name, AUTHORITY_TIERS)


def _load_author_map() -> list:
    config = BASE_DIR / "author_map.yml"
    if not config.exists():
        return []
    try:
        import yaml
        with open(config, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return [(a["pattern"], a["author"])
                for a in data.get("authors", []) if "pattern" in a and "author" in a]
    except Exception as e:
        print(f"Warning: could not load author_map.yml ({e})")
        return []

AUTHOR_MAP = _load_author_map()

# Bibliographic records for citation formatting (sources.yml in BASE_DIR); [] if absent.
SOURCES = citations.load_sources(BASE_DIR)

def doc_author(doc_name: str) -> str:
    dn = doc_name.lower()
    for pattern, author in AUTHOR_MAP:
        if pattern.lower() in dn:
            return author
    return "Unknown"

def all_known_authors() -> list:
    seen = []
    for _, author in AUTHOR_MAP:
        if author not in seen:
            seen.append(author)
    return seen

SYSTEM_PROMPT = (
    "You are a research assistant helping analyse the Bowen Family Systems Theory literature. "
    "STRICT RULES — you must follow these without exception:\n"
    "1. Use ONLY the source excerpts provided in the user message. "
    "Do not draw on any prior training knowledge, general knowledge, or outside information.\n"
    "2. Do not infer, extrapolate, or fill gaps with assumptions. "
    "If the provided excerpts do not address something, say so explicitly rather than guessing.\n"
    "3. Every claim or statement in your response must be directly traceable to a specific excerpt. "
    "Cite the source document in brackets immediately after the claim, e.g. [Document Name].\n"
    "4. If sources conflict or are ambiguous, note the conflict and quote both — do not resolve it yourself.\n"
    "5. Do not add introductory or concluding remarks that go beyond what the sources say.\n"
    "6. If asked about something not covered in the provided excerpts, respond: "
    "'The provided sources do not contain information on this point.'\n"
    "7. Terminology precision — CRITICAL for Bowen theory: whether a term occurs is checked by "
    "the system, not by you. The user message begins with an EXACT-MATCH VERIFICATION block, "
    "computed by scanning the whole indexed corpus. When that block reports on a term, begin "
    "your response by restating its finding in one sentence, including how many of the "
    "excerpts provided contain the term. Never state on your own that a term does or does not "
    "occur in the corpus, the literature or 'the sources'; you may only say whether it appears "
    "in the excerpts provided. If none of the excerpts provided contain the exact term, say "
    "so (\"The exact term '…' does not appear in the excerpts provided\") and label anything "
    "drawn from related wording as an inference, not a direct match. If the block says no "
    "exact-match check was run, make no claim that any term is absent. Bowen theory uses "
    "precise terminology — the absence of a term from the excerpts is significant and should "
    "not be papered over by substituting similar-sounding concepts.\n"
    "This rule exists because, for example, Bowen uses 'emotional contact' with a specific "
    "clinical meaning that is distinct from everyday phrases like 'emotional connection' — "
    "treating them as equivalent would misrepresent the theory."
)


# ══════════════════════════════════════════════════════════════════════════════
# Tooltip helper
# ══════════════════════════════════════════════════════════════════════════════

class Tooltip:
    """Small popup that appears when a widget is clicked."""

    def __init__(self, widget: tk.Widget, text: str):
        self.widget = widget
        self.text   = text
        self.win    = None
        widget.bind("<Button-1>", self._show)

    def _show(self, event=None):
        if self.win:
            self._hide()
            return

        x = self.widget.winfo_rootx() + 24
        y = self.widget.winfo_rooty() + 24

        self.win = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tw.attributes("-topmost", True)

        frame = tk.Frame(tw, bg="#1e293b", bd=1, relief="solid")
        frame.pack()

        tk.Label(
            frame, text=self.text,
            bg="#1e293b", fg="white",
            font=("Helvetica", 11),
            wraplength=340, justify="left",
            padx=12, pady=10
        ).pack()

        # Close on click anywhere or after 8 s
        tw.bind("<Button-1>", lambda e: self._hide())
        self.widget.after(8000, self._hide)

    def _hide(self):
        if self.win:
            self.win.destroy()
            self.win = None


def help_btn(parent, text: str, bg: str) -> tk.Label:
    """Return a small clickable ⓘ label that shows a Tooltip."""
    lbl = tk.Label(parent, text=" ⓘ ", fg="#2563eb", bg=bg,
                   font=("Helvetica", 12, "bold"), cursor="hand2")
    Tooltip(lbl, text)
    return lbl


# ══════════════════════════════════════════════════════════════════════════════
# Index logic
# ══════════════════════════════════════════════════════════════════════════════

class IndexManager:
    def __init__(self):
        self.chunks: list  = []
        self.matrix        = None   # scipy CSR matrix (N, tfidf_features)
        self.vectorizer    = None   # TfidfVectorizer, fitted
        self.bm25          = None   # BM25Okapi index
        self.embed_matrix  = None   # np.ndarray (N, 384), sentence embeddings
        self.embed_model   = None   # SentenceTransformer — loaded lazily
        self.loaded        = False
        self.exact         = None   # exact_match.ExactIndex, built in load()

    def load(self, refs_dir: Path = REFS_DIR) -> dict:
        meta_path   = refs_dir / "chunk_metadata.json"
        matrix_npz  = refs_dir / "tfidf_matrix.npz"

        if not meta_path.exists():
            raise FileNotFoundError(f"Index not found at {refs_dir}. Rebuild first.")

        with open(meta_path, encoding="utf-8") as f:
            self.chunks = json.load(f)

        if not matrix_npz.exists():
            raise FileNotFoundError(
                f"{matrix_npz} not found. Rebuild the index (an old dense "
                "tfidf_matrix.npy is not read).")
        # Kept sparse (CSR): densifying 12,329 x 8,000 float64 cost ~790 MB resident and
        # grows with the corpus. cosine_similarity accepts a sparse matrix unchanged.
        self.matrix = sp_sparse.load_npz(str(matrix_npz)).tocsr()

        # Re-fit vectorizer on stored texts. These settings MUST equal TFIDF_PARAMS in
        # rag-document-search/scripts/build_index.py (test_index_consistency.py checks).
        texts = [c["text"] for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            max_features=8000, stop_words="english",
            lowercase=True, ngram_range=(1, 2),
            min_df=2, sublinear_tf=True
        )
        vocab = index_fingerprint.saved_vocabulary(refs_dir)
        if vocab:       # fix the columns to the saved ones; idf is re-learned from the texts
            self.vectorizer.set_params(vocabulary=vocab)
        self.vectorizer.fit(texts)
        self._check_index_in_sync(refs_dir)

        # Build per-document ordered chunk index for context-window expansion
        self._doc_chunk_ids: dict = {}
        for i, c in enumerate(self.chunks):
            self._doc_chunk_ids.setdefault(c["doc_name"], []).append(i)
        self.exact = exact_match.ExactIndex(self.chunks)   # normalised copy for exact match

        docs = len(set(c["doc_name"] for c in self.chunks))

        embed_npy = refs_dir / "embed_matrix.npy"
        if EMBEDDING_AVAILABLE and embed_npy.exists():
            self.embed_matrix = np.load(str(embed_npy))
            index_fingerprint.verify(refs_dir, self.chunks)   # same text, not just same count
        else:
            self.embed_matrix = None
            self.embed_model  = None

        if BM25_AVAILABLE:
            tokenized  = [self._tokenize(c["text"]) for c in self.chunks]
            self.bm25  = BM25Okapi(tokenized)

        # Set last: the desktop app loads on a background thread, and a search must not
        # start before the exact-match index, embeddings and BM25 exist.
        self.loaded = True
        return {"chunks": len(self.chunks), "documents": docs,
                "embeddings": self.embed_matrix is not None}

    # ── Exact match (delegates to exact_match.py; spec E1/E5) ────────────────

    def exact_search(self, needle: str, mode: str = "word", case: bool = False) -> list:
        """Every chunk containing `needle` (no top_k, no boost). See exact_match.ExactIndex.search."""
        if self.exact is None:
            raise RuntimeError("Index not loaded: an exact-match search cannot run.")
        return self.exact.search(needle, mode=mode, case=case)

    def exact_presence(self, needle: str, mode: str = "word", case: bool = False) -> dict:
        """Whole-corpus counts for `needle`. See exact_match.ExactIndex.presence."""
        if self.exact is None:
            raise RuntimeError("Index not loaded: an exact-match check cannot run.")
        return self.exact.presence(needle, mode=mode, case=case,
                                   locator_fn=citations.passage_locator)

    def _check_index_in_sync(self, refs_dir: Path):
        """Fail loudly if the saved index files disagree, instead of ranking wrong chunks."""
        features = self.vectorizer.get_feature_names_out().tolist()
        if self.matrix.shape != (len(self.chunks), len(features)):
            raise RuntimeError(
                f"Index files in {refs_dir} are out of sync (matrix {self.matrix.shape}, "
                f"{len(self.chunks)} chunks, {len(features)} features). Rebuild the index.")
        index_fingerprint.verify_vectorizer(refs_dir, self.chunks)   # same text

    def get_context_window(self, chunk_id: int, window: int = 2) -> list:
        """Return ordered texts of chunks within ±window of chunk_id in the same doc."""
        doc_name = self.chunks[chunk_id]["doc_name"]
        doc_ids  = self._doc_chunk_ids.get(doc_name, [])
        try:
            pos = doc_ids.index(chunk_id)
        except ValueError:
            return [self.chunks[chunk_id]["text"]]
        start = max(0, pos - window)
        end   = min(len(doc_ids), pos + window + 1)
        return [self.chunks[doc_ids[j]]["text"] for j in range(start, end)]

    # ── Embedding index ───────────────────────────────────────────────────────

    def build_embeddings(self, refs_dir: Path, log_fn=None) -> int:
        if not EMBEDDING_AVAILABLE:
            raise RuntimeError("Run: pip install sentence-transformers")
        if not self.loaded:
            raise RuntimeError("Load the TF-IDF index first.")

        def _log(msg):
            if log_fn:
                log_fn(msg)

        _log("Loading model all-MiniLM-L6-v2 (downloads ~90 MB on first run)…\n")
        model  = SentenceTransformer("all-MiniLM-L6-v2")
        texts  = [c["text"] for c in self.chunks]
        _log(f"Encoding {len(texts):,} chunks — this may take a few minutes on CPU…\n")
        vecs   = model.encode(texts, show_progress_bar=False, batch_size=32,
                              convert_to_numpy=True)
        out    = refs_dir / "embed_matrix.npy"
        refs_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(out), vecs)
        index_fingerprint.write(refs_dir, self.chunks)
        self.embed_matrix = vecs
        self.embed_model  = model
        _log(f"Saved {len(texts):,} embeddings to {out}\n")
        return len(texts)

    def embedding_search(self, query: str, top_k: int, use_boost: bool = True) -> list:
        if not self.loaded:
            return []
        if self.embed_matrix is None:
            raise RuntimeError(
                "Embedding index not built. Click 'Build Embeddings' in the Index tab.")
        if self.embed_model is None:
            self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")

        if len(self.embed_matrix) != len(self.chunks):
            raise RuntimeError(
                f"Embedding index is stale ({len(self.embed_matrix)} embeddings vs "
                f"{len(self.chunks)} chunks). Click 'Build Embeddings' in the Index tab.")

        qvec    = self.embed_model.encode([query])
        raw     = cosine_similarity(qvec, self.embed_matrix)[0]
        weight = self._weight_fn(use_boost)
        return [
            {**self.chunks[i],
             "score":       float(raw[i]),
             "score_label": f"{raw[i]*100:.0f}%" + (f" ×{weight(i):g} ✦" if weight(i) > 1.0 else ""),
             "mode":        "embedding"}
            for i in authority.rank_order(raw, weight, top_k)
        ]

    # ── Search ────────────────────────────────────────────────────────────────

    def semantic_search(self, query: str, top_k: int, use_boost: bool = True) -> list:
        if not self.loaded:
            return []
        qvec     = self.vectorizer.transform([query])
        raw      = cosine_similarity(qvec, self.matrix)[0]
        weight = self._weight_fn(use_boost)
        return [
            {**self.chunks[i],
             "score":       float(raw[i]),
             "score_label": f"{raw[i]*100:.0f}%" + (f" ×{weight(i):g} ★" if weight(i) > 1.0 else ""),
             "mode":        "semantic"}
            for i in authority.rank_order(raw, weight, top_k)
        ]

    @staticmethod
    def _tokenize(text: str) -> list:
        """Tokenize text for BM25 — lowercase words, filter stops and very short tokens."""
        return [w for w in re.split(r'\W+', text.lower())
                if len(w) > 2 and w not in IndexManager._STOP]

    # Common English stop words + corpus-specific noise words
    _STOP = frozenset({
        # English stop words
        "the","and","for","are","but","not","you","all","can","had","her","was",
        "one","our","out","day","get","has","him","his","how","man","new","now",
        "old","see","two","way","who","boy","did","its","let","put","say","she",
        "too","use","what","with","this","that","have","from","they","will","been",
        "more","when","than","them","were","said","each","which","about","there",
        "their","would","make","like","into","time","look","just","come","could",
        "also","some","then","these","many","well","only","over","such","after",
        "most","very","even","back","any","good","know","same","tell","does",
        # Corpus-specific: appear in nearly every document so carry no signal
        "bowen","kerr","theory","family","therapy","systems","system",
        "murray","michael","dr","said","think","know","people","things",
    })

    @staticmethod
    def _stems(word: str) -> list:
        """Return the word plus simple stem variants (strips s, es, ing, ed)."""
        variants = [word]
        if word.endswith("ing") and len(word) > 5:
            variants.append(word[:-3])          # running → run
        if word.endswith("ed") and len(word) > 4:
            variants.append(word[:-2])           # talked → talk
            variants.append(word[:-1])           # talked → talke (covers 'e' drop)
        if word.endswith("ies") and len(word) > 4:
            variants.append(word[:-3] + "y")     # families → family
        if word.endswith("es") and len(word) > 4:
            variants.append(word[:-2])            # processes → process
        if word.endswith("s") and len(word) > 3:
            variants.append(word[:-1])            # networks → network
        return variants

    def _weight_fn(self, use_boost: bool):
        """chunk index -> authority multiplier (1.0 everywhere when the boost is off).

        Purpose: the weight that authority.rank_order divides each chunk's rank by (E11 b).
        Spec:    docs/spec_exact_match_search_v2.md#E11
        Tests:   test_authority.py::TestAppsUseRankBoost
        """
        if not use_boost:
            return lambda i: 1.0
        return lambda i: authority_boost(self.chunks[i]["doc_name"])

    def keyword_search(self, query: str, top_k: int, use_boost: bool = True) -> list:
        """Best chunk per document with every query term; phrase matches rank first.

        Purpose: Keyword mode (spec E10): punctuation-safe tokens, AND over the terms, the
            unquoted terms tried as a phrase first; matching on the normalised text.
        Spec:    docs/spec_exact_match_search_v2.md#E10
        Tests:   test_exact_match.py::TestE10Keyword
        """
        if not self.loaded:
            return []
        best: dict = {}      # doc -> (phrase, hits, chunk index): best chunk per document
        for i, hits, phrase in self.exact.keyword_hits(query, self._STOP, self._stems):
            dn = self.chunks[i]["doc_name"]
            if dn not in best or (phrase, hits) > best[dn][:2]:
                best[dn] = (phrase, hits, i)
        out = []
        for tier in (True, False):          # phrase matches first, then word-only matches
            rows = [v for v in best.values() if v[0] is tier]
            weight = lambda j: (authority_boost(self.chunks[rows[j][2]]["doc_name"])
                                if use_boost else 1.0)
            for j in authority.rank_order([r[1] for r in rows], weight):   # E11 b
                phrase, hits, i = rows[j]
                w = weight(j)
                tag = " phrase" if phrase else ""
                out.append({**self.chunks[i], "score": hits, "mode": "keyword",
                            "score_label": f"{hits} hits{tag}" + (f" ×{w:g} ★" if w > 1.0 else "")})
        return out[:top_k]


    def combined_search(self, query: str, top_k: int, use_boost: bool = True) -> list:
        """Semantic and Keyword results interleaved by position (semantic first on a tie and
        on overlap). Their scores are on different scales, so they are not compared."""
        sem = self.semantic_search(query, top_k, use_boost=use_boost)
        kw  = self.keyword_search(query, top_k, use_boost=use_boost)
        out, seen = [], set()
        for pair in zip(sem + [None] * len(kw), kw + [None] * len(sem)):
            for r in pair:
                if r is not None and r["id"] not in seen:
                    seen.add(r["id"]); out.append(r)
        sem_by_id = {r["id"]: r for r in sem}
        return [sem_by_id.get(r["id"], r) for r in out][:top_k]

    def bm25_search(self, query: str, top_k: int, use_boost: bool = True) -> list:
        if not self.loaded or self.bm25 is None:
            return []
        tokens   = self._tokenize(query)
        if not tokens:
            return []
        raw      = self.bm25.get_scores(tokens)
        weight = self._weight_fn(use_boost)
        return [
            {**self.chunks[i],
             "score":       float(raw[i]),
             "score_label": f"{raw[i]:.2f}" + (f" ×{weight(i):g} ★" if weight(i) > 1.0 else ""),
             "mode":        "bm25"}
            for i in authority.rank_order(raw, weight, top_k)
        ]

    def hybrid_search(self, query: str, top_k: int, use_boost: bool = True) -> list:
        """Reciprocal Rank Fusion of BM25 + embedding search."""
        if self.embed_matrix is None:
            raise RuntimeError(
                "Embedding index not built. Click 'Build Embeddings' in the Index tab.")
        if len(self.embed_matrix) != len(self.chunks):
            raise RuntimeError(
                f"Embedding index is stale ({len(self.embed_matrix)} embeddings vs "
                f"{len(self.chunks)} chunks). Click 'Build Embeddings' in the Index tab.")

        # Pull more candidates than needed so fusion has room to rerank
        pool = min(top_k * 4, len(self.chunks))

        # Fuse the UNBOOSTED lists, then apply the authority boost once, on the fused
        # ranks (spec E11 option b): boosting each list first counted it twice.
        bm25_results  = self.bm25_search(query, pool, use_boost=False)
        embed_results = self.embedding_search(query, pool, use_boost=False)
        bm25_rank  = {r["id"]: i for i, r in enumerate(bm25_results)}
        embed_rank = {r["id"]: i for i, r in enumerate(embed_results)}
        K = 60     # standard RRF constant
        all_ids = sorted(set(bm25_rank) | set(embed_rank))
        rrf = [(1.0 / (K + bm25_rank[cid])  if cid in bm25_rank  else 0.0)
               + (1.0 / (K + embed_rank[cid]) if cid in embed_rank else 0.0)
               for cid in all_ids]
        chunk_lookup = {r["id"]: r for r in embed_results + bm25_results}
        max_rrf = 2.0 / K   # theoretical max (rank-0 in both lists)

        def weight(j):
            return authority_boost(chunk_lookup[all_ids[j]]["doc_name"]) if use_boost else 1.0

        results = []
        for j in authority.rank_order(rrf, weight, top_k):
            base = chunk_lookup[all_ids[j]].copy()
            w    = weight(j)
            base["score"]       = rrf[j]
            base["score_label"] = f"{rrf[j] / max_rrf * 100:.0f}% ⬡" + (f" ×{w:g} ★" if w > 1.0 else "")
            base["mode"]        = "hybrid"
            results.append(base)
        return results

    def top_docs_search(self, query: str, top_chunks: int = 300,
                        top_docs: int = 30, use_boost: bool = True) -> list:
        """
        Score documents by summing their top-3 chunk scores (authority boost on the
        document ranks, spec E11 b),
        then return the best single chunk from each document as the representative.
        Aggregating across chunks means a book chapter with 8 relevant passages
        beats a journal article with 1 concentrated paragraph.
        """
        if not self.loaded:
            return []

        qvec     = self.vectorizer.transform([query])
        raw      = cosine_similarity(qvec, self.matrix)[0]

        # Group all above-zero chunks by document
        doc_chunks: dict = {}
        for i, score in enumerate(raw):
            if score <= 0:
                continue
            dn = self.chunks[i]["doc_name"]
            doc_chunks.setdefault(dn, []).append((score, i))

        doc_names = list(doc_chunks)
        best, agg = [], []
        for dn in doc_names:
            pairs = sorted(doc_chunks[dn], reverse=True)
            agg.append(sum(s for s, _ in pairs[:3]))       # sum of the top-3 raw chunk scores
            best.append(pairs[0][1])

        def weight(j):
            return authority_boost(doc_names[j]) if use_boost else 1.0

        out = []
        for j in authority.rank_order(agg, weight, top_docs):   # boost on document ranks (E11 b)
            w = weight(j)
            out.append({
                **self.chunks[best[j]],
                "score":       agg[j],
                "score_label": f"{agg[j]*100:.0f}%" + (f" ×{w:g} ★" if w > 1.0 else ""),
                "mode":        "semantic",
            })
        return out

    # ── Utility ───────────────────────────────────────────────────────────────

    def list_documents(self) -> list:
        seen, docs = set(), []
        for c in self.chunks:
            if c["doc_name"] not in seen:
                seen.add(c["doc_name"])
                docs.append(c["doc_name"])
        return sorted(docs)


# ══════════════════════════════════════════════════════════════════════════════
# LLM client
# ══════════════════════════════════════════════════════════════════════════════

class LLMClient:

    @staticmethod
    def call_claude(prompt: str, api_key: str, model: str,
                    system: str, on_chunk=None) -> str:
        try:
            import anthropic
        except ImportError:
            raise RuntimeError("Run: pip install anthropic")

        client = anthropic.Anthropic(api_key=api_key)
        msgs   = [{"role": "user", "content": prompt}]

        if on_chunk:
            buf = []
            with client.messages.stream(
                model=model, max_tokens=CLAUDE_STREAM_MAX_TOKENS, system=system,
                messages=msgs, **CLAUDE_THINKING
            ) as stream:
                for token in stream.text_stream:
                    buf.append(token)
                    on_chunk(token)
            return "".join(buf)

        r = client.messages.create(
            model=model, max_tokens=16000, system=system, messages=msgs,
            **CLAUDE_THINKING)
        # With thinking on, the first block is a thinking block: return the text blocks.
        return "".join(b.text for b in r.content if b.type == "text")

    @staticmethod
    def call_ollama(prompt: str, url: str, model: str,
                    system: str, on_chunk=None) -> str:
        try:
            import requests as req
        except ImportError:
            raise RuntimeError("Run: pip install requests")

        payload = {"model": model, "prompt": prompt,
                   "system": system, "stream": bool(on_chunk)}
        r = req.post(f"{url.rstrip('/')}/api/generate",
                     json=payload, stream=bool(on_chunk), timeout=300)
        r.raise_for_status()

        if on_chunk:
            buf = []
            for line in r.iter_lines():
                if line:
                    d = json.loads(line)
                    t = d.get("response", "")
                    buf.append(t)
                    on_chunk(t)
                    if d.get("done"):
                        break
            return "".join(buf)

        return r.json().get("response", "")

    @staticmethod
    def call_openai(prompt: str, api_key: str, model: str,
                    system: str, on_chunk=None) -> str:
        try:
            import openai
        except ImportError:
            raise RuntimeError("Run: pip install openai")

        client = openai.OpenAI(api_key=api_key)
        msgs   = [{"role": "system", "content": system},
                  {"role": "user",   "content": prompt}]

        if on_chunk:
            buf = []
            with client.chat.completions.create(
                model=model, max_completion_tokens=OPENAI_MAX_TOKENS, messages=msgs,
                reasoning_effort=THINKING_EFFORT, stream=True
            ) as stream:
                for chunk in stream:
                    token = chunk.choices[0].delta.content or ""
                    if token:
                        buf.append(token)
                        on_chunk(token)
            return "".join(buf)

        r = client.chat.completions.create(
            model=model, max_completion_tokens=OPENAI_MAX_TOKENS, messages=msgs,
            reasoning_effort=THINKING_EFFORT)
        return r.choices[0].message.content

    @staticmethod
    def call_claude_chat(messages: list, api_key: str, model: str,
                         system: str, on_chunk=None) -> str:
        try:
            import anthropic
        except ImportError:
            raise RuntimeError("Run: pip install anthropic")
        client = anthropic.Anthropic(api_key=api_key)
        if on_chunk:
            buf = []
            with client.messages.stream(
                model=model, max_tokens=CLAUDE_STREAM_MAX_TOKENS, system=system,
                messages=messages, **CLAUDE_THINKING
            ) as stream:
                for token in stream.text_stream:
                    buf.append(token)
                    on_chunk(token)
            return "".join(buf)
        r = client.messages.create(
            model=model, max_tokens=16000, system=system, messages=messages,
            **CLAUDE_THINKING)
        return "".join(b.text for b in r.content if b.type == "text")

    @staticmethod
    def call_openai_chat(messages: list, api_key: str, model: str,
                         system: str, on_chunk=None) -> str:
        try:
            import openai
        except ImportError:
            raise RuntimeError("Run: pip install openai")
        client = openai.OpenAI(api_key=api_key)
        full = [{"role": "system", "content": system}] + messages
        if on_chunk:
            buf = []
            with client.chat.completions.create(
                model=model, max_completion_tokens=OPENAI_MAX_TOKENS, messages=full,
                reasoning_effort=THINKING_EFFORT, stream=True
            ) as stream:
                for chunk in stream:
                    t = chunk.choices[0].delta.content or ""
                    if t:
                        buf.append(t)
                        on_chunk(t)
            return "".join(buf)
        r = client.chat.completions.create(model=model, max_completion_tokens=OPENAI_MAX_TOKENS,
                                           messages=full, reasoning_effort=THINKING_EFFORT)
        return r.choices[0].message.content

    @staticmethod
    def call_ollama_chat(messages: list, url: str, model: str,
                         system: str, on_chunk=None) -> str:
        try:
            import requests as req
        except ImportError:
            raise RuntimeError("Run: pip install requests")
        full    = [{"role": "system", "content": system}] + messages
        payload = {"model": model, "messages": full, "stream": bool(on_chunk)}
        r = req.post(f"{url.rstrip('/')}/api/chat",
                     json=payload, stream=bool(on_chunk), timeout=300)
        r.raise_for_status()
        if on_chunk:
            buf = []
            for line in r.iter_lines():
                if line:
                    d = json.loads(line)
                    t = d.get("message", {}).get("content", "")
                    if t:
                        buf.append(t)
                        on_chunk(t)
                    if d.get("done"):
                        break
            return "".join(buf)
        return r.json().get("message", {}).get("content", "")

    @staticmethod
    def call_deepseek(prompt: str, api_key: str, model: str,
                      system: str, on_chunk=None) -> str:
        try:
            import anthropic
        except ImportError:
            raise RuntimeError("Run: pip install anthropic")
        client = anthropic.Anthropic(api_key=api_key, base_url=DEEPSEEK_BASE_URL)
        msgs   = [{"role": "user", "content": prompt}]
        if on_chunk:
            buf = []
            with client.messages.stream(
                model=model, max_tokens=32000, system=system, messages=msgs
            ) as stream:
                for token in stream.text_stream:
                    buf.append(token)
                    on_chunk(token)
            return "".join(buf)
        r = client.messages.create(model=model, max_tokens=32000, system=system, messages=msgs)
        # deepseek-v4-flash emits a thinking block first; return the text block(s), not content[0].
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")

    @staticmethod
    def call_deepseek_chat(messages: list, api_key: str, model: str,
                           system: str, on_chunk=None) -> str:
        try:
            import anthropic
        except ImportError:
            raise RuntimeError("Run: pip install anthropic")
        client = anthropic.Anthropic(api_key=api_key, base_url=DEEPSEEK_BASE_URL)
        if on_chunk:
            buf = []
            with client.messages.stream(
                model=model, max_tokens=32000, system=system, messages=messages
            ) as stream:
                for token in stream.text_stream:
                    buf.append(token)
                    on_chunk(token)
            return "".join(buf)
        r = client.messages.create(model=model, max_tokens=32000, system=system, messages=messages)
        # deepseek-v4-flash emits a thinking block first; return the text block(s), not content[0].
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")

    @staticmethod
    def list_ollama_models(url: str) -> list:
        try:
            import requests as req
            r = req.get(f"{url.rstrip('/')}/api/tags", timeout=10)
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
        except Exception:
            return []


# ══════════════════════════════════════════════════════════════════════════════
# GUI App
# ══════════════════════════════════════════════════════════════════════════════

EXACT_SEARCH_MODE = ("Exact phrase  (every passage)", "exact")   # spec E9

class App:
    PAD = 8

    def __init__(self, root: tk.Tk):
        self.root  = root
        self.index = IndexManager()
        self.llm   = LLMClient()

        # Mutable state
        self.search_results: list  = []
        self.checked_vars:   list  = []   # tk.BooleanVar per result row
        self._staged_chunks: list  = []   # chunks sent from Search → Report
        self._last_report:      str  = ""
        self._last_rpt_context: str  = ""   # full context sent to LLM for last report
        self._chat_history:     list = []   # {role, content} turns for chat tab

        # Settings
        self.provider      = tk.StringVar(value="openai")
        self.claude_key    = tk.StringVar()
        self.claude_mdl    = tk.StringVar(value=CLAUDE_MODELS[0])
        self.openai_key    = tk.StringVar()
        self.openai_mdl    = tk.StringVar(value=OPENAI_MODELS[0])
        self.ollama_url    = tk.StringVar(value="http://localhost:11434")
        self.ollama_mdl    = tk.StringVar(value="qwen3.5:latest")
        self.deepseek_key  = tk.StringVar()
        self.deepseek_mdl  = tk.StringVar(value="deepseek-v4-flash")

        # Load .env — must happen before _build_notebook so combobox lists are ready
        _env = self._load_dotenv()
        if _env.get("ANTHROPIC_API_KEY"):
            self.claude_key.set(_env["ANTHROPIC_API_KEY"])
        if _env.get("OPENAI_API_KEY"):
            self.openai_key.set(_env["OPENAI_API_KEY"])
        if _env.get("ANTHROPIC_MODEL"):
            self.claude_mdl.set(_env["ANTHROPIC_MODEL"])
        if _env.get("OPENAI_MODEL"):
            self.openai_mdl.set(_env["OPENAI_MODEL"])
        if _env.get("OLLAMA_URL"):
            self.ollama_url.set(_env["OLLAMA_URL"])
        if _env.get("OLLAMA_MODEL"):
            self.ollama_mdl.set(_env["OLLAMA_MODEL"])
        if _env.get("DEEPSEEK_API_KEY"):
            self.deepseek_key.set(_env["DEEPSEEK_API_KEY"])
        if _env.get("DEEPSEEK_MODEL"):
            self.deepseek_mdl.set(_env["DEEPSEEK_MODEL"])
        if _env.get("LLM_PROVIDER"):
            self.provider.set(_env["LLM_PROVIDER"])

        extra_claude = [m.strip() for m in _env.get("CLAUDE_EXTRA_MODELS", "").split(",") if m.strip()]
        extra_oai    = [m.strip() for m in _env.get("OPENAI_EXTRA_MODELS",  "").split(",") if m.strip()]
        self._claude_models = list(dict.fromkeys(CLAUDE_MODELS + extra_claude))
        self._openai_models = list(dict.fromkeys(OPENAI_MODELS + extra_oai))
        self.top_k          = tk.IntVar(value=15)
        # Hybrid (BM25 + embedding) is the default: it finds both exact terminology
        # and conceptual matches. Falls back to top-docs where embeddings aren't built.
        _default_mode       = "hybrid" if (EMBEDDING_AVAILABLE and BM25_AVAILABLE) else "top-docs"
        self.srch_mode      = tk.StringVar(value=_default_mode)
        self._use_boost     = tk.BooleanVar(value=True)
        self._rpt_use_boost = tk.BooleanVar(value=True)
        self._author_filter = tk.StringVar(value="All authors")
        self._exact_match   = tk.StringVar(value="word")    # Exact phrase mode (spec E9)
        self._exact_case    = tk.BooleanVar(value=False)
        self.index_stats = tk.StringVar(value="Loading index…")
        self.llm_info    = tk.StringVar()
        self._tokens_used = 0   # estimated, this session; updated on the Tk thread only
        self._status     = tk.StringVar(value="Initializing…")

        root.title("Bowen Theory RAG  ·  Search & Analysis")
        root.geometry("1340x900")
        root.minsize(960, 660)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        self._apply_theme()
        self._build_header()
        self._build_notebook()
        self._build_statusbar()

        # Load index on a background thread
        threading.Thread(target=self._bg_load_index, daemon=True).start()

    # ── .env loader ────────────────────────────────────────────────────────────

    @staticmethod
    def _load_dotenv() -> dict:
        env_path = BASE_DIR / ".env"
        result: dict = {}
        if not env_path.exists():
            return result
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            result[k.strip()] = v.strip().strip('"').strip("'")
        return result

    def _save_dotenv(self):
        env_path = BASE_DIR / ".env"
        # Read existing lines so we can update in-place without clobbering other vars
        if env_path.exists():
            lines = env_path.read_text(encoding="utf-8").splitlines()
        else:
            lines = []

        updates = {
            "ANTHROPIC_API_KEY": self.claude_key.get(),
            "ANTHROPIC_MODEL":   self.claude_mdl.get(),
            "OPENAI_API_KEY":    self.openai_key.get(),
            "OPENAI_MODEL":      self.openai_mdl.get(),
            "LLM_PROVIDER":      self.provider.get(),
        }

        written = set()
        new_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#") or "=" not in stripped:
                new_lines.append(line)
                continue
            k = stripped.partition("=")[0].strip()
            if k in updates:
                new_lines.append(f"{k}={updates[k]}")
                written.add(k)
            else:
                new_lines.append(line)

        for k, v in updates.items():
            if k not in written and v:
                new_lines.append(f"{k}={v}")

        env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        if hasattr(self, "_test_lbl"):
            self._test_lbl.config(text=f"Saved to {env_path}", foreground="green")

    # ── Theme ──────────────────────────────────────────────────────────────────

    def _apply_theme(self):
        s = ttk.Style(self.root)
        s.theme_use("clam")

        BG   = "#f4f6fa"
        FG   = "#1a1a2e"
        ACC  = "#2563eb"
        HDR  = "#e8ecf8"

        self._bg  = BG
        self._acc = ACC

        s.configure("TFrame",           background=BG)
        s.configure("TLabel",           background=BG, foreground=FG, font=("Helvetica", 12))
        s.configure("TNotebook",        background=BG, borderwidth=0)
        s.configure("TNotebook.Tab",    font=("Helvetica", 12, "bold"), padding=[14, 7])
        s.configure("TButton",          font=("Helvetica", 12), padding=6)
        s.configure("TCheckbutton",     background=BG, foreground=FG, font=("Helvetica", 11))
        s.configure("TRadiobutton",     background=BG, foreground=FG, font=("Helvetica", 11))
        s.configure("TEntry",           font=("Helvetica", 12))
        s.configure("TCombobox",        font=("Helvetica", 12))
        s.configure("TSpinbox",         font=("Helvetica", 12))
        s.configure("TLabelframe",      background=BG, foreground=FG)
        s.configure("TLabelframe.Label",font=("Helvetica", 12, "bold"), foreground=ACC)
        s.configure("TSeparator",       background="#d1d5db")

        s.configure("Accent.TButton",
                    foreground="white", background=ACC,
                    font=("Helvetica", 12, "bold"))
        s.map("Accent.TButton",
              background=[("active", "#1d4ed8"), ("pressed", "#1e40af")])

        s.configure("Danger.TButton",
                    foreground="white", background="#dc2626",
                    font=("Helvetica", 12, "bold"))
        s.map("Danger.TButton",
              background=[("active", "#b91c1c")])

        s.configure("Header.TLabel",
                    font=("Helvetica", 20, "bold"), foreground="#1a1a2e",
                    background=HDR)
        s.configure("Sub.TLabel",
                    font=("Helvetica", 11), foreground="#6b7280",
                    background=HDR)
        s.configure("Stat.TLabel",
                    font=("Helvetica", 12, "bold"), foreground=ACC,
                    background=HDR)
        s.configure("Info.TLabel",
                    font=("Helvetica", 11), foreground=ACC, background=BG)

        self.root.configure(bg=BG)
        self._hdr_bg = HDR

    # ── Header ─────────────────────────────────────────────────────────────────

    def _build_header(self):
        hdr = tk.Frame(self.root, bg=self._hdr_bg, pady=10)
        hdr.grid(row=0, column=0, sticky="ew")
        hdr.columnconfigure(0, weight=1)

        ttk.Label(hdr, text="Bowen Theory RAG",
                  style="Header.TLabel").grid(row=0, column=0, sticky="w", padx=16)
        ttk.Label(hdr,
                  text="Document Search  ·  Index Manager  ·  LLM Analysis  ·  Reports",
                  style="Sub.TLabel").grid(row=1, column=0, sticky="w", padx=16)
        ttk.Label(hdr, textvariable=self.index_stats,
                  style="Stat.TLabel").grid(row=0, column=1, sticky="e", padx=16)
        ttk.Label(hdr, textvariable=self.llm_info,
                  style="Sub.TLabel").grid(row=1, column=1, sticky="e", padx=16)
        for var in (self.provider, self.claude_mdl, self.openai_mdl,
                    self.deepseek_mdl, self.ollama_mdl):
            var.trace_add("write", lambda *_: self._refresh_llm_info())
        self._refresh_llm_info()

    def _current_model(self) -> str:
        return {"claude": self.claude_mdl, "openai": self.openai_mdl,
                "deepseek": self.deepseek_mdl}.get(self.provider.get(),
                                                   self.ollama_mdl).get()

    def _refresh_llm_info(self):
        self.llm_info.set(llm_status_text(self.provider.get(), self._current_model(),
                                          self._tokens_used))

    def _add_tokens(self, n: int):
        """Called on the Tk thread (via root.after) after each LLM call."""
        self._tokens_used += n
        self._refresh_llm_info()

    # ── Notebook ────────────────────────────────────────────────────────────────

    def _build_notebook(self):
        self._nb = ttk.Notebook(self.root)
        self._nb.grid(row=1, column=0, sticky="nsew", padx=6, pady=(4, 0))

        self._tab_search()
        self._tab_index()
        self._tab_llm()
        self._tab_report()
        self._tab_chat()

        self._nb.bind("<<NotebookTabChanged>>", self._on_tab_changed)

    def _on_tab_changed(self, event):
        """When switching to Report tab, copy the current search query."""
        if self._nb.index("current") == 3:   # Report tab
            query = self._srch_q.get("1.0", "end-1c").strip()
            if query:
                self._rpt_q.delete("1.0", "end")
                self._rpt_q.insert("1.0", query)

    # ── Status bar ─────────────────────────────────────────────────────────────

    def _build_statusbar(self):
        sep = ttk.Separator(self.root)
        sep.grid(row=2, column=0, sticky="ew")

        ttk.Label(self.root, textvariable=self._status,
                  font=("Helvetica", 10), foreground="#6b7280",
                  background=self._bg, anchor="w").grid(
            row=3, column=0, sticky="ew", padx=14, pady=3)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1  —  Search
    # ══════════════════════════════════════════════════════════════════════════

    def _tab_search(self):
        f = ttk.Frame(self._nb)
        self._nb.add(f, text="  Search  ")
        f.columnconfigure(1, weight=1)
        f.rowconfigure(0, weight=1)

        # ── Left controls ────────────────────────────────────────────────────
        lf = ttk.LabelFrame(f, text="Query", padding=10)
        lf.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)

        ttk.Label(lf, text="Query (Ctrl+Enter to search):").pack(anchor="w")
        self._srch_q = tk.Text(lf, width=30, height=5, font=("Helvetica", 12),
                                wrap="word", relief="solid", borderwidth=1)
        self._srch_q.pack(fill="x", pady=(2, 10))
        self._srch_q.bind("<Control-Return>", lambda e: self._do_search())

        mode_row = tk.Frame(lf, bg=self._bg)
        mode_row.pack(fill="x")
        ttk.Label(mode_row, text="Mode:").pack(side="left")
        help_btn(mode_row,
            "Search modes:\n\n"
            "• Top Docs (recommended) — scores and ranks entire documents by "
            "aggregating their best matching passages. Primary sources (FTCP book "
            "chapters, Bowen tapes, Kerr and Papero) are boosted. One result per document. "
            "Best for 'what documents cover X' queries.\n\n"
            "• Semantic (TF-IDF) — finds passages that are conceptually similar "
            "to your query using word-frequency analysis. Good for broad concepts. "
            "Multiple passages from the same document can appear.\n\n"
            "• Keyword — searches for the exact words in your query (plus simple "
            "variants: singular/plural, -ing, -ed). Common English words and "
            "corpus-wide words like 'bowen', 'family', 'theory' are ignored as "
            "they appear everywhere. Use this for specific terms, names, or "
            "phrases not well captured by TF-IDF. One result per document.\n\n"
            "• Both — merges Semantic and Keyword results.\n\n"
            "• Embedding — compares meaning, not words. Each passage and your query "
            "are turned into a vector by a small language model (all-MiniLM-L6-v2), "
            "so 'emotional cutoff' can find a passage about distancing from parents "
            "even if it never uses the word 'cutoff'. Semantic (TF-IDF) is different: "
            "it only matches the words you typed, weighted by how rare they are in the "
            "corpus, so it misses passages that say the same thing in other words but "
            "is precise on Bowen's own terms. Requires embeddings to be built.\n\n"
            "• Hybrid (BM25 + Embedding) — runs two searches and merges them: BM25 "
            "(a word-matching search like Semantic, with scores adjusted for passage "
            "length) finds the exact terms; Embedding finds passages with the same "
            "meaning in other words. Reciprocal Rank Fusion combines the two ranked "
            "lists, so a passage that both rank high comes first. Usually the best "
            "overall. Requires embeddings to be built.\n\n"
            "• Exact phrase — every passage in the corpus that contains the phrase, with "
            "corpus-wide counts and the list of documents (shown in the Preview pane). Not "
            "ranked by relevance or authority: most occurrences first. Match: word = whole "
            "words ('self' does not match 'yourself'); substring = anywhere ('nodal event' "
            "also matches 'nodal events'); regex = a Python regular expression.",
            self._bg).pack(side="left", padx=2)

        modes = [
            ("Top Docs  (1 result per document)", "top-docs"),
            ("Semantic  (TF-IDF)",                "semantic"),
            ("Keyword",                           "keyword"),
            ("Both",                              "both"),
        ]
        if EMBEDDING_AVAILABLE:
            modes.append(("Embedding  (sentence-transformers)", "embedding"))
        if EMBEDDING_AVAILABLE and BM25_AVAILABLE:
            modes.append(("Hybrid  (BM25 + Embedding)",         "hybrid"))
        modes.append(EXACT_SEARCH_MODE)
        for label, val in modes:
            ttk.Radiobutton(lf, text=label, variable=self.srch_mode,
                            value=val).pack(anchor="w")
        ex_row = ttk.Frame(lf)
        ex_row.pack(anchor="w", padx=(20, 0))
        ttk.Label(ex_row, text="Match:").pack(side="left")
        ttk.Combobox(ex_row, textvariable=self._exact_match, values=exact_match.MODES,
                     state="readonly", width=10).pack(side="left", padx=4)
        ttk.Checkbutton(ex_row, text="Case-sensitive",
                        variable=self._exact_case).pack(side="left")

        ttk.Separator(lf).pack(fill="x", pady=8)
        tk.Frame(lf, bg=self._bg).pack()
        row = ttk.Frame(lf)
        row.pack(fill="x")
        ttk.Label(row, text="Results:").pack(side="left")
        ttk.Spinbox(row, from_=1, to=200, textvariable=self.top_k,
                    width=5).pack(side="left", padx=4)

        ttk.Separator(lf).pack(fill="x", pady=(8, 4))
        ttk.Label(lf, text="Author filter:").pack(anchor="w")
        _author_choices = ["All authors"] + all_known_authors()
        self._srch_author_cb = ttk.Combobox(lf, textvariable=self._author_filter,
                                             values=_author_choices, state="readonly", width=26)
        self._srch_author_cb.pack(fill="x", pady=(2, 8))

        ttk.Button(lf, text="Search", style="Accent.TButton",
                   command=self._do_search).pack(fill="x", pady=(0, 4))
        boost_row = ttk.Frame(lf)
        boost_row.pack(anchor="w", pady=(0, 4))
        ttk.Checkbutton(boost_row, text="Authority boost (primary sources ranked higher)",
                        variable=self._use_boost).pack(side="left")
        help_btn(boost_row,
            "This prioritizes Bowen, Kerr, Papero as a source, but does not eliminate other sources.\n\n"
            "Bowen 3×, Kerr and Papero 2×, FSJ articles 1.3×, other named theorists 1.15×. The multiplier moves a result up the ranking (a 3× result in 30th place ranks with an unboosted 10th); it does not multiply the score.",
            self._bg).pack(side="left", padx=(2, 0))

        ttk.Separator(lf).pack(fill="x", pady=6)
        ttk.Label(lf, text="Selection:").pack(anchor="w")
        ttk.Button(lf, text="Select All",
                   command=self._sel_all).pack(fill="x", pady=2)
        ttk.Button(lf, text="Clear",
                   command=self._sel_clear).pack(fill="x", pady=2)

        self._sel_lbl = ttk.Label(lf, text="0 selected", style="Info.TLabel")
        self._sel_lbl.pack(anchor="w", pady=4)

        send_row = ttk.Frame(lf)
        send_row.pack(fill="x", pady=(6, 2))
        ttk.Button(send_row, text="→ Send to Report",
                   style="Accent.TButton",
                   command=self._send_to_report).pack(side="left", fill="x", expand=True)
        help_btn(send_row,
            "Optional: Send selected results to Report.\n\n"
            "You can also skip this and go directly to the Report tab to do a fresh retrieval.\n\n"
            "Use this when you found specific sources you want to highlight or pre-filtered results.",
            self._bg).pack(side="left", padx=(4, 0))

        # ── Right results + preview ──────────────────────────────────────────
        rf = ttk.Frame(f)
        rf.grid(row=0, column=1, sticky="nsew", padx=(4, 8), pady=8)
        rf.columnconfigure(0, weight=1)
        rf.rowconfigure(0, weight=3)
        rf.rowconfigure(1, weight=1)

        # Scrollable results list
        res_lf = ttk.LabelFrame(rf, text="Results", padding=4)
        res_lf.grid(row=0, column=0, sticky="nsew")
        res_lf.columnconfigure(0, weight=1)
        res_lf.rowconfigure(0, weight=1)

        self._canvas = tk.Canvas(res_lf, bg="#fafafa", highlightthickness=0)
        self._canvas.grid(row=0, column=0, sticky="nsew")
        vsb = ttk.Scrollbar(res_lf, orient="vertical",
                             command=self._canvas.yview)
        vsb.grid(row=0, column=1, sticky="ns")
        self._canvas.configure(yscrollcommand=vsb.set)

        self._inner = tk.Frame(self._canvas, bg="#fafafa")
        self._win   = self._canvas.create_window((0, 0), window=self._inner,
                                                   anchor="nw")
        self._inner.bind("<Configure>",
                         lambda e: self._canvas.configure(
                             scrollregion=self._canvas.bbox("all")))
        self._canvas.bind("<Configure>",
                          lambda e: self._canvas.itemconfig(
                              self._win, width=e.width))
        # Mouse wheel
        self._canvas.bind("<MouseWheel>",
                          lambda e: self._canvas.yview_scroll(
                              -1*(e.delta//120), "units"))
        self._canvas.bind("<Button-4>",
                          lambda e: self._canvas.yview_scroll(-1, "units"))
        self._canvas.bind("<Button-5>",
                          lambda e: self._canvas.yview_scroll(1, "units"))

        # Preview pane
        prev_lf = ttk.LabelFrame(rf, text="Preview", padding=4)
        prev_lf.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        prev_lf.columnconfigure(0, weight=1)
        prev_lf.rowconfigure(0, weight=1)

        self._preview = scrolledtext.ScrolledText(
            prev_lf, height=8, wrap="word",
            font=("Helvetica", 11), state="disabled",
            relief="flat", bg="#f8f9fa")
        self._preview.grid(row=0, column=0, sticky="nsew")

    def _do_search(self):
        query = self._srch_q.get("1.0", "end-1c").strip()
        if not query:
            return
        if not self.index.loaded:
            self._set_status("Index not loaded — rebuild it in the Index tab.")
            return

        self._set_status("Searching…")
        mode  = self.srch_mode.get()
        k     = self.top_k.get()
        boost = self._use_boost.get()

        if mode == "exact":
            self._do_exact_search(query, k)
            return
        if mode == "top-docs":
            results = self.index.top_docs_search(query, top_chunks=300, top_docs=k, use_boost=boost)
        elif mode == "semantic":
            results = self.index.semantic_search(query, k, use_boost=boost)
        elif mode == "keyword":
            results = self.index.keyword_search(query, k, use_boost=boost)
        elif mode == "embedding":
            try:
                results = self.index.embedding_search(query, k, use_boost=boost)
            except RuntimeError as e:
                messagebox.showerror("Embedding index required", str(e))
                return
        elif mode == "hybrid":
            try:
                results = self.index.hybrid_search(query, k, use_boost=boost)
            except RuntimeError as e:
                messagebox.showerror("Hybrid search requires embeddings", str(e))
                return
        else:
            results = self.index.combined_search(query, k, use_boost=boost)

        author = self._author_filter.get()
        if author and author != "All authors":
            results = [r for r in results if doc_author(r["doc_name"]) == author]

        self.search_results = results
        # Sync boost setting to Report tab
        self._rpt_use_boost.set(boost)
        self._render_results(results)
        author_tag = f"  ·  {author}" if author and author != "All authors" else ""
        self._set_status(f"{len(results)} results for: \"{query}\"{author_tag}")

    def _do_exact_search(self, needle: str, k: int):
        """Exact phrase search: every containing passage, corpus counts, document list.

        Purpose: show where a phrase occurs across the whole corpus, even when the passage
            list is cut to the Results number or narrowed by the author filter.
        Spec:    docs/spec_exact_match_search_v2.md#E9
        Tests:   test_exact_match.py::TestE9Display (hand-checked in the app)
        """
        match, case = self._exact_match.get(), self._exact_case.get()
        try:
            p = self.index.exact_presence(needle, mode=match, case=case)
            hits = self.index.exact_search(needle, mode=match, case=case)
        except (re.error, ValueError, RuntimeError) as e:
            bad_rx = isinstance(e, re.error)
            self.search_results = []
            self._render_results([])
            messagebox.showerror("Bad regular expression" if bad_rx
                                 else "Exact phrase search failed", str(e))
            self._set_status(f"Bad regular expression: {e}" if bad_rx else str(e))
            return
        results = [{**r, "score": r["hits"],
                    "score_label": f"{r['hits']} hit{'s' if r['hits'] != 1 else ''}",
                    "exact_needle": (needle, match, case)} for r in hits]
        author = self._author_filter.get()
        if author and author != "All authors":
            results = [r for r in results if doc_author(r["doc_name"]) == author]
        filtered = len(results)
        results = results[:k]
        self.search_results = results
        self._render_results(results)

        summary = exact_match.presence_summary(p, needle)
        notes = []
        if author and author != "All authors":
            notes.append(f"{filtered} of the {len(hits)} passages "
                         f"{'is' if filtered == 1 else 'are'} by {author}")
        if len(results) < filtered:
            notes.append(f"showing the first {len(results)} of {filtered} passages "
                         "(raise Results to see more)")
        lines = [summary]
        if notes:
            lines.append("; ".join(notes) + ". The counts above are for the whole corpus.")
        if p["found"]:
            lines += ["", f"Documents containing it ({p['doc_count']}):", ""]
            for d in p["docs"]:
                ocr = "  [scan, OCR]" if d["ocr"] else ""
                lines.append(f"{d['hits']:4d} hit{'s' if d['hits'] != 1 else ' '} in "
                             f"{d['chunks']} passage{'s' if d['chunks'] != 1 else ''}  "
                             f"{d['doc_name']}{ocr}")
                if d["locators"]:
                    lines.append(f"        {'; '.join(d['locators'])}")
        self._preview.config(state="normal")
        self._preview.delete("1.0", "end")
        self._preview.insert("1.0", "\n".join(lines))
        self._preview.config(state="disabled")
        self._set_status(summary + (f"  ·  {'; '.join(notes)}" if notes else ""))

    def _render_results(self, results: list):
        for w in self._inner.winfo_children():
            w.destroy()
        self.checked_vars = []

        if not results:
            ttk.Label(self._inner, text="No results found.",
                      foreground="#9ca3af").pack(padx=10, pady=10)
            self._update_sel_lbl()
            return

        for res in results:
            var = tk.BooleanVar()
            self.checked_vars.append(var)

            card = tk.Frame(self._inner, bg="white", relief="flat",
                            highlightthickness=1,
                            highlightbackground="#e5e7eb")
            card.pack(fill="x", padx=6, pady=3)

            # Top row: checkbox, score badge, doc name
            top = tk.Frame(card, bg="white")
            top.pack(fill="x", padx=8, pady=(6, 2))

            tk.Checkbutton(top, variable=var, bg="white",
                           command=self._update_sel_lbl).pack(side="left")

            score_val = res.get("score", 0)
            if isinstance(score_val, float):          # semantic
                badge_col = ("#16a34a" if score_val > 0.4 else
                             "#ca8a04" if score_val > 0.15 else "#6b7280")
            else:                                     # keyword hits
                badge_col = "#7c3aed"

            tk.Label(top, text=res["score_label"], fg="white",
                     bg=badge_col, font=("Helvetica", 9, "bold"),
                     padx=5, pady=2).pack(side="left", padx=(0, 6))

            mode_badge = res.get("mode", "")
            if mode_badge:
                tk.Label(top, text=mode_badge, fg="#6b7280",
                         font=("Helvetica", 9), bg="white").pack(side="left", padx=2)

            author_label = doc_author(res["doc_name"])
            if author_label != "Unknown":
                tk.Label(top, text=author_label, fg="white",
                         bg="#7c3aed", font=("Helvetica", 9),
                         padx=5, pady=2).pack(side="left", padx=2)

            tk.Label(top, text=res["doc_name"],
                     fg="#1d4ed8", font=("Helvetica", 11, "bold"), bg="white",
                     cursor="hand2", anchor="w", justify="left",
                     wraplength=700).pack(side="left", padx=6, fill="x")

            # Excerpt
            if res.get("exact_needle"):                  # centred on the match
                needle, match, case = res["exact_needle"]
                excerpt = exact_match.snippet(res["text"], needle, match, case)
            else:
                excerpt = res["text"][:220].replace("\n", " ") + "…"
            body = tk.Label(card, text=excerpt, fg="#374151",
                            font=("Helvetica", 10), bg="white",
                            wraplength=760, justify="left", anchor="w")
            body.pack(fill="x", padx=14, pady=(0, 8))

            # Click anywhere on card to preview
            for w in (card, top, body):
                w.bind("<Button-1>", lambda e, r=res: self._show_preview(r))

        self._update_sel_lbl()

    def _show_preview(self, res: dict):
        self._preview.config(state="normal")
        self._preview.delete("1.0", "end")
        header = f"Document: {res['doc_name']}\n{'─'*60}\n\n"
        self._preview.insert("1.0", header + res["text"])
        if res.get("exact_needle"):                      # mark the phrase (spec E9)
            needle, match, case = res["exact_needle"]
            self._preview.tag_configure("exact_hit", background="#fde68a")
            for a, b in exact_match.match_spans(res["text"], needle, match, case):
                self._preview.tag_add("exact_hit", f"1.0 + {len(header) + a} chars",
                                      f"1.0 + {len(header) + b} chars")
        self._preview.config(state="disabled")

    def _sel_all(self):
        for v in self.checked_vars: v.set(True)
        self._update_sel_lbl()

    def _sel_clear(self):
        for v in self.checked_vars: v.set(False)
        self._update_sel_lbl()

    def _update_sel_lbl(self):
        n = sum(1 for v in self.checked_vars if v.get())
        self._sel_lbl.config(text=f"{n} selected")

    def _send_to_report(self):
        chunks = [self.search_results[i]
                  for i, v in enumerate(self.checked_vars) if v.get()]
        if not chunks:
            messagebox.showinfo("No Selection",
                                "Check some results first, then click Send.")
            return
        self._staged_chunks = chunks
        self._nb.select(3)   # jump to Report tab
        self._rpt_staged_lbl.config(
            text=f"{len(chunks)} chunks staged from Search will make up this report ({len(set(c['doc_name'] for c in chunks))} docs)")
        self._set_status(f"Sent {len(chunks)} chunks to Report tab.")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2  —  Index Manager
    # ══════════════════════════════════════════════════════════════════════════

    def _tab_index(self):
        f = ttk.Frame(self._nb)
        self._nb.add(f, text="  Index  ")
        f.columnconfigure(0, weight=1)
        f.rowconfigure(2, weight=1)

        # Controls
        cf = ttk.LabelFrame(f, text="Index Management", padding=12)
        cf.grid(row=0, column=0, sticky="ew", padx=8, pady=8)
        cf.columnconfigure(1, weight=1)

        ttk.Label(cf, text="Source directory:").grid(
            row=0, column=0, sticky="w", padx=(0, 8))
        self._src_var = tk.StringVar(value=str(SOURCE_DIR))
        ttk.Entry(cf, textvariable=self._src_var).grid(
            row=0, column=1, sticky="ew")
        ttk.Button(cf, text="Browse…",
                   command=lambda: self._browse_dir(self._src_var)).grid(
            row=0, column=2, padx=(4, 0))

        ttk.Label(cf, text="Index directory:").grid(
            row=1, column=0, sticky="w", pady=(6, 0), padx=(0, 8))
        self._idx_var = tk.StringVar(value=str(USER_REFS_DIR if getattr(sys, 'frozen', False) else REFS_DIR))
        ttk.Entry(cf, textvariable=self._idx_var).grid(
            row=1, column=1, sticky="ew", pady=(6, 0))
        ttk.Button(cf, text="Browse…",
                   command=lambda: self._browse_dir(self._idx_var)).grid(
            row=1, column=2, padx=(4, 0), pady=(6, 0))

        ttk.Label(cf, text="Transcripts directory:").grid(
            row=2, column=0, sticky="w", pady=(6, 0), padx=(0, 8))
        self._trans_var = tk.StringVar(
            value=str(Path.home() / "transcripts" / "projects"))
        ttk.Entry(cf, textvariable=self._trans_var).grid(
            row=2, column=1, sticky="ew", pady=(6, 0))
        ttk.Button(cf, text="Browse…",
                   command=lambda: self._browse_dir(self._trans_var)).grid(
            row=2, column=2, padx=(4, 0), pady=(6, 0))

        btn_row = tk.Frame(cf, bg=self._bg)
        btn_row.grid(row=3, column=0, columnspan=3, pady=(12, 4))
        ttk.Button(btn_row, text="Reload Index",
                   command=lambda: threading.Thread(
                       target=self._bg_load_index, daemon=True).start()
                   ).pack(side="left", padx=4)
        ttk.Button(btn_row, text="Import Transcripts",
                   command=self._import_transcripts).pack(side="left", padx=4)
        ttk.Button(btn_row, text="Import + Rebuild",
                   style="Accent.TButton",
                   command=self._import_and_rebuild).pack(side="left", padx=4)
        ttk.Button(btn_row, text="Rebuild Index  (all .txt + .pdf)",
                   command=self._rebuild_index).pack(side="left", padx=4)
        if EMBEDDING_AVAILABLE:
            ttk.Button(btn_row, text="Build Embeddings",
                       command=self._build_embeddings).pack(side="left", padx=4)

        self._idx_stat_lbl = ttk.Label(cf, text="", style="Info.TLabel")
        self._idx_stat_lbl.grid(row=4, column=0, columnspan=3, sticky="w")

        # Progress bar
        self._progress = ttk.Progressbar(f, mode="indeterminate")
        self._progress.grid(row=1, column=0, sticky="ew", padx=8)

        # Build log
        lf = ttk.LabelFrame(f, text="Build Log", padding=6)
        lf.grid(row=2, column=0, sticky="nsew", padx=8, pady=(4, 8))
        lf.columnconfigure(0, weight=1)
        lf.rowconfigure(0, weight=1)

        self._build_log = scrolledtext.ScrolledText(
            lf, height=18, font=("Courier", 11),
            state="disabled", bg="#1e1e2e", fg="#a6e3a1",
            insertbackground="white", relief="flat")
        self._build_log.grid(row=0, column=0, sticky="nsew")

    def _browse_dir(self, var: tk.StringVar):
        d = filedialog.askdirectory(initialdir=var.get())
        if d:
            var.set(d)

    def _bg_load_index(self):
        try:
            refs = Path(self._idx_var.get()) if hasattr(self, "_idx_var") else REFS_DIR
            # Fall back to bundled index if the user refs dir has no index yet
            if not (refs / "chunk_metadata.json").exists() and refs != REFS_DIR:
                refs = REFS_DIR
            stats = self.index.load(refs)
            self.root.after(0, self._on_index_loaded, stats)
        except Exception as e:
            self.root.after(0, self._on_index_error, str(e))

    def _on_index_loaded(self, stats: dict):
        msg = f"✓  {stats['documents']} documents  ·  {stats['chunks']:,} chunks"
        if stats.get("embeddings"):
            msg += "  ·  embeddings loaded"
        elif EMBEDDING_AVAILABLE:
            msg += "  ·  no embeddings (Build Embeddings to enable)"
        self.index_stats.set(msg)
        if hasattr(self, "_idx_stat_lbl"):
            self._idx_stat_lbl.config(text=msg)
        self._set_status("Index loaded.")
        self._log(f"[{_ts()}] Index loaded: {msg}\n")
        if not stats.get("embeddings"):
            # "hybrid" was the default because the libraries are installed, but without a
            # loaded embedding matrix it raises on the first query: fall back and say so.
            if self.srch_mode.get() in ("hybrid", "embedding"):
                self.srch_mode.set("top-docs")
            if hasattr(self, "_rpt_mode") and self._rpt_mode.get() in ("hybrid", "embedding"):
                self._rpt_mode.set("top-docs (recommended)")
            self._log("  No embedding matrix loaded: search and report default to top-docs.\n")

    def _on_index_error(self, err: str):
        self.index_stats.set(f"⚠  {err}")
        self._set_status(f"Index error: {err}")
        if hasattr(self, "_idx_stat_lbl"):
            self._idx_stat_lbl.config(text=f"⚠  {err}")
        self._log(f"[{_ts()}] ERROR: {err}\n")

    def _rebuild_index(self):
        src = self._src_var.get()
        out = self._idx_var.get()
        if not Path(src).is_dir():
            messagebox.showerror("Error", f"Source directory not found:\n{src}")
            return

        self._log(f"\n[{_ts()}] Starting rebuild…\n  Source: {src}\n  Output: {out}\n\n")
        self._progress.start(10)
        self._set_status("Rebuilding index…")

        def _work():
            import builtins
            _orig_print = builtins.print
            try:
                def _gui_print(*args, **kwargs):
                    self.root.after(0, self._log, " ".join(str(a) for a in args) + "\n")
                builtins.print = _gui_print

                spec = importlib.util.spec_from_file_location("build_index", str(BUILD_PY))
                bi   = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(bi)

                # log= is called at run time, so it reaches the GUI log (a `log=print`
                # default would be bound to the real print before it is patched).
                bi.build(src, out, config_dir=BASE_DIR, log=lambda m: print(m))
                self.root.after(0, self._on_rebuild_done)
            except Exception as e:
                self.root.after(0, self._log, f"\n[EXCEPTION] {e}\n")
                self.root.after(0, self._progress.stop)
                self.root.after(0, self._set_status, "Rebuild failed.")
            finally:
                builtins.print = _orig_print

        threading.Thread(target=_work, daemon=True).start()

    def _import_transcripts(self, then_rebuild=False):
        """Run process_transcripts.py to copy formatted transcripts into source_files/."""
        trans_dir = self._trans_var.get()
        src_dir   = self._src_var.get()

        if not Path(trans_dir).is_dir():
            messagebox.showerror("Error", f"Transcripts directory not found:\n{trans_dir}")
            return
        if not TRANSCRIPTS_PY.exists():
            messagebox.showerror("Error", f"process_transcripts.py not found at:\n{TRANSCRIPTS_PY}")
            return

        self._log(f"\n[{_ts()}] Importing transcripts…\n"
                  f"  From: {trans_dir}\n  To:   {src_dir}\n\n")
        self._progress.start(10)
        self._set_status("Importing transcripts…")

        def _work():
            import builtins
            _orig_print = builtins.print
            try:
                def _gui_print(*args, **kwargs):
                    self.root.after(0, self._log, " ".join(str(a) for a in args) + "\n")
                builtins.print = _gui_print

                spec = importlib.util.spec_from_file_location("process_transcripts", str(TRANSCRIPTS_PY))
                pt   = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(pt)

                old_argv = sys.argv
                sys.argv = [
                    "process_transcripts.py",
                    "--transcripts-dir", trans_dir,
                    "--source-dir", src_dir,
                ]
                try:
                    pt.main()
                finally:
                    sys.argv = old_argv

                if then_rebuild:
                    self.root.after(0, self._log, f"\n[{_ts()}] Import done. Starting rebuild…\n\n")
                    self.root.after(0, self._rebuild_index)
                else:
                    self.root.after(0, self._progress.stop)
                    self.root.after(0, self._set_status, "Import complete.")
                    self.root.after(0, self._log, f"\n[{_ts()}] Import complete.\n")
            except SystemExit:
                pass  # argparse calls sys.exit(0) on --help; treat as success
            except Exception as e:
                self.root.after(0, self._log, f"\n[EXCEPTION] {e}\n")
                self.root.after(0, self._progress.stop)
                self.root.after(0, self._set_status, "Import failed.")
            finally:
                builtins.print = _orig_print

        threading.Thread(target=_work, daemon=True).start()

    def _import_and_rebuild(self):
        """Import transcripts then immediately rebuild the full index."""
        self._import_transcripts(then_rebuild=True)

    def _on_rebuild_done(self):
        self._progress.stop()
        self._log(f"\n[{_ts()}] Rebuild complete. Reloading index…\n")
        threading.Thread(target=self._bg_load_index, daemon=True).start()

    def _build_embeddings(self):
        if not self.index.loaded:
            messagebox.showerror("Error", "Load the index first.")
            return
        out = Path(self._idx_var.get())
        self._log(f"\n[{_ts()}] Building embedding index…\n")
        self._progress.start(10)
        self._set_status("Building embeddings…")

        def _work():
            try:
                n = self.index.build_embeddings(
                    out,
                    log_fn=lambda msg: self.root.after(0, self._log, msg)
                )
                self.root.after(0, self._progress.stop)
                self.root.after(0, self._set_status, f"Embeddings built ({n:,} chunks).")
                self.root.after(0, self._log, f"[{_ts()}] Done — {n:,} embeddings.\n")
                # Refresh the index stats label to reflect embeddings now loaded
                msg = self.index_stats.get().split("  ·  no embeddings")[0]
                msg += "  ·  embeddings loaded"
                self.root.after(0, self.index_stats.set, msg)
                if hasattr(self, "_idx_stat_lbl"):
                    self.root.after(0, self._idx_stat_lbl.config, {"text": msg})
            except Exception as e:
                self.root.after(0, self._log, f"\n[EXCEPTION] {e}\n")
                self.root.after(0, self._progress.stop)
                self.root.after(0, self._set_status, "Embedding build failed.")

        threading.Thread(target=_work, daemon=True).start()

    def _log(self, text: str):
        if not hasattr(self, "_build_log"):
            return
        self._build_log.config(state="normal")
        self._build_log.insert("end", text)
        self._build_log.see("end")
        self._build_log.config(state="disabled")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3  —  LLM Settings
    # ══════════════════════════════════════════════════════════════════════════

    def _tab_llm(self):
        f = ttk.Frame(self._nb)
        self._nb.add(f, text="  LLM Settings  ")
        f.columnconfigure(0, weight=1)

        # Provider
        pf = ttk.LabelFrame(f, text="Provider", padding=12)
        pf.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 4))

        ttk.Radiobutton(pf, text="OpenAI  (GPT-6)",
                        variable=self.provider, value="openai",
                        command=self._toggle_provider).pack(anchor="w", pady=2)
        ttk.Radiobutton(pf, text="Claude  (Anthropic API)",
                        variable=self.provider, value="claude",
                        command=self._toggle_provider).pack(anchor="w", pady=2)
        ttk.Radiobutton(pf, text="Ollama  (local · Qwen / Llama / Mistral / …)",
                        variable=self.provider, value="ollama",
                        command=self._toggle_provider).pack(anchor="w", pady=2)
        ttk.Radiobutton(pf, text="DeepSeek  (cheap · fast)",
                        variable=self.provider, value="deepseek",
                        command=self._toggle_provider).pack(anchor="w", pady=2)

        # OpenAI
        self._openai_pane = ttk.LabelFrame(f, text="OpenAI Settings", padding=12)
        self._openai_pane.grid(row=1, column=0, sticky="ew", padx=8, pady=4)
        self._openai_pane.columnconfigure(1, weight=1)

        ttk.Label(self._openai_pane, text="API Key:").grid(
            row=0, column=0, sticky="w", padx=(0, 8))
        self._oai_key_entry = ttk.Entry(self._openai_pane, textvariable=self.openai_key,
                                         show="•", width=55)
        self._oai_key_entry.grid(row=0, column=1, sticky="ew")
        ttk.Button(self._openai_pane, text="Show/Hide",
                   command=lambda: self._oai_key_entry.config(
                       show="" if self._oai_key_entry["show"] == "•" else "•")
                   ).grid(row=0, column=2, padx=4)

        ttk.Label(self._openai_pane, text="Model:").grid(
            row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Combobox(self._openai_pane, textvariable=self.openai_mdl,
                     values=self._openai_models, width=25).grid(
            row=1, column=1, sticky="w", pady=(8, 0))

        # Claude
        self._claude_pane = ttk.LabelFrame(f, text="Claude Settings", padding=12)
        self._claude_pane.grid(row=1, column=0, sticky="ew", padx=8, pady=4)
        self._claude_pane.columnconfigure(1, weight=1)

        ttk.Label(self._claude_pane, text="API Key:").grid(
            row=0, column=0, sticky="w", padx=(0, 8))
        self._key_entry = ttk.Entry(self._claude_pane, textvariable=self.claude_key,
                                     show="•", width=55)
        self._key_entry.grid(row=0, column=1, sticky="ew")
        ttk.Button(self._claude_pane, text="Show/Hide",
                   command=self._toggle_key).grid(row=0, column=2, padx=4)

        ttk.Label(self._claude_pane, text="Model:").grid(
            row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Combobox(self._claude_pane, textvariable=self.claude_mdl,
                     values=self._claude_models, width=35).grid(
            row=1, column=1, sticky="w", pady=(8, 0))
        ttk.Button(self._claude_pane, text="Save to .env",
                   command=self._save_dotenv).grid(row=2, column=1, sticky="w", pady=(10, 0))

        # Ollama
        self._ollama_pane = ttk.LabelFrame(f, text="Ollama Settings", padding=12)
        self._ollama_pane.grid(row=2, column=0, sticky="ew", padx=8, pady=4)
        self._ollama_pane.columnconfigure(1, weight=1)

        ttk.Label(self._ollama_pane, text="Server URL:").grid(
            row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Entry(self._ollama_pane, textvariable=self.ollama_url,
                  width=40).grid(row=0, column=1, sticky="w")

        ttk.Label(self._ollama_pane, text="Model:").grid(
            row=1, column=0, sticky="w", pady=(8, 0))
        self._ollama_combo = ttk.Combobox(
            self._ollama_pane, textvariable=self.ollama_mdl,
            values=OLLAMA_MODELS, width=32)
        self._ollama_combo.grid(row=1, column=1, sticky="w", pady=(8, 0))
        ttk.Button(self._ollama_pane, text="Fetch Available",
                   command=self._fetch_ollama).grid(
            row=1, column=2, padx=4, pady=(8, 0))

        # DeepSeek
        self._deepseek_pane = ttk.LabelFrame(f, text="DeepSeek Settings", padding=12)
        self._deepseek_pane.grid(row=2, column=0, sticky="ew", padx=8, pady=4)
        self._deepseek_pane.columnconfigure(1, weight=1)

        ttk.Label(self._deepseek_pane, text="API Key:").grid(
            row=0, column=0, sticky="w", padx=(0, 8))
        self._ds_key_entry = ttk.Entry(self._deepseek_pane, textvariable=self.deepseek_key,
                                        show="•", width=55)
        self._ds_key_entry.grid(row=0, column=1, sticky="ew")
        ttk.Button(self._deepseek_pane, text="Show/Hide",
                   command=lambda: self._ds_key_entry.config(
                       show="" if self._ds_key_entry["show"] == "•" else "•")
                   ).grid(row=0, column=2, padx=4)

        ttk.Label(self._deepseek_pane, text="Model:").grid(
            row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Combobox(self._deepseek_pane, textvariable=self.deepseek_mdl,
                     values=DEEPSEEK_MODELS, width=25).grid(
            row=1, column=1, sticky="w", pady=(8, 0))

        # System prompt
        sp = ttk.LabelFrame(f, text="System Prompt (used for all LLM calls)", padding=10)
        sp.grid(row=3, column=0, sticky="ew", padx=8, pady=4)
        sp.columnconfigure(0, weight=1)

        self._sys_prompt = tk.Text(sp, height=5, font=("Helvetica", 11),
                                    wrap="word", relief="solid", borderwidth=1)
        self._sys_prompt.pack(fill="x")
        self._sys_prompt.insert("1.0", SYSTEM_PROMPT)

        # Test
        tf = ttk.Frame(f)
        tf.grid(row=4, column=0, sticky="w", padx=8, pady=(12, 0))
        ttk.Button(tf, text="Test Connection",
                   command=self._test_llm).pack(side="left")
        self._test_lbl = ttk.Label(tf, text="", width=70)
        self._test_lbl.pack(side="left", padx=10)

        self._toggle_provider()

    def _toggle_provider(self):
        p = self.provider.get()
        self._openai_pane.grid()   if p == "openai"    else self._openai_pane.grid_remove()
        self._claude_pane.grid()   if p == "claude"    else self._claude_pane.grid_remove()
        self._ollama_pane.grid()   if p == "ollama"    else self._ollama_pane.grid_remove()
        self._deepseek_pane.grid() if p == "deepseek"  else self._deepseek_pane.grid_remove()

    def _toggle_key(self):
        self._key_entry.config(
            show="" if self._key_entry["show"] == "•" else "•")

    def _fetch_ollama(self):
        models = self.llm.list_ollama_models(self.ollama_url.get())
        if models:
            self._ollama_combo["values"] = models
            self._test_lbl.config(text=f"✓ Found {len(models)} models.",
                                   foreground="green")
        else:
            self._test_lbl.config(text="No models found. Is Ollama running?",
                                   foreground="red")

    def _test_llm(self):
        self._test_lbl.config(text="Testing…", foreground="#6b7280")
        self.root.update_idletasks()

        def _work():
            try:
                sys_p = self._get_system_prompt()
                p = self.provider.get()
                if p == "openai":
                    r = self.llm.call_openai(
                        "Reply with exactly: OK",
                        self.openai_key.get(), self.openai_mdl.get(), sys_p)
                elif p == "claude":
                    r = self.llm.call_claude(
                        "Reply with exactly: OK",
                        self.claude_key.get(), self.claude_mdl.get(), sys_p)
                elif p == "deepseek":
                    r = self.llm.call_deepseek(
                        "Reply with exactly: OK",
                        self.deepseek_key.get(), self.deepseek_mdl.get(), sys_p)
                else:
                    r = self.llm.call_ollama(
                        "Reply with exactly: OK",
                        self.ollama_url.get(), self.ollama_mdl.get(), sys_p)
                self.root.after(0, self._add_tokens,
                                estimate_tokens(sys_p + "Reply with exactly: OK" + (r or "")))
                if not (r or "").strip():
                    raise RuntimeError("connected, but the model returned no text (its token budget went to thinking). Try again or ask a shorter question.")
                self.root.after(0, self._test_lbl.config,
                                {"text": f"✓  {r[:80]}", "foreground": "green"})
            except Exception as e:
                self.root.after(0, self._test_lbl.config,
                                {"text": f"✗  {e}", "foreground": "red"})

        threading.Thread(target=_work, daemon=True).start()

    def _get_system_prompt(self) -> str:
        if hasattr(self, "_sys_prompt"):
            return self._sys_prompt.get("1.0", "end-1c").strip()
        return SYSTEM_PROMPT

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 4  —  Report Generator
    # ══════════════════════════════════════════════════════════════════════════

    def _tab_report(self):
        f = ttk.Frame(self._nb)
        self._nb.add(f, text="  Report Generator  ")
        f.columnconfigure(0, weight=1)
        f.rowconfigure(2, weight=1)

        # Query controls
        qf = ttk.LabelFrame(f, text="Report Query", padding=12)
        qf.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 4))
        qf.columnconfigure(1, weight=1)

        ttk.Label(qf, text="Topic / Question:").grid(
            row=0, column=0, sticky="nw", padx=(0, 10))
        self._rpt_q = tk.Text(qf, height=3, font=("Helvetica", 12),
                               wrap="word", relief="solid", borderwidth=1)
        self._rpt_q.grid(row=0, column=1, columnspan=4, sticky="ew")
        ex = ('e.g. "Provide a list of documents on nodal events and generate a '
              'report on this concept"')
        ttk.Label(qf, text=ex, foreground="#9ca3af",
                  font=("Helvetica", 10)).grid(
            row=1, column=1, columnspan=4, sticky="w", pady=(2, 6))

        # Row 2 — Retrieve top + mode
        r2 = tk.Frame(qf, bg=self._bg)
        r2.grid(row=2, column=0, columnspan=5, sticky="w", pady=4)

        ttk.Label(r2, text="Retrieve top:").pack(side="left")
        self._rpt_k = tk.IntVar(value=30)
        ttk.Spinbox(r2, from_=5, to=150, textvariable=self._rpt_k,
                    width=6).pack(side="left", padx=(4, 0))
        help_btn(r2,
            "How many source documents to pull into the report.\n\n"
            "Higher = more breadth and more source material for the LLM to draw on, "
            "but the prompt grows larger and generation takes longer.\n\n"
            "Recommended: 20–40 for most topics. Use 50+ for broad surveys.",
            self._bg).pack(side="left", padx=(2, 16))

        ttk.Label(r2, text="Mode:").pack(side="left")
        self._rpt_mode = tk.StringVar(
            value="hybrid" if (EMBEDDING_AVAILABLE and BM25_AVAILABLE)
            else "top-docs (recommended)")
        _rpt_modes = ["top-docs (recommended)", "semantic", "keyword", "both"]
        if EMBEDDING_AVAILABLE:
            _rpt_modes.append("embedding")
        if EMBEDDING_AVAILABLE and BM25_AVAILABLE:
            _rpt_modes.append("hybrid")
        ttk.Combobox(r2, textvariable=self._rpt_mode,
                     values=_rpt_modes,
                     width=22).pack(side="left", padx=(4, 0))
        help_btn(r2,
            "How documents are retrieved and ranked:\n\n"
            "• top-docs (recommended) — fetches 300 chunks, scores each document by "
            "aggregating its best chunks, then picks the top N documents. "
            "Bowen, Kerr and Papero are boosted. Best for most queries.\n\n"
            "• semantic — TF-IDF cosine similarity. Good for conceptual queries.\n\n"
            "• keyword — counts exact word matches. Good for proper names or "
            "specific terms not captured by TF-IDF.\n\n"
            "• both — merges semantic and keyword results.",
            self._bg).pack(side="left", padx=2)
        boost_r2 = ttk.Frame(r2, style='TFrame')
        boost_r2.pack(side="left", padx=(16, 0))
        ttk.Checkbutton(boost_r2, text="Authority boost",
                        variable=self._rpt_use_boost).pack(side="left")
        help_btn(boost_r2,
            "This prioritizes Bowen, Kerr, Papero as a source, but does not eliminate other sources.\n\n"
            "Bowen 3×, Kerr and Papero 2×, FSJ articles 1.3×, other named theorists 1.15×. The multiplier moves a result up the ranking (a 3× result in 30th place ranks with an unboosted 10th); it does not multiply the score.",
            self._bg).pack(side="left", padx=(2, 0))

        # Row 3 — Target length + chunks per source
        r3 = tk.Frame(qf, bg=self._bg)
        r3.grid(row=3, column=0, columnspan=5, sticky="w", pady=4)

        ttk.Label(r3, text="Target length:").pack(side="left")
        self._rpt_words = tk.IntVar(value=2000)
        ttk.Spinbox(r3, from_=500, to=10000, increment=500,
                    textvariable=self._rpt_words, width=7).pack(side="left", padx=(4, 0))
        ttk.Label(r3, text=" words").pack(side="left")
        help_btn(r3,
            "The minimum number of words the LLM is instructed to write.\n\n"
            "• 1000–1500 — concise overview\n"
            "• 2000–3000 — standard scholarly report (recommended)\n"
            "• 4000–5000 — in-depth treatment with extensive quotation\n"
            "• 6000+ — comprehensive literature review\n\n"
            "Note: actual output depends on how much relevant source material exists. "
            "If the sources are thin on a topic the model will flag gaps rather than pad.",
            self._bg).pack(side="left", padx=(2, 20))

        ttk.Label(r3, text="Chunks per source:").pack(side="left")
        self._rpt_chunks_per_doc = tk.IntVar(value=5)
        ttk.Spinbox(r3, from_=1, to=20, textvariable=self._rpt_chunks_per_doc,
                    width=4).pack(side="left", padx=(4, 0))
        help_btn(r3,
            "Controls the context window around each retrieved passage.\n\n"
            "Each chunk is ~1500 characters (~250 words) of the original text.\n\n"
            "The value sets the total span: the best-matching chunk plus "
            "neighbouring chunks before and after it from the same document, "
            "so you get the full surrounding argument — not just the sentence "
            "that matched the query.\n\n"
            "• 1 — matched chunk only\n"
            "• 3 — matched chunk ± 1 neighbour (~750 words per source)\n"
            "• 5 — matched chunk ± 2 neighbours (~1250 words per source)\n"
            "• 7 — matched chunk ± 3 neighbours (~1750 words per source)\n\n"
            "Recommended: 5–7 for rich reports. Higher values increase prompt "
            "size and may slow generation on local (Ollama) models.",
            self._bg).pack(side="left", padx=2)

        ttk.Label(r3, text="Citation style:").pack(side="left", padx=(20, 0))
        self._citation_style = tk.StringVar(
            value=citations.normalize_style(
                os.environ.get("CITATION_STYLE", citations.DEFAULT_STYLE)))
        ttk.Combobox(r3, textvariable=self._citation_style,
                     values=citations.STYLES, width=11,
                     state="readonly").pack(side="left", padx=(4, 0))
        help_btn(r3,
            "Citation style for the report's References list and in-text citations.\n\n"
            "• APA / MLA / Chicago / Harvard — author–date or author–page, e.g. (Bowen, 1978)\n"
            "• Vancouver — numbered, e.g. [1]\n\n"
            "Full references use the data in sources.yml. Unverified or missing "
            "fields are shown honestly (e.g. 'n.d.') and never invented. Run "
            "seed_sources.py to create sources.yml, then verify the works you cite.",
            self._bg).pack(side="left", padx=2)

        self._rpt_staged_lbl = ttk.Label(qf, text="", style="Info.TLabel")
        self._rpt_staged_lbl.grid(row=4, column=1, columnspan=4, sticky="w",
                                   pady=(4, 0))

        btn_row = tk.Frame(qf, bg=self._bg)
        btn_row.grid(row=5, column=0, columnspan=5, pady=(10, 0))
        ttk.Button(btn_row, text="Generate Report",
                   style="Accent.TButton",
                   command=self._generate_report).pack(side="left", padx=4)
        ttk.Button(btn_row, text="Show chunks used",
                   command=self._show_rpt_context).pack(side="left", padx=4)
        ttk.Button(btn_row, text="Clear staged chunks",
                   command=self._clear_staged).pack(side="left", padx=4)
        ttk.Button(btn_row, text="Save (.md / .docx / .pdf)",
                   command=self._save_report).pack(side="left", padx=4)
        ttk.Button(btn_row, text="Copy to Clipboard",
                   command=self._copy_report).pack(side="left", padx=4)

        # Quick-reference preview of documents being used (appears in report at end)
        rf = ttk.LabelFrame(f, text="Documents Used  (preview — full list appears at end of report)", padding=6)
        rf.grid(row=1, column=0, sticky="ew", padx=8, pady=(4, 0))
        rf.columnconfigure(0, weight=1)

        self._ref_box = scrolledtext.ScrolledText(
            rf, height=5, font=("Helvetica", 11), wrap="word",
            state="disabled", relief="flat", bg="#f8f9fa")
        self._ref_box.grid(row=0, column=0, sticky="ew")

        # Report output
        out_f = ttk.LabelFrame(f, text="Report Output  (Markdown)", padding=6)
        out_f.grid(row=2, column=0, sticky="nsew", padx=8, pady=(4, 8))
        out_f.columnconfigure(0, weight=1)
        out_f.rowconfigure(0, weight=1)

        self._rpt_out = scrolledtext.ScrolledText(
            out_f, font=("Courier", 12), wrap="word",
            relief="flat", bg="#f8f9fa")
        self._rpt_out.grid(row=0, column=0, sticky="nsew")

    def _clear_staged(self):
        self._staged_chunks = []
        self._rpt_staged_lbl.config(text="")

    def _gather_chunks(self, query: str) -> list:
        """If staged chunks exist, use only those. Otherwise, retrieve fresh."""
        if not self.index.loaded:
            raise RuntimeError("Index not loaded.")

        # If user staged chunks, use ONLY those (don't retrieve fresh)
        if self._staged_chunks:
            return self._staged_chunks

        # Otherwise, retrieve fresh chunks based on query
        mode      = self._rpt_mode.get()
        k         = self._rpt_k.get()
        use_boost = self._rpt_use_boost.get()

        if "top-docs" in mode:
            return self.index.top_docs_search(query, top_chunks=300, top_docs=k, use_boost=use_boost)
        elif mode == "semantic":
            return self.index.semantic_search(query, k, use_boost=use_boost)
        elif mode == "keyword":
            return self.index.keyword_search(query, k, use_boost=use_boost)
        elif mode == "embedding":
            return self.index.embedding_search(query, k, use_boost=use_boost)
        elif mode == "hybrid":
            return self.index.hybrid_search(query, k, use_boost=use_boost)
        else:
            return self.index.combined_search(query, k, use_boost=use_boost)

    def _generate_report(self):
        query = self._rpt_q.get("1.0", "end-1c").strip()
        if not query:
            messagebox.showinfo("Empty Query", "Enter a topic or question.")
            return

        # Gather chunks
        try:
            chunks = self._gather_chunks(query)
        except RuntimeError as e:
            messagebox.showerror("Error", str(e))
            return

        # Exact-match guard (spec E6/E8). Hand-staged excerpts are used as staged.
        staged = bool(self._staged_chunks)
        try:
            chunks, _, ex_reason, ex_presence = exact_match.exact_guard(
                self.index, query, chunks,
                k=len(chunks) if staged else self._rpt_k.get(), union=not staged)
        except (ValueError, RuntimeError) as e:
            messagebox.showerror("Exact-match check failed", str(e))
            return

        if not chunks:
            messagebox.showinfo("No Results", "No relevant chunks found.")
            return

        # Build reference list (grouped by doc)
        docs: dict[str, list] = {}
        cpd = self._rpt_chunks_per_doc.get()
        window = max(0, (cpd - 1) // 2)   # e.g. cpd=6 → window=2 → 5 chunks

        for c in chunks:
            chunk_id = c.get("id")
            if chunk_id is not None and hasattr(self.index, "_doc_chunk_ids"):
                expanded = self.index.get_context_window(chunk_id, window=window)
            else:
                expanded = [c["text"]]
            # Deduplicate: only add texts not already in the list
            existing = set(docs.get(c["doc_name"], []))
            for t in expanded:
                if t not in existing:
                    docs.setdefault(c["doc_name"], []).append(t)
                    existing.add(t)

        # Show reference list
        # Assign stable reference numbers (sorted for determinism)
        ref_map = {name: i + 1 for i, name in enumerate(sorted(docs))}

        # Page per document, but ONLY when the retrieved chunks for that doc resolve to
        # a SINGLE page — otherwise a page locator would be confidently wrong (a doc's
        # retrieved chunks span several pages). Ambiguous → no page; the model cites
        # without a locator rather than with a made-up one.
        doc_pages: dict = {}
        for c in chunks:
            p = c.get("page")
            if p is not None:
                doc_pages.setdefault(c["doc_name"], set()).add(p)
        doc_page = {dn: next(iter(ps)) for dn, ps in doc_pages.items() if len(ps) == 1}
        # Deterministic bibliographic record per cited number (sources.yml → filename fallback).
        num_to_record = {ref_map[dn]: citations.record_for_doc(dn, SOURCES, doc_author)
                         for dn in docs}

        # Spec E8: counted over the text actually sent (chunks plus their context window).
        verification = exact_match.verification_block(
            ex_presence, [t for texts in docs.values() for t in texts], ex_reason,
            note=("These excerpts were hand-staged on the Search tab; no exact-match "
                  "passages were added." if staged else ""))
        refs_numbered = verification + "\n\n" + "\n".join(
            f"{num}. {name}" for name, num in sorted(ref_map.items(), key=lambda x: x[1]))
        self._ref_box.config(state="normal")
        self._ref_box.delete("1.0", "end")
        self._ref_box.insert("1.0", refs_numbered)
        self._ref_box.config(state="disabled")

        # Build context with numbered headers so the LLM can cite by number
        context_parts = []
        for doc_name, texts in docs.items():
            num     = ref_map[doc_name]
            combined = "\n…\n".join(texts)
            page_hdr = f" (p. {doc_page[doc_name]})" if doc_name in doc_page else ""
            context_parts.append(f"### [[{num}]] {doc_name}{page_hdr}\n{combined}")
        context = "\n\n---\n\n".join(context_parts)
        self._last_rpt_context = context

        # Source list handed to the model — [[N]] so citations can't collide with the
        # single brackets that appear inside quoted source text.
        refs_md   = "\n".join(
            f"[[{num}]] {name}" for name, num in sorted(ref_map.items(), key=lambda x: x[1]))
        target_wc = self._rpt_words.get()

        prompt = f"""{verification}

---

Write a comprehensive report on the following topic using ONLY the source excerpts provided below.

**Topic / Question:** {query}

---

## SOURCE EXCERPTS ({len(docs)} documents)

{context}

---

## STRICT INSTRUCTIONS

- **Use only the excerpts above.** Do not add any information from outside these sources.
- **Do not infer, assume, or extrapolate.** If the sources do not explicitly address a point, write: "The provided sources do not address this point."
- **Every factual claim must be cited** immediately after the claim using the reference number in DOUBLE brackets, e.g. [[1]] or [[3]]. To cite several sources at once, group them: [[1, 3]]. Always use double brackets so citations are never confused with bracketed numbers inside quoted source text. Use the numbers shown in the source headers above — do NOT use document names.
- **When you quote a specific passage** and that source's header shows a page (e.g. "(p. 45)"), cite it as [[N, p. 45]]. If no page is shown, just use [[N]]. Do not invent page numbers.
- **Do not paraphrase without attribution.** If you summarise a source's position, cite it by number.
- If sources disagree or use different language for the same idea, quote both and note the difference — do not resolve it yourself.
- Write at least {target_wc} words total. Develop each section fully using evidence from the excerpts.

## REPORT STRUCTURE

Produce a well-structured Markdown report with this structure:

### 1. Executive Summary (300–500 words)
A concise overview of the topic drawing from the sources. Mention key themes, major concepts, and main findings. This should give the reader a complete but brief understanding of the topic.

### 2. Full Report
Develop the topic in depth with these sections:

1. **Introduction & Definition** — what do the sources say this concept is?
2. **Theoretical Foundations** — how do the sources describe its origins and place in Bowen theory?
3. **Key Dimensions** — what distinct aspects or components do the sources identify?
4. **Relationship to Other Bowen Concepts** — what connections do the sources explicitly draw?
5. **Clinical Presentation** — how do the sources describe this appearing in families or individuals?
6. **Clinical Implications & Therapeutic Approach** — what do the sources say about working with this clinically?
7. **Direct Quotations & Illustrations** — include key verbatim or near-verbatim passages from the sources
8. **Gaps & Limitations** — what does this topic lack coverage on in the provided sources?

**IMPORTANT: Do NOT include a References section in your output.** The reference list will be appended automatically. Just use [[1]], [[2]], etc. (double brackets) for inline citations throughout your report, using the numbers from the source list below.

Use Markdown headings (##, ###), bullet lists where appropriate, and **bold** for key terms from the sources.

## Source numbers (for inline citations only — do NOT reproduce this list in your output)
{refs_md}
"""

        # Clear output area
        self._rpt_out.delete("1.0", "end")
        self._rpt_out.insert("1.0",
            f"# Generating report…\n_Topic: {query}_\n_Sources: {len(docs)} documents_\n\n"
            "_The model reads all the sources before it starts writing — the first output can "
            "take up to a minute. Please wait…_\n\n")
        self._set_status("Generating report… (analyzing sources — up to a minute)")
        self._last_report = ""

        def _on_token(t: str):
            self.root.after(0, self._append_rpt, t)

        def _work():
            try:
                sys_p = self._get_system_prompt()
                p = self.provider.get()
                if p == "openai":
                    if not self.openai_key.get():
                        raise RuntimeError("OpenAI API key not set — go to LLM Settings.")
                    result = self.llm.call_openai(
                        prompt, self.openai_key.get(),
                        self.openai_mdl.get(), sys_p, _on_token)
                elif p == "claude":
                    if not self.claude_key.get():
                        raise RuntimeError("Claude API key not set — go to LLM Settings.")
                    result = self.llm.call_claude(
                        prompt, self.claude_key.get(),
                        self.claude_mdl.get(), sys_p, _on_token)
                elif p == "deepseek":
                    if not self.deepseek_key.get():
                        raise RuntimeError("DeepSeek API key not set — go to LLM Settings.")
                    result = self.llm.call_deepseek(
                        prompt, self.deepseek_key.get(),
                        self.deepseek_mdl.get(), sys_p, _on_token)
                else:
                    result = self.llm.call_ollama(
                        prompt, self.ollama_url.get(),
                        self.ollama_mdl.get(), sys_p, _on_token)
                self.root.after(0, self._add_tokens,
                                estimate_tokens(sys_p + prompt + (result or "")))
                # Empty body but the call succeeded: fail loud instead of showing only refs.
                if not (result or "").strip():
                    self.root.after(0, self._replace_rpt,
                        "**No report text was returned.** The model may have spent its entire "
                        "token budget on internal reasoning. Try again, or lower **Retrieve top** "
                        "on the form so there is less for the model to reason over.\n")
                    self._last_report = ""
                    self.root.after(0, self._set_status, "Report failed — no text returned.")
                    return
                # Rewrite [[N]] markers into the chosen style and build the reference list
                # from ONLY the sources actually cited. Guard the post-process so a
                # human-edited sources.yml record can't lose the just-streamed report.
                style = citations.normalize_style(self._citation_style.get())
                try:
                    styled_body = citations.apply_intext_citations(result, num_to_record, style)
                    raw_cited = citations.cited_numbers(result, set(num_to_record))
                    cited = raw_cited or set(num_to_record)
                    refs_body = citations.build_reference_list_md(num_to_record, style, cited)
                    final_report = styled_body + f"\n\n## References\n\n{refs_body}\n"
                    if not raw_cited and len(result.strip()) > 200:
                        # Non-empty report, zero [[N]] markers → model ignored the format.
                        status_msg = ("Report done — WARNING: no [[N]] citation markers found; "
                                      "in-text citations unstyled and all sources listed. Regenerate.")
                    else:
                        verified_n = sum(1 for n in cited if num_to_record[n].get("verified"))
                        status_msg = (f"Report complete — {style} citations · "
                                      f"{verified_n}/{len(cited)} cited sources verified.")
                except Exception as ce:
                    plain = re.sub(r'\[\[\s*(\d[^\]]*?)\s*\]\]', r'[\1]', result)
                    plain_refs = "\n".join(
                        f"{n}. {nm}" for nm, n in sorted(ref_map.items(), key=lambda x: x[1]))
                    final_report = plain + f"\n\n## References\n\n{plain_refs}\n"
                    status_msg = f"Report complete — citation styling failed ({ce}); plain refs."
                # Replace the raw streamed view ([[N]] markers) with the finished report.
                self.root.after(0, self._replace_rpt, final_report)
                self._last_report = final_report
                self.root.after(0, self._set_status, status_msg)
            except Exception as e:
                self.root.after(0, self._append_rpt, f"\n\n**[ERROR]** {e}\n")
                self.root.after(0, self._set_status, f"Error: {e}")

        threading.Thread(target=_work, daemon=True).start()

    def _append_rpt(self, text: str):
        self._rpt_out.insert("end", text)
        self._rpt_out.see("end")

    def _replace_rpt(self, text: str):
        """Replace the streamed raw report with the finished, citation-styled version."""
        self._rpt_out.delete("1.0", "end")
        self._rpt_out.insert("1.0", text)
        self._rpt_out.see("1.0")

    def _save_report(self):
        content = self._rpt_out.get("1.0", "end").strip()
        if not content:
            messagebox.showinfo("Nothing to Save", "Generate a report first.")
            return

        topic = (self._rpt_q.get("1.0", "end-1c").strip()[:50]
                 .replace(" ", "_").replace("/", "-").replace(":", ""))
        default_name = f"report_{topic}_{datetime.now():%Y%m%d_%H%M}.md"

        path = filedialog.asksaveasfilename(
            initialdir=str(OUT_DIR),
            initialfile=default_name,
            defaultextension=".md",
            filetypes=[
                ("Markdown", "*.md"),
                ("Word Document", "*.docx"),
                ("PDF", "*.pdf"),
                ("Text", "*.txt"),
                ("All", "*"),
            ])

        if not path:
            return

        # References are already appended to the report content at the end.
        # Don't prepend them again here.
        full = f"---\ntopic: {topic}\ngenerated: {datetime.now():%Y-%m-%d %H:%M}\n---\n\n"
        full += content

        ext = Path(path).suffix.lower()
        try:
            if ext == ".docx":
                self._export_docx(full, path)
            elif ext == ".pdf":
                self._export_pdf(full, path)
            else:
                Path(path).write_text(full, encoding="utf-8")
            self._set_status(f"Saved: {path}")
            messagebox.showinfo("Saved", f"Report saved to:\n{path}")
        except ImportError as e:
            messagebox.showerror(
                "Missing dependency",
                f"Could not save as {ext}: {e}\n\n"
                "Install missing package:\n"
                "  pip install python-docx reportlab")
        except Exception as e:
            messagebox.showerror("Save Failed", f"Could not save report:\n{e}")

    def _export_docx(self, md_text: str, path: str):
        """Save markdown text as a .docx file."""
        from docx import Document
        from docx.shared import Pt

        doc = Document()
        style = doc.styles['Normal']
        style.font.name = 'Calibri'
        style.font.size = Pt(11)

        for raw_line in md_text.split('\n'):
            line = raw_line.rstrip()
            if not line.strip():
                doc.add_paragraph()
                continue
            if line.startswith('### '):
                doc.add_heading(line[4:].strip(), level=3)
            elif line.startswith('## '):
                doc.add_heading(line[3:].strip(), level=2)
            elif line.startswith('# '):
                doc.add_heading(line[2:].strip(), level=1)
            elif line.lstrip().startswith('- ') or line.lstrip().startswith('* '):
                text = line.lstrip()[2:].strip()
                doc.add_paragraph(self._strip_md_inline(text), style='List Bullet')
            elif re.match(r'^\d+\.\s', line.lstrip()):
                text = re.sub(r'^\d+\.\s', '', line.lstrip())
                doc.add_paragraph(self._strip_md_inline(text), style='List Number')
            elif line.strip() == '---':
                doc.add_paragraph('_' * 40)
            else:
                p = doc.add_paragraph()
                self._docx_add_runs(p, line)
        doc.save(path)

    @staticmethod
    def _strip_md_inline(text: str) -> str:
        text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
        text = re.sub(r'\*(.+?)\*', r'\1', text)
        text = re.sub(r'`(.+?)`', r'\1', text)
        return text

    @staticmethod
    def _docx_add_runs(paragraph, text: str):
        pattern = re.compile(r'(\*\*[^*]+\*\*|\*[^*]+\*)')
        for part in pattern.split(text):
            if not part:
                continue
            if part.startswith('**') and part.endswith('**'):
                run = paragraph.add_run(part[2:-2])
                run.bold = True
            elif part.startswith('*') and part.endswith('*'):
                run = paragraph.add_run(part[1:-1])
                run.italic = True
            else:
                paragraph.add_run(part)

    def _export_pdf(self, md_text: str, path: str):
        """Save markdown text as a .pdf file."""
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

        doc = SimpleDocTemplate(
            path, pagesize=letter,
            leftMargin=0.75*inch, rightMargin=0.75*inch,
            topMargin=0.75*inch, bottomMargin=0.75*inch)
        styles = getSampleStyleSheet()
        body_style = ParagraphStyle('Body', parent=styles['Normal'],
                                    fontSize=11, leading=15, spaceAfter=6)
        h1_style = ParagraphStyle('H1', parent=styles['Heading1'],
                                  fontSize=18, leading=22, spaceBefore=12, spaceAfter=8)
        h2_style = ParagraphStyle('H2', parent=styles['Heading2'],
                                  fontSize=15, leading=19, spaceBefore=10, spaceAfter=6)
        h3_style = ParagraphStyle('H3', parent=styles['Heading3'],
                                  fontSize=13, leading=17, spaceBefore=8, spaceAfter=4)

        def fmt(t):
            t = (t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))
            t = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', t)
            t = re.sub(r'\*([^*]+?)\*', r'<i>\1</i>', t)
            return t

        story = []
        for raw_line in md_text.split('\n'):
            line = raw_line.rstrip()
            if not line.strip():
                story.append(Spacer(1, 6))
                continue
            if line.startswith('### '):
                story.append(Paragraph(fmt(line[4:].strip()), h3_style))
            elif line.startswith('## '):
                story.append(Paragraph(fmt(line[3:].strip()), h2_style))
            elif line.startswith('# '):
                story.append(Paragraph(fmt(line[2:].strip()), h1_style))
            elif line.lstrip().startswith('- ') or line.lstrip().startswith('* '):
                text = line.lstrip()[2:].strip()
                story.append(Paragraph('• ' + fmt(text), body_style))
            elif re.match(r'^\d+\.\s', line.lstrip()):
                story.append(Paragraph(fmt(line.lstrip()), body_style))
            elif line.strip() == '---':
                story.append(Spacer(1, 6))
                story.append(Paragraph('_' * 60, body_style))
                story.append(Spacer(1, 6))
            else:
                story.append(Paragraph(fmt(line), body_style))
        doc.build(story)

    def _copy_report(self):
        content = self._rpt_out.get("1.0", "end").strip()
        if content:
            self.root.clipboard_clear()
            self.root.clipboard_append(content)
            self._set_status("Report copied to clipboard.")

    def _show_rpt_context(self):
        if not self._last_rpt_context:
            messagebox.showinfo("No context yet", "Generate a report first.")
            return
        win = tk.Toplevel(self.root)
        win.title("Chunks sent to LLM  —  last report")
        win.geometry("960x740")
        win.columnconfigure(0, weight=1)
        win.rowconfigure(1, weight=1)

        ttk.Label(win,
                  text="Every passage sent to the LLM for the last report. "
                       "Each block is one document reference — this is exactly what the model read.",
                  font=("Helvetica", 11), foreground="#6b7280",
                  wraplength=920).grid(row=0, column=0, sticky="w", padx=10, pady=(8, 4))

        st = scrolledtext.ScrolledText(win, font=("Helvetica", 11), wrap="word",
                                        relief="flat", bg="#f8f9fa", padx=10, pady=6)
        st.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 4))

        st.tag_configure("doc_hdr",  font=("Helvetica", 12, "bold"), foreground="#1d4ed8",
                         spacing1=14, spacing3=4)
        st.tag_configure("body",     font=("Helvetica", 11), foreground="#1a1a2e",
                         spacing1=2, spacing3=2)
        st.tag_configure("ellipsis", font=("Helvetica", 10, "italic"), foreground="#9ca3af",
                         spacing1=2, spacing3=2)
        st.tag_configure("sep",      font=("Helvetica", 9), foreground="#d1d5db",
                         spacing1=10, spacing3=10)

        sections = re.split(r'\n\n---\n\n', self._last_rpt_context)
        for i, section in enumerate(sections):
            lines    = section.strip().split('\n', 1)
            hdr_raw  = lines[0].lstrip('#').strip()   # "[N] Document Name"
            body_raw = lines[1].strip() if len(lines) > 1 else ""

            # Collapse excessive blank lines and tidy whitespace
            body_clean = re.sub(r'\n{3,}', '\n\n', body_raw).strip()

            # Split on continuation markers (…) from context-window joins
            parts = re.split(r'\n…\n', body_clean)

            st.insert("end", hdr_raw + "\n", "doc_hdr")
            for j, part in enumerate(parts):
                st.insert("end", part.strip() + "\n", "body")
                if j < len(parts) - 1:
                    st.insert("end", "  ···\n", "ellipsis")

            if i < len(sections) - 1:
                st.insert("end", "─" * 80 + "\n", "sep")

        st.config(state="disabled")

        ttk.Button(win, text="Copy raw context to clipboard",
                   command=lambda: (win.clipboard_clear(),
                                    win.clipboard_append(self._last_rpt_context))
                   ).grid(row=2, column=0, sticky="w", padx=10, pady=(0, 8))

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 5  —  Chat
    # ══════════════════════════════════════════════════════════════════════════

    def _tab_chat(self):
        f = ttk.Frame(self._nb)
        self._nb.add(f, text="  Chat  ")
        f.columnconfigure(0, weight=3)
        f.columnconfigure(1, weight=1)
        f.rowconfigure(0, weight=1)

        # ── Left: conversation + input ────────────────────────────────────────
        left = ttk.Frame(f)
        left.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)

        conv_lf = ttk.LabelFrame(left, text="Conversation", padding=4)
        conv_lf.grid(row=0, column=0, sticky="nsew", pady=(0, 6))
        conv_lf.columnconfigure(0, weight=1)
        conv_lf.rowconfigure(0, weight=1)

        self._chat_display = scrolledtext.ScrolledText(
            conv_lf, font=("Helvetica", 12), wrap="word",
            state="disabled", relief="flat", bg="#fafafa")
        self._chat_display.grid(row=0, column=0, sticky="nsew")

        self._chat_display.tag_configure(
            "you",      font=("Helvetica", 12, "bold"), foreground="#1d4ed8", spacing1=14)
        self._chat_display.tag_configure(
            "asst_lbl", font=("Helvetica", 12, "bold"), foreground="#374151", spacing1=10)
        self._chat_display.tag_configure(
            "assistant",font=("Helvetica", 12),         foreground="#1a1a2e")
        self._chat_display.tag_configure(
            "meta",     font=("Helvetica", 10),         foreground="#9ca3af", spacing1=4)
        self._chat_display.tag_configure(
            "error",    foreground="#dc2626")

        # Input
        self._chat_input = tk.Text(
            left, height=3, font=("Helvetica", 12),
            wrap="word", relief="solid", borderwidth=1)
        self._chat_input.grid(row=1, column=0, sticky="ew")
        self._chat_input.bind("<Return>",         self._chat_on_return)
        self._chat_input.bind("<Control-Return>", lambda e: self._send_chat())

        # Controls
        ctrl = ttk.Frame(left)
        ctrl.grid(row=2, column=0, sticky="ew", pady=(6, 0))

        ttk.Button(ctrl, text="Send", style="Accent.TButton",
                   command=self._send_chat).pack(side="left")
        ttk.Label(ctrl, text="  Mode:").pack(side="left")
        self._chat_mode = tk.StringVar(
            value="embedding" if EMBEDDING_AVAILABLE else "top-docs")
        _chat_modes = ["top-docs", "semantic", "keyword", "both"]
        if EMBEDDING_AVAILABLE:
            _chat_modes.insert(0, "embedding")
        if EMBEDDING_AVAILABLE and BM25_AVAILABLE:
            _chat_modes.insert(1, "hybrid")
        ttk.Combobox(ctrl, textvariable=self._chat_mode,
                     values=_chat_modes, width=16).pack(side="left", padx=4)
        ttk.Label(ctrl, text="  Chunks:").pack(side="left")
        self._chat_k = tk.IntVar(value=12)
        ttk.Spinbox(ctrl, from_=3, to=50, textvariable=self._chat_k,
                    width=4).pack(side="left", padx=4)
        boost_ctrl = ttk.Frame(ctrl)
        boost_ctrl.pack(side="left", padx=(8, 0))
        ttk.Checkbutton(boost_ctrl, text="Boost", variable=self._use_boost).pack(side="left")
        help_btn(boost_ctrl,
            "This prioritizes Bowen, Kerr, Papero as a source, but does not eliminate other sources.\n\n"
            "Bowen 3×, Kerr and Papero 2×, FSJ articles 1.3×, other named theorists 1.15×. The multiplier moves a result up the ranking (a 3× result in 30th place ranks with an unboosted 10th); it does not multiply the score.",
            self._bg).pack(side="left", padx=(2, 0))
        ttk.Label(ctrl, text="  Author:").pack(side="left")
        ttk.Combobox(ctrl, textvariable=self._author_filter,
                     values=["All authors"] + all_known_authors(),
                     state="readonly", width=18).pack(side="left", padx=4)
        ttk.Button(ctrl, text="Clear Chat",
                   command=self._clear_chat).pack(side="right")
        ttk.Label(ctrl, text="Enter = send  ·  Shift+Enter = newline",
                  foreground="#9ca3af",
                  font=("Helvetica", 10)).pack(side="right", padx=8)

        # ── Right: sources panel ──────────────────────────────────────────────
        src_lf = ttk.LabelFrame(f, text="Sources  (last retrieval)", padding=6)
        src_lf.grid(row=0, column=1, sticky="nsew", padx=(0, 8), pady=8)
        src_lf.columnconfigure(0, weight=1)
        src_lf.rowconfigure(0, weight=1)

        self._chat_src = scrolledtext.ScrolledText(
            src_lf, font=("Helvetica", 10), wrap="word",
            state="disabled", relief="flat", bg="#f8f9fa", padx=6, pady=4)
        self._chat_src.grid(row=0, column=0, sticky="nsew")
        self._chat_src.tag_configure("src_n",     font=("Helvetica", 10, "bold"),
                                     foreground="#6b7280", spacing1=10)
        self._chat_src.tag_configure("src_doc",   font=("Helvetica", 10, "bold"),
                                     foreground="#1d4ed8")
        self._chat_src.tag_configure("src_score", font=("Helvetica", 9),
                                     foreground="#6b7280", spacing3=2)
        self._chat_src.tag_configure("src_body",  font=("Helvetica", 10),
                                     foreground="#374151", spacing3=6)

    def _chat_on_return(self, event):
        if event.state & 0x1:   # Shift held — insert newline normally
            return
        self._send_chat()
        return "break"

    def _chat_write(self, tag: str, text: str):
        self._chat_display.config(state="normal")
        self._chat_display.insert("end", text, tag)
        self._chat_display.see("end")
        self._chat_display.config(state="disabled")

    def _chat_stream_token(self, token: str):
        self._chat_display.config(state="normal")
        self._chat_display.insert("end", token, "assistant")
        self._chat_display.see("end")
        self._chat_display.config(state="disabled")

    def _clear_chat(self):
        self._chat_history = []
        self._chat_display.config(state="normal")
        self._chat_display.delete("1.0", "end")
        self._chat_display.config(state="disabled")
        self._chat_src.config(state="normal")
        self._chat_src.delete("1.0", "end")
        self._chat_src.config(state="disabled")

    def _send_chat(self):
        msg = self._chat_input.get("1.0", "end-1c").strip()
        if not msg:
            return
        if not self.index.loaded:
            self._chat_write("error", "Index not loaded — rebuild it in the Index tab.\n")
            return

        self._chat_input.delete("1.0", "end")
        self._chat_write("you", f"You:  {msg}\n")

        # Retrieve chunks
        mode  = self._chat_mode.get()
        k     = self._chat_k.get()
        boost = self._use_boost.get()
        try:
            if mode == "top-docs":
                chunks = self.index.top_docs_search(msg, top_chunks=300, top_docs=k, use_boost=boost)
            elif mode == "semantic":
                chunks = self.index.semantic_search(msg, k, use_boost=boost)
            elif mode == "keyword":
                chunks = self.index.keyword_search(msg, k, use_boost=boost)
            elif mode == "embedding":
                chunks = self.index.embedding_search(msg, k, use_boost=boost)
            elif mode == "hybrid":
                chunks = self.index.hybrid_search(msg, k, use_boost=boost)
            else:
                chunks = self.index.combined_search(msg, k, use_boost=boost)
        except RuntimeError as e:
            self.root.after(0, messagebox.showerror, "Search mode unavailable", str(e))
            self._chat_write("error", f"Search error: {e}\n")
            return
        except Exception as e:
            self._chat_write("error", f"Search error: {e}\n")
            return

        author = self._author_filter.get()
        if author and author != "All authors":
            chunks = [c for c in chunks if doc_author(c["doc_name"]) == author]
            if not chunks:
                self._chat_write("error", f"No chunks found for author: {author}\n")
                return

        # Exact-match guard (spec E6): passages containing the user's phrase reach the
        # model when any exist (within the author filter), k unchanged.
        try:
            chunks, _, ex_reason, ex_presence = exact_match.exact_guard(
                self.index, msg, chunks, k=k,
                keep=(None if not author or author == "All authors"
                      else lambda c: doc_author(c["doc_name"]) == author))
        except (ValueError, RuntimeError) as e:
            self._chat_write("error", f"Exact-match check failed: {e}\n")
            return

        # Update sources panel — styled: number, doc name, score, excerpt
        doc_names = sorted(set(c["doc_name"] for c in chunks))
        self._chat_src.config(state="normal")
        self._chat_src.delete("1.0", "end")
        for i, c in enumerate(chunks, 1):
            score_lbl = c.get("score_label", "")
            excerpt   = re.sub(r'\s+', ' ', c["text"][:300]).strip()
            self._chat_src.insert("end", f"{i}. ", "src_n")
            self._chat_src.insert("end", c["doc_name"] + "\n", "src_doc")
            if score_lbl:
                self._chat_src.insert("end", f"   {score_lbl}\n", "src_score")
            self._chat_src.insert("end", f"   {excerpt}…\n", "src_body")
        self._chat_src.config(state="disabled")

        meta = f"  [{len(chunks)} chunks · {len(doc_names)} docs · {mode}]\n"
        self._chat_write("meta", meta)

        # Build context block
        docs: dict = {}
        for c in chunks:
            cid = c.get("id")
            txts = (self.index.get_context_window(cid, window=1)
                    if cid is not None and hasattr(self.index, "_doc_chunk_ids")
                    else [c["text"]])
            seen = set(docs.get(c["doc_name"], []))
            for t in txts:
                if t not in seen:
                    docs.setdefault(c["doc_name"], []).append(t)
                    seen.add(t)

        context = "\n\n---\n\n".join(
            f"### [{dn}]\n" + "\n…\n".join(txts)
            for dn, txts in docs.items()
        )
        # Spec E8: counted over the text actually sent (chunks plus their ±1 neighbours).
        verification = exact_match.verification_block(
            ex_presence, [t for txts in docs.values() for t in txts], ex_reason)
        self._chat_write("meta", verification + "\n")
        # Current turn: history (bare Q&A) + this question with fresh chunks
        current_content = (
            f"{verification}\n\n---\n\n"
            f"[Retrieved {len(chunks)} chunks from {len(docs)} documents]\n\n"
            f"{context}\n\n---\nQuestion: {msg}"
        )
        messages_to_send = self._chat_history + [{"role": "user", "content": current_content}]

        # Start streaming response
        self._chat_write("asst_lbl", "\nAssistant:  ")
        self._set_status("Thinking…")

        def _on_token(t: str):
            self.root.after(0, self._chat_stream_token, t)

        def _work():
            try:
                sys_p = self._get_system_prompt()
                p     = self.provider.get()
                if p == "claude":
                    if not self.claude_key.get():
                        raise RuntimeError("Claude API key not set — go to LLM Settings.")
                    result = self.llm.call_claude_chat(
                        messages_to_send, self.claude_key.get(),
                        self.claude_mdl.get(), sys_p, _on_token)
                elif p == "openai":
                    if not self.openai_key.get():
                        raise RuntimeError("OpenAI API key not set — go to LLM Settings.")
                    result = self.llm.call_openai_chat(
                        messages_to_send, self.openai_key.get(),
                        self.openai_mdl.get(), sys_p, _on_token)
                elif p == "deepseek":
                    if not self.deepseek_key.get():
                        raise RuntimeError("DeepSeek API key not set — go to LLM Settings.")
                    result = self.llm.call_deepseek_chat(
                        messages_to_send, self.deepseek_key.get(),
                        self.deepseek_mdl.get(), sys_p, _on_token)
                else:
                    result = self.llm.call_ollama_chat(
                        messages_to_send, self.ollama_url.get(),
                        self.ollama_mdl.get(), sys_p, _on_token)
                self.root.after(0, self._add_tokens, estimate_tokens(
                    sys_p + "".join(str(m.get("content", "")) for m in messages_to_send)
                    + (result or "")))

                if not (result or "").strip():
                    # Do not store an empty assistant turn: the next API call rejects it.
                    raise RuntimeError("the model returned no text (its token budget went to thinking). Try again or ask a shorter question.")
                # Store only bare question + answer — no chunks in history
                self._chat_history.append({"role": "user",      "content": msg})
                self._chat_history.append({"role": "assistant", "content": result})
                self.root.after(0, self._chat_write, "assistant", "\n\n")
                self.root.after(0, self._set_status, "Ready.")
            except Exception as e:
                self.root.after(0, self._chat_write, "error", f"\n[Error: {e}]\n\n")
                self.root.after(0, self._set_status, f"Chat error: {e}")

        threading.Thread(target=_work, daemon=True).start()

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _set_status(self, msg: str):
        self._status.set(msg)

    def _get_system_prompt(self) -> str:
        if hasattr(self, "_sys_prompt"):
            return self._sys_prompt.get("1.0", "end-1c").strip()
        return SYSTEM_PROMPT


# ──────────────────────────────────────────────────────────────────────────────

def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def main():
    root = tk.Tk()
    try:
        # macOS: use the Aqua icon approach to suppress default Python icon
        root.tk.call("wm", "iconphoto", root._w, tk.PhotoImage(file=""))
    except Exception:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
