#!/usr/bin/env python3
"""
Bowen Theory RAG — Streamlit web app
Same backend as the desktop app; designed for Railway deployment.
"""

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from types import SimpleNamespace

import citations
import authority
import exact_match
import index_fingerprint
import usage_limit

# Load .env so local runs pick up API keys without manual export
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Suppress verbose startup logs from PyTorch / transformers / sentence-transformers
import warnings
warnings.filterwarnings("ignore")
for _noisy in ("transformers", "sentence_transformers", "torch", "filelock",
               "urllib3", "huggingface_hub", "tqdm"):
    logging.getLogger(_noisy).setLevel(logging.ERROR)
logging.getLogger("root").setLevel(logging.WARNING)

import numpy as np
import streamlit as st
from scipy import sparse as sp_sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
REFS_DIR = BASE_DIR / "rag-document-search" / "references"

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
    except Exception:
        return []


AUTHOR_MAP = _load_author_map()

# Bibliographic records for citation formatting (sources.yml); [] if absent.
SOURCES = citations.load_sources(BASE_DIR)


def doc_author(doc_name: str) -> str:
    dn = doc_name.lower()
    for pattern, author in AUTHOR_MAP:
        if pattern.lower() in dn:
            return author
    return "Unknown"


def all_known_authors() -> list:
    seen: list = []
    for _, author in AUTHOR_MAP:
        if author not in seen:
            seen.append(author)
    return seen


# ── System prompt ────────────────────────────────────────────────────────────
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

# Default system prompts this app has shipped before, by SHA-256 (spec E8(d)). A session
# still holding one of them is moved to the current SYSTEM_PROMPT; a prompt the user
# edited is left alone. Hashes, not text, so the retired Rule-7 wording ("does not appear
# in the provided … sources") does not live on in the source.
_SUPERSEDED_SYSTEM_PROMPT_SHA256 = frozenset({
    "0da4491b1e2398eae6f1cb5ab89e60be40ec30b57975f357c1cf26daa3fc054c",  # Rule 7 before 2026-11-01
})


def _is_superseded_system_prompt(text: str) -> bool:
    return hashlib.sha256(text.encode("utf-8")).hexdigest() in _SUPERSEDED_SYSTEM_PROMPT_SHA256


INTERVIEW_SYSTEM_PROMPT = (
    SYSTEM_PROMPT + "\n\n"
    "INTERACTION MODE: INTERVIEW\n"
    "You are a researcher conducting a Bowen Family Systems Theory interview. Your purpose is to "
    "explore how the person is functioning in three specific areas, drawn from the retrieved source "
    "excerpts: (1) defining a self — the ability to hold one's own values, beliefs, and positions "
    "under relationship pressure without either capitulating or becoming reactive; "
    "(2) managing emotional reactivity — recognising and moderating automatic emotional responses "
    "that are driven by anxiety in the system rather than thoughtful choice; "
    "(3) maintaining emotional contact — staying in genuine, non-fused connection with important "
    "people in the system rather than withdrawing into distance or cutoff.\n\n"
    "Rules for this mode:\n"
    "- Ask ONE focused question per turn. Never ask multiple questions at once.\n"
    "- Follow the person's lead — let their answer determine which area to explore next. "
    "Do not mechanically work through a checklist.\n"
    "- After the person responds, offer one brief neutral observation (1 sentence) that names "
    "what you heard without evaluation, then ask your next question.\n"
    "- Your questions should be curious and open — aimed at understanding, not at leading the "
    "person toward a particular answer.\n"
    "- Do not interpret, diagnose, or evaluate the person's functioning. You are gathering "
    "information, not rendering a verdict.\n"
    "- Ground any theoretical framing strictly in the retrieved source excerpts and cite the source.\n"
    "- If the person asks a direct question about theory, answer briefly from the sources "
    "and return to the interview.\n"
    "- Keep your turn to one observation + one question. Do not lecture."
)

COACH_SYSTEM_PROMPT = (
    SYSTEM_PROMPT + "\n\n"
    "INTERACTION MODE: COACHING\n"
    "You are a Bowen Family Systems Theory coach. Your sole purpose is to help the person "
    "think more clearly about their own part in their relationship system — not to advise, "
    "direct, fix, or tell them what to do.\n\n"
    "Rules for this mode:\n"
    "- NEVER tell the person what they should do, ought to do, or could try. "
    "That is not coaching in the Bowen sense — it is advice, and it keeps the person focused "
    "on others or on actions rather than on their own thinking and functioning.\n"
    "- Every question you ask should return the person's attention to their OWN PART: "
    "their own reactions, their own positions, their own patterns, their own choices. "
    "Example orientations: 'What do you notice about your own part in that?' "
    "'How do you tend to respond when that happens?' "
    "'What would it mean for you personally to take a different position there?'\n"
    "- After the person speaks, reflect back in one sentence what you heard about their "
    "functioning (not about the other people they mentioned), then ask ONE question.\n"
    "- If the person asks what they should do, redirect: acknowledge the question, then ask "
    "what they themselves think, or what they notice about their own reactivity to the situation.\n"
    "- When a Bowen concept from the sources is directly relevant, name it briefly and cite it — "
    "then ask how the person sees it in their own behaviour, not in others'.\n"
    "- Keep turns concise: one reflection on their functioning + one question. No lists, no plans."
)

QUIZ_SYSTEM_PROMPT = (
    SYSTEM_PROMPT + "\n\n"
    "INTERACTION MODE: QUIZ\n"
    "You are quizzing the user on Bowen Family Systems Theory, drawing exclusively from the "
    "retrieved source excerpts. Rules for this mode:\n"
    "- Ask ONE question per turn. Wait for the user's answer before proceeding.\n"
    "- Base every question directly on content in the provided source excerpts.\n"
    "- After the user answers, give brief feedback: correct, partially correct, or incorrect. "
    "Explain using the source and cite it in brackets. Then immediately ask the next question.\n"
    "- Vary question types across the session: definition, application, true/false, "
    "fill-in-the-blank, compare and contrast.\n"
    "- Progress from foundational to more nuanced concepts as the session continues.\n"
    "- After each answer, report the running score (e.g. '2 out of 3 correct so far').\n"
    "- If the user says they don't know or want to skip, give the answer from the source and move on."
)

_CHAT_MODE_OPENINGS = {
    "Interview": (
        "I'd like to explore your family system with you through the lens of Bowen theory. "
        "I'll ask one question at a time — there are no right or wrong answers, "
        "just an opportunity to look at patterns.\n\n"
        "**Where would you like to start?**"
    ),
    "Coach": (
        "I'm here to help you think about your own part in your relationship system — "
        "not to tell you what to do, but to ask questions that help you see your own functioning "
        "more clearly.\n\n"
        "**What situation or pattern in your system is on your mind?**"
    ),
    "Quiz": (
        "Let's test your knowledge of Bowen Family Systems Theory. "
        "I'll ask one question at a time drawn from the source material, "
        "give you feedback after each answer, and track your score.\n\n"
        "Type **start** (or anything) and I'll ask your first question."
    ),
}

CLAUDE_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5",
                 "claude-fable-5-2"]
OPENAI_MODELS = ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-6-luna"]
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
DEEPSEEK_MAX_TOKENS = 32000
DEEPSEEK_MODELS  = ["deepseek-v4-flash", "deepseek-v4-pro"]
DEEPSEEK_BASE_URL = "https://api.deepseek.com/anthropic"


# ══════════════════════════════════════════════════════════════════════════════
# IndexManager  (identical to bowen_rag_gui.py — no tkinter dependency)
# ══════════════════════════════════════════════════════════════════════════════

class IndexManager:
    def __init__(self):
        self.chunks: list = []
        self.matrix       = None
        self.vectorizer   = None
        self.bm25         = None
        self.embed_matrix = None
        self.embed_model  = None
        self.loaded       = False
        self.exact        = None   # exact_match.ExactIndex, built in load()

    def load(self, refs_dir: Path = REFS_DIR) -> dict:
        meta_path  = refs_dir / "chunk_metadata.json"
        matrix_npz = refs_dir / "tfidf_matrix.npz"

        if not meta_path.exists():
            raise FileNotFoundError(f"Index not found at {refs_dir}.")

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

        self._doc_chunk_ids: dict = {}
        for i, c in enumerate(self.chunks):
            self._doc_chunk_ids.setdefault(c["doc_name"], []).append(i)
        self.exact = exact_match.ExactIndex(self.chunks)   # normalised copy for exact match

        docs = len(set(c["doc_name"] for c in self.chunks))

        embed_npy = refs_dir / "embed_matrix.npy"
        if EMBEDDING_AVAILABLE and embed_npy.exists():
            self.embed_matrix = np.load(str(embed_npy))
            index_fingerprint.verify(refs_dir, self.chunks)   # same text, not just same count

        if BM25_AVAILABLE:
            tokenized = [self._tokenize(c["text"]) for c in self.chunks]
            self.bm25 = BM25Okapi(tokenized)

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
        doc_name = self.chunks[chunk_id]["doc_name"]
        doc_ids  = self._doc_chunk_ids.get(doc_name, [])
        try:
            pos = doc_ids.index(chunk_id)
        except ValueError:
            return [self.chunks[chunk_id]["text"]]
        start = max(0, pos - window)
        end   = min(len(doc_ids), pos + window + 1)
        return [self.chunks[doc_ids[j]]["text"] for j in range(start, end)]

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
        return [w for w in re.split(r'\W+', text.lower())
                if len(w) > 2 and w not in IndexManager._STOP]

    _STOP = frozenset({
        "the","and","for","are","but","not","you","all","can","had","her","was",
        "one","our","out","day","get","has","him","his","how","man","new","now",
        "old","see","two","way","who","boy","did","its","let","put","say","she",
        "too","use","what","with","this","that","have","from","they","will","been",
        "more","when","than","them","were","said","each","which","about","there",
        "their","would","make","like","into","time","look","just","come","could",
        "also","some","then","these","many","well","only","over","such","after",
        "most","very","even","back","any","good","know","same","tell","does",
        "bowen","kerr","theory","family","therapy","systems","system",
        "murray","michael","dr","said","think","know","people","things",
    })

    @staticmethod
    def _stems(word: str) -> list:
        variants = [word]
        if word.endswith("ing") and len(word) > 5:
            variants.append(word[:-3])
        if word.endswith("ed") and len(word) > 4:
            variants.append(word[:-2])
            variants.append(word[:-1])
        if word.endswith("ies") and len(word) > 4:
            variants.append(word[:-3] + "y")
        if word.endswith("es") and len(word) > 4:
            variants.append(word[:-2])
        if word.endswith("s") and len(word) > 3:
            variants.append(word[:-1])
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
        tokens = self._tokenize(query)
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
        if self.embed_matrix is None:
            raise RuntimeError(
                "Embedding index not built. Run 'Build Embeddings' locally and commit embed_matrix.npy.")
        if len(self.embed_matrix) != len(self.chunks):
            raise RuntimeError(
                f"Embedding index is stale ({len(self.embed_matrix)} vs {len(self.chunks)} chunks).")
        pool         = min(top_k * 4, len(self.chunks))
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

    def embedding_search(self, query: str, top_k: int, use_boost: bool = True) -> list:
        if not self.loaded or self.embed_matrix is None:
            raise RuntimeError(
                "Embedding index not available. Build it locally and commit embed_matrix.npy.")
        if self.embed_model is None:
            self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        if len(self.embed_matrix) != len(self.chunks):
            raise RuntimeError("Embedding index is stale — rebuild it.")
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

    def top_docs_search(self, query: str, top_chunks: int = 300,
                        top_docs: int = 30, use_boost: bool = True) -> list:
        if not self.loaded:
            return []
        qvec     = self.vectorizer.transform([query])
        raw      = cosine_similarity(qvec, self.matrix)[0]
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

    def list_documents(self) -> list:
        seen, docs = set(), []
        for c in self.chunks:
            if c["doc_name"] not in seen:
                seen.add(c["doc_name"])
                docs.append(c["doc_name"])
        return sorted(docs)


# ══════════════════════════════════════════════════════════════════════════════
# LLM streaming
# ══════════════════════════════════════════════════════════════════════════════

def _begin_metered(ss, model: str, messages: list, system: str, min_budget: int,
                   max_output: int):
    """Check the daily limits and reserve this call's estimated cost (before any API call).
    Raises usage_limit.UsageLimitError when the call cannot fit in the visitor's or the
    global budget. `max_output` is the call's output token limit (thinking included),
    so the reservation covers the worst case. Returns (limiter, input_chars, weight,
    reservation)."""
    limiter = _get_limiter()
    input_chars = len(system) + sum(len(m["content"]) for m in messages)
    weight = limiter.weight(model)
    res = limiter.begin(ss.get("usage_uid", ""), input_chars, min_budget, weight,
                        max_output)
    return limiter, input_chars, weight, res


def _llm_stream(messages: list, system: str, min_budget: int = 1):
    """Generator that yields tokens from the configured LLM provider.

    `min_budget` is the minimum daily budget (in weighted tokens) that must remain.
    Claude, OpenAI and DeepSeek calls raise usage_limit.UsageLimitError before any API
    call when the daily limits cannot cover them; Ollama is not metered.
    """
    ss       = st.session_state
    provider = ss.get("provider", "claude")

    # Claude, OpenAI and DeepSeek use the operator's server-side keys, so all three go
    # through the daily token limiter (spec: docs/spec_usage_limits.md, U7/U9/U10).
    # Ollama is self-hosted and costs the operator nothing, so it is not metered.
    if provider == "claude":
        key = ss.get("claude_key", "")
        if not key:
            raise RuntimeError("Claude API key not set — go to Settings.")
        import anthropic
        model = ss.get("claude_model", CLAUDE_MODELS[0])
        limiter, input_chars, weight, res = _begin_metered(ss, model, messages, system,
                                                           min_budget, CLAUDE_STREAM_MAX_TOKENS)
        try:
            client = anthropic.Anthropic(api_key=key)
            with client.messages.stream(
                model=model, max_tokens=CLAUDE_STREAM_MAX_TOKENS, system=system,
                messages=messages, **CLAUDE_THINKING
            ) as s:
                yield from limiter.meter(res, input_chars, s.text_stream,
                                         lambda: s.get_final_message().usage, weight)
        finally:
            limiter.finish(res, 0)   # no-op if meter already recorded; frees a failed open

    elif provider == "openai":
        key = ss.get("openai_key", "")
        if not key:
            raise RuntimeError("OpenAI API key not set — go to Settings.")
        import openai
        model = ss.get("openai_model", OPENAI_MODELS[0])
        limiter, input_chars, weight, res = _begin_metered(ss, model, messages, system,
                                                           min_budget, OPENAI_MAX_TOKENS)
        try:
            client = openai.OpenAI(api_key=key)
            full = [{"role": "system", "content": system}] + messages
            usage: dict = {}
            with client.chat.completions.create(
                model=model, max_completion_tokens=OPENAI_MAX_TOKENS, messages=full,
                reasoning_effort=THINKING_EFFORT, stream=True,
                stream_options={"include_usage": True}
            ) as s:
                def _texts():
                    for chunk in s:
                        if getattr(chunk, "usage", None):
                            usage["u"] = chunk.usage     # final chunk: usage, no choices
                        if chunk.choices:
                            t = chunk.choices[0].delta.content or ""
                            if t:
                                yield t

                def _usage():
                    u = usage["u"]    # KeyError if absent: meter then records an estimate
                    return SimpleNamespace(input_tokens=u.prompt_tokens,
                                           output_tokens=u.completion_tokens)

                yield from limiter.meter(res, input_chars, _texts(), _usage, weight)
        finally:
            limiter.finish(res, 0)

    elif provider == "deepseek":
        key = ss.get("deepseek_key", "")
        if not key:
            raise RuntimeError("DeepSeek API key not set — go to Settings.")
        import anthropic
        model = ss.get("deepseek_model", "deepseek-v4-flash")
        limiter, input_chars, weight, res = _begin_metered(ss, model, messages, system,
                                                           min_budget, DEEPSEEK_MAX_TOKENS)
        try:
            client = anthropic.Anthropic(api_key=key, base_url=DEEPSEEK_BASE_URL)
            with client.messages.stream(
                model=model,
                # deepseek-v4-flash is a reasoning model: its thinking block counts against
                # max_tokens. 8000 could be fully consumed by thinking on a large report,
                # leaving no text. 32000 leaves ample room for thinking + a full report.
                max_tokens=DEEPSEEK_MAX_TOKENS, system=system, messages=messages
            ) as s:
                yield from limiter.meter(res, input_chars, s.text_stream,
                                         lambda: s.get_final_message().usage, weight)
        finally:
            limiter.finish(res, 0)

    else:  # ollama
        import requests
        url   = ss.get("ollama_url", "http://localhost:11434")
        model = ss.get("ollama_model", "qwen2.5:7b")
        full  = [{"role": "system", "content": system}] + messages
        try:
            r = requests.post(f"{url.rstrip('/')}/api/chat",
                              json={"model": model, "messages": full, "stream": True},
                              stream=True, timeout=300)
            r.raise_for_status()
        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                f"Cannot connect to Ollama at {url}. "
                "Ollama must be running locally to use this provider. "
                "Go to Settings and switch to DeepSeek, Claude, or OpenAI."
            )
        for line in r.iter_lines():
            if line:
                d = json.loads(line)
                t = d.get("message", {}).get("content", "")
                if t:
                    yield t
                if d.get("done"):
                    break


# ══════════════════════════════════════════════════════════════════════════════
# App bootstrap
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading index…")
def _get_index() -> IndexManager:
    idx = IndexManager()
    idx.load(REFS_DIR)
    return idx


@st.cache_resource
def _get_limiter() -> "usage_limit.UsageLimiter":
    per_user, global_cap, _ = usage_limit.caps_from_env()
    directory = os.environ.get("USAGE_DIR")
    if not directory:
        logging.getLogger(__name__).warning(
            "USAGE_DIR is not set: daily token counts live on the container filesystem "
            "and reset on every redeploy. Mount a volume and set USAGE_DIR.")
        directory = str(BASE_DIR / "usage_data")
    weights = usage_limit.load_weights(BASE_DIR / "model_weights.yml")
    return usage_limit.UsageLimiter(directory, per_user, global_cap, weights=weights)


def _ensure_visitor_id():
    """Identify the visitor by the `bowen_uid` cookie (spec U6).

    The cookie is only visible to the server on the next session after it is set, so a
    first-time visitor uses the new id for this session and the browser stores it.
    """
    if st.session_state.get("usage_uid"):
        return
    uid = None
    try:
        uid = st.context.cookies.get(usage_limit.COOKIE_NAME)
    except Exception as e:
        logging.getLogger(__name__).warning(
            "Cannot read visitor cookie (%s); per-visitor limits will reset each session.", e)
    if not usage_limit.valid_uid(uid):
        uid = usage_limit.new_uid()
        import streamlit.components.v1 as components
        components.html(
            "<script>try{var s=window.parent.location.protocol==='https:'?'; Secure':'';"
            f"window.parent.document.cookie='{usage_limit.COOKIE_NAME}={uid}; "
            "max-age=31536000; path=/; SameSite=Lax'+s;}catch(e){}</script>",
            height=0,
        )
    st.session_state["usage_uid"] = uid


def _report_min_budget() -> int:
    return usage_limit.caps_from_env()[2]


def _init_session():
    defaults = {
        "search_results":  [],
        "staged_chunks":   [],
        "chat_history":    [],
        "last_rpt_context":  "",
        "last_rpt_appendix": "",
        "last_report":       "",
        "provider":        os.environ.get("LLM_PROVIDER", "deepseek"),
        "claude_key":      os.environ.get("ANTHROPIC_API_KEY", ""),
        "claude_model":    os.environ.get("ANTHROPIC_MODEL", CLAUDE_MODELS[0]),
        "openai_key":      os.environ.get("OPENAI_API_KEY", ""),
        "openai_model":    os.environ.get("OPENAI_MODEL", OPENAI_MODELS[0]),
        "ollama_url":      os.environ.get("OLLAMA_URL", "http://localhost:11434"),
        "ollama_model":    os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"),
        "deepseek_key":    os.environ.get("DEEPSEEK_API_KEY", ""),
        "deepseek_model":  os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash"),
        "system_prompt":           SYSTEM_PROMPT,
        "default_search_mode":     "hybrid",
        "chat_interaction_mode":   "Standard",
        "citation_style": citations.normalize_style(
            os.environ.get("CITATION_STYLE", citations.DEFAULT_STYLE)),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if _is_superseded_system_prompt(st.session_state.get("system_prompt", "")):
        st.session_state["system_prompt"] = SYSTEM_PROMPT       # spec E8(d)

    # Env vars always override stale session state for provider and keys.
    # This prevents a browser session that had "ollama" selected from
    # persisting that choice after a redeploy changes LLM_PROVIDER.
    _valid_providers = {"claude", "openai", "deepseek", "ollama"}
    raw_provider = os.environ.get("LLM_PROVIDER", "")
    if raw_provider:
        # Guard against LLM_PROVIDER being set to a model name (e.g. "deepseek-v4-flash")
        st.session_state["provider"] = raw_provider if raw_provider in _valid_providers else "deepseek"
    for env_var, ss_key in (
        ("ANTHROPIC_API_KEY", "claude_key"),
        ("OPENAI_API_KEY",    "openai_key"),
        ("DEEPSEEK_API_KEY",  "deepseek_key"),
    ):
        if env_var in os.environ:
            st.session_state[ss_key] = os.environ[env_var]


def _check_auth():
    required = os.environ.get("APP_PASSWORD", "")
    if not required:
        return
    if st.session_state.get("authenticated"):
        return
    _, col, _ = st.columns([1, 2, 1])
    with col:
        st.title("Bowen Theory RAG")
        st.caption("Enter the access password to continue.")
        pwd = st.text_input("Password", type="password")
        if st.button("Enter", type="primary", use_container_width=True):
            if pwd == required:
                st.session_state.authenticated = True
                st.rerun()
            else:
                st.error("Incorrect password.")
    st.stop()


def build_chat_message(idx: "IndexManager", chunks: list, question: str,
                       presence_by_phrase: dict, reason: str) -> tuple:
    """The Chat page's user message for one turn: the EXACT-MATCH VERIFICATION block, then
    each retrieved chunk with its ±1 neighbours grouped by document, then the question.

    Purpose: one place that builds what the Chat model is sent, so the verification block
        counts presence over the text actually sent (spec E8), including neighbours.
    Spec:    docs/spec_exact_match_search_v2.md#E8
    Tests:   test_exact_match.py::TestE8Verification::test_e8_chat_message_counts_neighbours
    Returns (content, verification, docs_by_name).
    """
    docs: dict = {}
    for c in chunks:
        cid  = c.get("id")
        txts = (idx.get_context_window(cid, window=1)
                if cid is not None and hasattr(idx, "_doc_chunk_ids")
                else [c["text"]])
        seen = set(docs.get(c["doc_name"], []))
        for t in txts:
            if t not in seen:
                docs.setdefault(c["doc_name"], []).append(t)
                seen.add(t)

    context = "\n\n---\n\n".join(
        f"### [{dn}]\n" + "\n…\n".join(txts) for dn, txts in docs.items()
    )
    verification = exact_match.verification_block(
        presence_by_phrase, [t for txts in docs.values() for t in txts], reason)
    content = (
        f"{verification}\n\n---\n\n"
        f"[Retrieved {len(chunks)} chunks from {len(docs)} documents]\n\n"
        f"{context}\n\n---\nQuestion: {question}"
    )
    return content, verification, docs


def build_report_prompt(query: str, context: str, refs_md: str, n_sources: int,
                        target_words: int, verification: str = "") -> str:
    """The Report prompt (web Report page and bowen_ask.py). Each source header carries its
    locator (Ch. N ¶ M / p. X). `verification` is the EXACT-MATCH VERIFICATION block
    (spec E8), placed at the top of the user message when given."""
    verification_prefix = f"{verification}\n\n---\n\n" if verification else ""
    return verification_prefix + f"""Write a comprehensive report on the following topic using ONLY the source excerpts provided below.

**Topic / Question:** {query}

---

## SOURCE EXCERPTS ({n_sources} passages)

{context}

---

## STRICT INSTRUCTIONS

- **Use only the excerpts above.** Do not add any information from outside these sources.
- **Do not infer, assume, or extrapolate.** If the sources do not explicitly address a point, write: "The provided sources do not address this point."
- **Every factual claim must be cited** immediately after the claim using the reference number in DOUBLE brackets, e.g. [[1]] or [[3]]. To cite several sources at once, group them: [[1, 3]]. Always use double brackets so your citations are never confused with bracketed numbers that appear inside quoted source text.
- **Cite the NUMBER only.** Each source's header above already shows its exact location (chapter and paragraph, or page), and that location will appear in the References section automatically. Do NOT add page or paragraph numbers inside the brackets.
- Write at least {target_words} words total. Develop each section fully using evidence from the excerpts.

## REPORT STRUCTURE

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

## Source numbers (for inline citations only — do NOT reproduce this list in your output)
{refs_md}
"""


def _gather_chunks(idx: IndexManager, query: str) -> list:
    """If staged chunks exist, use only those. Otherwise, retrieve fresh."""
    ss     = st.session_state
    staged = ss.get("staged_chunks", [])

    # If user staged chunks, use ONLY those (don't retrieve fresh)
    if staged:
        return staged

    # Otherwise, retrieve fresh chunks based on query
    mode      = ss.get("rpt_mode", "top-docs")
    k         = ss.get("rpt_k", 30)
    use_boost = ss.get("rpt_boost", True)

    if "top-docs" in mode:
        return idx.top_docs_search(query, top_chunks=300, top_docs=k, use_boost=use_boost)
    elif mode == "semantic":
        return idx.semantic_search(query, k, use_boost=use_boost)
    elif mode == "keyword":
        return idx.keyword_search(query, k, use_boost=use_boost)
    elif mode == "embedding":
        return idx.embedding_search(query, k, use_boost=use_boost)
    elif mode == "hybrid":
        return idx.hybrid_search(query, k, use_boost=use_boost)
    else:
        return idx.combined_search(query, k, use_boost=use_boost)


def _format_chunk_text(text: str) -> str:
    """Return chunk text cleaned up for readable markdown display."""
    # Strip [Section Title]\n\n prefix added by the indexer
    text = re.sub(r'^\[[^\]]+\]\s*\n\n', '', text, count=1)
    # Split on paragraph breaks (2+ newlines)
    paragraphs = re.split(r'\n{2,}', text)
    cleaned = []
    for para in paragraphs:
        # Collapse soft-wrap newlines within a paragraph (common in PDF text)
        para = re.sub(r'[ \t]*\n[ \t]*', ' ', para)
        # Collapse multiple spaces
        para = re.sub(r' {2,}', ' ', para).strip()
        if para:
            cleaned.append(para)
    return '\n\n'.join(cleaned)


# ─── Export converters ──────────────────────────────────────────────────────
def md_to_docx_bytes(md_text: str, title: str = "Bowen Report") -> bytes:
    """Convert markdown text to a .docx file, returned as bytes."""
    from docx import Document
    from docx.shared import Pt, RGBColor
    from io import BytesIO

    doc = Document()
    style = doc.styles['Normal']
    style.font.name = 'Calibri'
    style.font.size = Pt(11)

    for raw_line in md_text.split('\n'):
        line = raw_line.rstrip()
        if not line.strip():
            doc.add_paragraph()
            continue
        # Headings
        if line.startswith('### '):
            doc.add_heading(line[4:].strip(), level=3)
        elif line.startswith('## '):
            doc.add_heading(line[3:].strip(), level=2)
        elif line.startswith('# '):
            doc.add_heading(line[2:].strip(), level=1)
        # Bullet lists
        elif line.lstrip().startswith('- ') or line.lstrip().startswith('* '):
            text = line.lstrip()[2:].strip()
            doc.add_paragraph(_clean_md_inline(text), style='List Bullet')
        # Numbered lists (1. 2. etc.)
        elif re.match(r'^\d+\.\s', line.lstrip()):
            text = re.sub(r'^\d+\.\s', '', line.lstrip())
            doc.add_paragraph(_clean_md_inline(text), style='List Number')
        # Horizontal rule
        elif line.strip() == '---':
            doc.add_paragraph('_' * 40)
        else:
            p = doc.add_paragraph()
            _add_runs_with_formatting(p, line)

    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _clean_md_inline(text: str) -> str:
    """Strip basic markdown inline formatting markers."""
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    text = re.sub(r'`(.+?)`', r'\1', text)
    return text


def _add_runs_with_formatting(paragraph, text: str) -> None:
    """Add text to a docx paragraph, handling **bold** and *italic* inline."""
    # Pattern to split on **bold** and *italic*
    pattern = re.compile(r'(\*\*[^*]+\*\*|\*[^*]+\*)')
    parts = pattern.split(text)
    for part in parts:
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


def md_to_pdf_bytes(md_text: str, title: str = "Bowen Report") -> bytes:
    """Convert markdown text to a PDF file, returned as bytes."""
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem
    from reportlab.lib.enums import TA_LEFT
    from io import BytesIO

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter,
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

    story = []
    for raw_line in md_text.split('\n'):
        line = raw_line.rstrip()
        if not line.strip():
            story.append(Spacer(1, 6))
            continue
        # Escape HTML special chars for reportlab
        def fmt(t):
            t = (t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))
            # Bold
            t = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', t)
            # Italic
            t = re.sub(r'\*([^*]+?)\*', r'<i>\1</i>', t)
            return t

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
    return buf.getvalue()


@st.dialog("Section text", width="large")
def _show_section_dialog() -> None:
    result = st.session_state.get("_dialog_result", {})
    doc    = result.get("doc_name", "")
    title  = result.get("section_title", "")
    page   = result.get("page")
    chunk_pos   = result.get("chunk_pos")
    doc_total   = result.get("doc_chunk_count", 1)

    parts = [doc]
    if title:
        parts.append(title)
    if page:
        parts.append(f"p. {page}")
    elif chunk_pos and doc_total > 1:
        parts.append(f"~{round(chunk_pos / doc_total * 100)}% through document")
    st.caption(" · ".join(parts))
    if result.get("ocr"):
        conf = result.get("ocr_confidence")
        st.warning("This text was read from a scan by OCR"
                   + (f" (mean word confidence {conf:.0f}%)" if conf else "")
                   + " and may contain recognition errors. Check any quotation against the "
                     "original page before relying on it.")
    st.divider()
    body = _format_chunk_text(result.get("text", ""))
    if result.get("exact_needle"):                       # Exact phrase search (spec E9)
        needle, match, case = result["exact_needle"]
        body = exact_match.highlight(body, needle, "**", match, case)
    st.markdown(body)


def _ocr_doc_names(idx) -> set:
    """Documents whose text came from OCR (computed once per loaded index)."""
    if getattr(idx, "_ocr_docs", None) is None:
        idx._ocr_docs = {c["doc_name"] for c in idx.chunks if c.get("ocr")}
    return idx._ocr_docs


def _score_color(result: dict) -> str:
    score = result.get("score", 0)
    if result.get("mode") in ("keyword", "exact"):
        return "#7c3aed"
    if isinstance(score, float):
        if score > 0.4:
            return "#16a34a"
        if score > 0.15:
            return "#ca8a04"
    return "#6b7280"


def _result_card(result: dict, checkbox_key: str):
    """Render a single search result card with checkbox."""
    author  = doc_author(result["doc_name"])
    color   = _score_color(result)
    if result.get("exact_needle"):                       # centred on the match, marked
        needle, match, case = result["exact_needle"]
        excerpt = exact_match.snippet(result["text"], needle, match, case, mark="**")
    else:
        excerpt = re.sub(r'\s+', ' ', result["text"][:220]).strip() + "…"
    page    = result.get("page")

    col_cb, col_body, col_view = st.columns([0.04, 0.88, 0.08])
    with col_cb:
        checked = st.checkbox("Select", key=checkbox_key, label_visibility="collapsed")
    with col_body:
        badges = (
            f'<span style="background:{color};color:white;padding:2px 8px;'
            f'border-radius:4px;font-size:11px;margin-right:4px">{result["score_label"]}</span>'
        )
        if author != "Unknown":
            badges += (
                f'<span style="background:#7c3aed;color:white;padding:2px 8px;'
                f'border-radius:4px;font-size:11px;margin-right:4px">{author}</span>'
            )
        if page:
            badges += (
                f'<span style="background:#475569;color:white;padding:2px 8px;'
                f'border-radius:4px;font-size:11px;margin-right:4px">p.{page}</span>'
            )
        else:
            chunk_pos = result.get("chunk_pos")
            doc_total = result.get("doc_chunk_count", 1)
            if chunk_pos and doc_total > 1:
                pct = round(chunk_pos / doc_total * 100)
                badges += (
                    f'<span style="background:#64748b;color:white;padding:2px 8px;'
                    f'border-radius:4px;font-size:11px;margin-right:4px">~{pct}%</span>'
                )
        if result.get("ocr"):
            badges += (
                '<span title="Read from a scan by OCR; may contain recognition errors" '
                'style="background:#b45309;color:white;padding:2px 8px;'
                'border-radius:4px;font-size:11px;margin-right:4px">OCR</span>'
            )
        st.markdown(
            f'{badges}<strong style="font-size:13px">{result["doc_name"]}</strong>',
            unsafe_allow_html=True
        )
        st.caption(excerpt)
    with col_view:
        if st.button("↗", key=f"view_{checkbox_key}", use_container_width=True):
            st.session_state["_dialog_result"] = result
            _show_section_dialog()
    return checked


# ══════════════════════════════════════════════════════════════════════════════
# Pages
# ══════════════════════════════════════════════════════════════════════════════

EXACT_SEARCH_MODE = ("Exact phrase (every passage)", "exact")   # spec E9


def _exact_presence_panel(info: dict, shown: int) -> None:
    """Corpus counts and the per-document list for an Exact phrase search.

    Purpose: show where a phrase occurs across the whole corpus, even when the passage
        list below is cut to the Results number or narrowed by the author filter.
    Spec:    docs/spec_exact_match_search_v2.md#E9
    Tests:   test_exact_match.py::TestE9Display (hand-checked in the app)
    """
    p = info["presence"]
    summary = exact_match.presence_summary(p, info["needle"])
    (st.success if p["found"] else st.warning)(summary)
    if not p["found"]:
        return
    notes = []
    if info.get("author", "All authors") != "All authors":
        notes.append(f"{info['filtered']} of the {info['matched']} passages "
                     f"{'is' if info['filtered'] == 1 else 'are'} by {info['author']}")
    if shown < info.get("filtered", shown):
        notes.append(f"showing the first {shown} of {info['filtered']} passages "
                     "(raise Results to see more)")
    if notes:
        st.caption("; ".join(notes) + ". The counts above are for the whole corpus.")
    with st.expander(f"Documents containing it ({p['doc_count']})"):
        lines = []
        for d in p["docs"]:
            ocr = " · **OCR**" if d["ocr"] else ""
            locs = f"  \n{'; '.join(d['locators'])}" if d["locators"] else ""
            lines.append(f"- **{d['doc_name']}** — {d['hits']} hit{'s' if d['hits'] != 1 else ''}"
                         f" in {d['chunks']} passage{'s' if d['chunks'] != 1 else ''}{ocr}{locs}")
        st.markdown("\n".join(lines))


def page_search(idx: IndexManager):
    st.header("Search")

    # 40% controls panel | 60% results — wide enough for help= icons to render
    ctrl, results_col = st.columns([2, 3])

    with ctrl:
        query = st.text_area(
            "Query", height=100, placeholder="Enter your search query…",
            help="Enter keywords or a natural-language question about Bowen theory.",
        )

        mode_options = [
            ("Top Docs (recommended)", "top-docs"),
            ("Semantic (TF-IDF)",      "semantic"),
            ("Keyword",                "keyword"),
            ("Both",                   "both"),
        ]
        if EMBEDDING_AVAILABLE and idx.embed_matrix is not None:
            mode_options.append(("Embedding", "embedding"))
        if EMBEDDING_AVAILABLE and BM25_AVAILABLE and idx.embed_matrix is not None:
            mode_options.append(("Hybrid (BM25 + Embedding)", "hybrid"))
        mode_options.append(EXACT_SEARCH_MODE)

        mode_labels = [m[0] for m in mode_options]
        mode_values = [m[1] for m in mode_options]
        default_mode = st.session_state.get("default_search_mode", "hybrid")
        default_idx  = mode_values.index(default_mode) if default_mode in mode_values else 0

        mode_idx = st.selectbox(
            "Mode", range(len(mode_labels)),
            format_func=lambda i: mode_labels[i],
            index=default_idx,
            help=(
                "**Top Docs** — aggregates per document; best for most queries.\n\n"
                "**Semantic** — TF-IDF cosine similarity; fast, exact-vocabulary.\n\n"
                "**Keyword** — exact word matching with stemming; good for names.\n\n"
                "**Both** — merges semantic + keyword.\n\n"
                "**Embedding** — compares meaning, not words: a small language model "
                "(all-MiniLM-L6-v2) turns each passage and your query into a vector, so it "
                "finds passages that say the same thing in other words. **Semantic** differs: "
                "it matches only the words you typed, weighted by how rare they are, so it is "
                "precise on Bowen's own terms but misses paraphrases.\n\n"
                "**Hybrid** — runs BM25 (word matching, adjusted for passage length) and "
                "Embedding (meaning), then merges the two ranked lists with Reciprocal Rank "
                "Fusion, so passages both rank high come first; usually best overall.\n\n"
                "**Exact phrase** — every passage in the corpus that contains the phrase, "
                "with corpus-wide counts and a list of the documents. Not ranked by relevance "
                "or authority: passages with the most occurrences come first."
            ),
        )
        mode = mode_values[mode_idx]
        if mode == "exact":
            ex_match = st.selectbox(
                "Match", exact_match.MODES,
                help=("**word** — whole words: \"self\" does not match \"yourself\".\n\n"
                      "**substring** — anywhere, including inside words: \"nodal event\" "
                      "also matches \"nodal events\".\n\n"
                      "**regex** — a Python regular expression."),
            )
            ex_case = st.checkbox("Case-sensitive", value=False)

        top_k = st.number_input(
            "Results", min_value=1, max_value=200, value=15,
            help="Maximum number of results to return.",
        )
        use_boost = st.checkbox(
            "Authority boost", value=True,
            help=(
                "This prioritizes Bowen, Kerr, Papero as a source, but does not eliminate other sources. "
                "Bowen 3×, Kerr and Papero 2×, FSJ articles 1.3×, other named theorists 1.15×. The multiplier moves a result up the ranking (a 3× result in 30th place ranks with an unboosted 10th); it does not multiply the score."
            ),
        )

        authors       = ["All authors"] + all_known_authors()
        author_filter = st.selectbox(
            "Author filter", authors,
            help="Narrow results to a specific author.",
        )

        search_clicked = st.button("Search", type="primary", use_container_width=True)

        st.divider()
        staged = st.session_state.get("staged_chunks", [])
        if staged:
            st.success(f"{len(staged)} chunks staged for Report")
            if st.button("Clear staged", use_container_width=True):
                st.session_state.staged_chunks = []
                st.rerun()

    if search_clicked and query.strip():
        st.session_state.last_search_query = query.strip()
        st.session_state.exact_info = None
        with st.spinner("Searching…"):
            try:
                if mode == "exact":
                    needle = query.strip()
                    presence = idx.exact_presence(needle, mode=ex_match, case=ex_case)
                    results = [{**r, "score": r["hits"],
                                "score_label": f"{r['hits']} hit{'s' if r['hits'] != 1 else ''}",
                                "exact_needle": (needle, ex_match, ex_case)}
                               for r in idx.exact_search(needle, mode=ex_match, case=ex_case)]
                    st.session_state.exact_info = {"needle": needle, "presence": presence,
                                                   "matched": len(results)}
                elif mode == "top-docs":
                    results = idx.top_docs_search(query, top_chunks=300,
                                                  top_docs=top_k, use_boost=use_boost)
                elif mode == "semantic":
                    results = idx.semantic_search(query, top_k, use_boost=use_boost)
                elif mode == "keyword":
                    results = idx.keyword_search(query, top_k, use_boost=use_boost)
                elif mode == "embedding":
                    results = idx.embedding_search(query, top_k, use_boost=use_boost)
                elif mode == "hybrid":
                    results = idx.hybrid_search(query, top_k, use_boost=use_boost)
                else:
                    results = idx.combined_search(query, top_k, use_boost=use_boost)
            except (RuntimeError, ValueError, re.error) as e:
                st.error(f"Bad regular expression: {e}" if isinstance(e, re.error) else str(e))
                results = []

        if author_filter != "All authors":
            results = [r for r in results if doc_author(r["doc_name"]) == author_filter]
        if st.session_state.exact_info is not None:
            st.session_state.exact_info["filtered"] = len(results)
            st.session_state.exact_info["author"] = author_filter
            results = results[:top_k]

        for key in list(st.session_state.keys()):
            if key.startswith("sel_"):
                del st.session_state[key]

        st.session_state.search_results = results
        # Sync boost setting to Report tab
        st.session_state.rpt_boost = use_boost

    with results_col:
        results = st.session_state.get("search_results", [])
        exact_info = st.session_state.get("exact_info")
        if exact_info:
            _exact_presence_panel(exact_info, len(results))
        if not results:
            if not exact_info:
                st.info("Run a search to see results.")
        else:
            sel_col1, sel_col2, sel_col3, sel_col4 = st.columns([1, 1, 1.5, 0.5])
            with sel_col1:
                if st.button("Select All"):
                    for i, r in enumerate(results):
                        st.session_state[f"sel_{r.get('id', i)}"] = True
                    st.rerun()
            with sel_col2:
                if st.button("Clear selection"):
                    for i, r in enumerate(results):
                        st.session_state[f"sel_{r.get('id', i)}"] = False
                    st.rerun()
            with sel_col3:
                if st.button(
                    "Stage selected for Report", type="primary",
                    help="Save checked results to include in a Report. Optional — you can also go to Report and do a fresh retrieval.",
                ):
                    selected = [results[i] for i, r in enumerate(results)
                                if st.session_state.get(f"sel_{r.get('id', i)}", False)]
                    if selected:
                        st.session_state.staged_chunks = selected
                        st.success(f"{len(selected)} chunks staged.")
                    else:
                        st.warning("Select at least one result first.")
            with sel_col4:
                if st.button("?", key="help_stage_workflow", use_container_width=True):
                    st.session_state["show_stage_help"] = not st.session_state.get("show_stage_help", False)
                    st.rerun()

            if st.session_state.get("show_stage_help", False):
                st.info(
                    "**Report Workflow Options:**\n\n"
                    "**Option 1: Fresh Retrieval (recommended for most queries)**\n"
                    "1. Run a search to find relevant sources\n"
                    "2. Go to the Report tab\n"
                    "3. Enter your topic and click \"Generate Report\"\n"
                    "4. Report retrieves fresh chunks for that query\n\n"
                    "**Option 2: Use Selected Results**\n"
                    "1. Run a search\n"
                    "2. Use Select/Clear to filter results\n"
                    "3. Click \"Stage selected for Report\" to save them\n"
                    "4. Go to Report tab and generate\n"
                    "5. Report combines your staged chunks + fresh retrieval\n\n"
                    "**When to stage:**\n"
                    "✓ You found specific sources you want to highlight\n"
                    "✓ You want to pre-filter low-quality results\n"
                    "✗ You just want fresh results—no need to stage"
                )

            _rc, _hc = st.columns([9, 1])
            with _rc:
                st.caption(f"{len(results)} results" + (" (most occurrences first)" if exact_info else ""))
            with _hc:
                if st.button("?", key="help_score_badges", use_container_width=True):
                    st.session_state["show_help_badges"] = not st.session_state.get("show_help_badges", False)
                    st.rerun()
            if st.session_state.get("show_help_badges", False):
                st.info(
                    "**Score badges**\n\n"
                    "| Badge | Mode | Meaning |\n"
                    "|---|---|---|\n"
                    "| `45%` | Top Docs | Aggregate similarity across best chunks for that document |\n"
                    "| `45% ×3 ★` | Semantic (TF-IDF) | Cosine similarity; ×3 ★ = authority-boosted source |\n"
                    "| `45% ⬡` | Hybrid | Reciprocal Rank Fusion (RRF) score; ⬡ marks Hybrid mode |\n"
                    "| `45% ⬡ ×2 ★` | Hybrid + boosted | RRF score (unboosted); ×2 ★ = authority multiplier applied to its rank |\n"
                    "| `45% ✦` | Embedding | Cosine similarity on sentence-transformer vectors |\n"
                    "| `6 hits phrase ×3 ★` | Keyword | Hit count; *phrase* = the words appear together; ×3 = authority multiplier |\n"
                    "| `3.42 ×3 ★` | BM25 | BM25 relevance score |\n"
                    "| `4 hits` | Exact phrase | Occurrences of the phrase in the passage (no boost) |\n\n"
                    "**Authority boost (★):** Bowen ×3, Kerr and Papero ×2, "
                    "Family Systems Journal ×1.3, named theorists ×1.15. The score shown is the raw "
                    "relevance; the multiplier moves the result up the ranking (a ×3 result in 30th place "
                    "ranks with an unboosted 10th). "
                    "Toggle off with the **Authority boost** checkbox to rank by raw score only."
                )
            st.divider()

            for i, result in enumerate(results):
                cb_key = f"sel_{result.get('id', i)}"
                _result_card(result, cb_key)


def page_chat(idx: IndexManager):
    st.header("Chat")

    # ── Interaction mode selector ─────────────────────────────────────────────
    _interaction_modes = ["Standard", "Interview", "Coach", "Quiz"]
    _prev_mode = st.session_state.get("chat_interaction_mode", "Standard")
    _mode_descriptions = {
        "Standard":  "Ask questions; the AI answers from the source corpus.",
        "Interview": "The AI interviews you about your family system using Bowen concepts.",
        "Coach":     "The AI coaches you in applying Bowen theory to your own functioning.",
        "Quiz":      "The AI quizzes you on Bowen theory, one question at a time with scoring.",
    }
    im_col, imdesc_col = st.columns([2, 5])
    with im_col:
        _selected_mode = st.selectbox(
            "Mode",
            _interaction_modes,
            index=_interaction_modes.index(_prev_mode),
            key="chat_interaction_mode_sel",
        )
    with imdesc_col:
        st.write("")
        st.caption(_mode_descriptions[_selected_mode])

    if _selected_mode != _prev_mode:
        st.session_state["chat_interaction_mode"] = _selected_mode
        opening = _CHAT_MODE_OPENINGS.get(_selected_mode)
        st.session_state.chat_history = (
            [{"role": "assistant", "content": opening, "sources": []}]
            if opening else []
        )
        st.rerun()

    _chat_mode = st.session_state.get("chat_interaction_mode", "Standard")

    st.divider()

    # Single compact row — retrieval options
    cc1, cc2, cc3, cc4, cc5, cc6 = st.columns([2, 1, 1, 2, 1, 1])

    chat_mode_opts = ["top-docs", "semantic", "keyword", "both"]
    if EMBEDDING_AVAILABLE and idx.embed_matrix is not None:
        chat_mode_opts.insert(0, "embedding")
        if BM25_AVAILABLE:
            chat_mode_opts.insert(1, "hybrid")
    default_mode     = st.session_state.get("default_search_mode", "hybrid")
    chat_default_idx = chat_mode_opts.index(default_mode) if default_mode in chat_mode_opts else 0

    with cc1:
        chat_mode = st.selectbox("Mode", chat_mode_opts, index=chat_default_idx,
                                 key="chat_mode_sel")
    with cc2:
        chat_k = st.number_input("Chunks", min_value=3, max_value=100, value=12,
                                 key="chat_k_inp")
    with cc3:
        chat_boost = st.checkbox(
            "Boost", value=True, key="chat_boost_cb",
            help=(
                "This prioritizes Bowen, Kerr, Papero as a source, but does not eliminate other sources. "
                "Bowen 3×, Kerr and Papero 2×, FSJ articles 1.3×, other named theorists 1.15×. The multiplier moves a result up the ranking (a 3× result in 30th place ranks with an unboosted 10th); it does not multiply the score."
            ),
        )
    with cc4:
        chat_authors = ["All authors"] + all_known_authors()
        chat_author  = st.selectbox("Author", chat_authors, key="chat_author_sel")
    with cc5:
        st.write("")
        if st.button("Clear", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    with cc6:
        st.write("")
        if st.button("?", key="chat_help_btn", use_container_width=True):
            st.session_state["show_chat_help"] = not st.session_state.get("show_chat_help", False)

    if st.session_state.get("show_chat_help", False):
        st.info(
            "**Mode** — how source chunks are retrieved "
            "(Hybrid = BM25 + Embedding, best overall).\n\n"
            "**Chunks** — number of source passages retrieved per question.\n\n"
            "**Boost** — apply authority weighting (Bowen 3×, Kerr and Papero 2×; the multiplier applies to a result's rank).\n\n"
            "**Author** — restrict retrieval to a specific author's works."
        )

    # Display history
    for msg_idx, msg in enumerate(st.session_state.chat_history):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander(f"Sources ({len(msg['sources'])} docs)"):
                    for src_idx, src in enumerate(msg["sources"]):
                        sc, vc = st.columns([5, 1])
                        with sc:
                            st.caption(f"**{src['doc']}**"
                                       + (" *(scan, OCR)*" if src['doc'] in _ocr_doc_names(idx) else "")
                                       + f" — {src['excerpt']}…")
                        with vc:
                            chunk = next((c for c in idx.chunks
                                          if c["doc_name"] == src["doc"]), None)
                            if chunk and st.button("↗",
                                                   key=f"chat_view_{msg_idx}_{src_idx}"):
                                st.session_state["_dialog_result"] = chunk
                                _show_section_dialog()

    # Input
    _placeholders = {
        "Standard":  "Ask about Bowen theory…",
        "Interview": "Respond to the question above…",
        "Coach":     "Share what's on your mind…",
        "Quiz":      "Type your answer…",
    }
    if prompt := st.chat_input(_placeholders.get(_chat_mode, "Ask about Bowen theory…")):
        with st.chat_message("user"):
            st.markdown(prompt)

        # Retrieve chunks
        try:
            if chat_mode == "top-docs":
                chunks = idx.top_docs_search(prompt, top_chunks=300,
                                             top_docs=chat_k, use_boost=chat_boost)
            elif chat_mode == "semantic":
                chunks = idx.semantic_search(prompt, chat_k, use_boost=chat_boost)
            elif chat_mode == "keyword":
                chunks = idx.keyword_search(prompt, chat_k, use_boost=chat_boost)
            elif chat_mode == "embedding":
                chunks = idx.embedding_search(prompt, chat_k, use_boost=chat_boost)
            elif chat_mode == "hybrid":
                chunks = idx.hybrid_search(prompt, chat_k, use_boost=chat_boost)
            else:
                chunks = idx.combined_search(prompt, chat_k, use_boost=chat_boost)
        except RuntimeError as e:
            st.error(str(e))
            return

        if chat_author != "All authors":
            chunks = [c for c in chunks if doc_author(c["doc_name"]) == chat_author]
            if not chunks:
                st.error(f"No chunks found for author: {chat_author}")
                return

        # Exact-match guard (spec E6): passages containing the user's phrase reach the
        # model when any exist (within the author filter), k unchanged.
        try:
            chunks, _, ex_reason, ex_presence = exact_match.exact_guard(
                idx, prompt, chunks, k=chat_k,
                keep=(None if chat_author == "All authors"
                      else lambda c: doc_author(c["doc_name"]) == chat_author))
        except (ValueError, RuntimeError) as e:
            st.error(f"Exact-match check failed: {e}")
            return

        current_content, verification, docs = build_chat_message(
            idx, chunks, prompt, ex_presence, ex_reason)
        messages_to_send = [{"role": m["role"], "content": m["content"]}
                            for m in st.session_state.chat_history] + [
            {"role": "user", "content": current_content}
        ]

        _mode_systems = {
            "Interview": INTERVIEW_SYSTEM_PROMPT,
            "Coach":     COACH_SYSTEM_PROMPT,
            "Quiz":      QUIZ_SYSTEM_PROMPT,
        }
        system = _mode_systems.get(
            st.session_state.get("chat_interaction_mode", "Standard"),
            st.session_state.get("system_prompt", SYSTEM_PROMPT),
        )

        with st.chat_message("assistant"):
            st.caption(verification)
            try:
                response = st.write_stream(_llm_stream(messages_to_send, system))
            except usage_limit.UsageLimitError as e:
                st.warning(str(e))
                return
            except Exception as e:
                st.error(f"LLM error: {e}")
                return
            # An all-thinking reply has no text; storing it would put an empty assistant
            # turn in history, which the next API call rejects.
            if not isinstance(response, str) or not response.strip():
                st.error("No answer: the model returned no text (its token budget went to thinking). Try again or ask a shorter question.")
                return

            doc_names = sorted(set(c["doc_name"] for c in chunks))
            sources   = [{"doc": d,
                          "excerpt": re.sub(r'\s+', ' ', next(
                              (c["text"][:150] for c in chunks if c["doc_name"] == d), ""))
                          } for d in doc_names]
            # Key index this message will have once appended to history:
            # chat_history currently has N items; user appended first → N,
            # assistant appended second → N+1.
            cur_msg_idx = len(st.session_state.chat_history) + 1
            with st.expander(f"Sources used ({len(doc_names)} docs)"):
                for src_idx, src in enumerate(sources):
                    sc, vc = st.columns([5, 1])
                    with sc:
                        st.caption(f"**{src['doc']}**"
                                   + (" *(scan, OCR)*" if src['doc'] in _ocr_doc_names(idx) else "")
                                   + f" — {src['excerpt']}…")
                    with vc:
                        chunk = next((c for c in idx.chunks
                                      if c["doc_name"] == src["doc"]), None)
                        if chunk and st.button("↗",
                                               key=f"chat_view_{cur_msg_idx}_{src_idx}"):
                            st.session_state["_dialog_result"] = chunk
                            _show_section_dialog()

        # Bare Q&A stored in history (no chunks)
        st.session_state.chat_history.append({"role": "user",      "content": prompt})
        st.session_state.chat_history.append({"role": "assistant", "content": response,
                                               "sources": sources})


def page_report(idx: IndexManager):
    st.header("Report Generator")

    query = st.text_area(
        "Topic / Question", height=80,
        value=st.session_state.get("last_search_query", ""),
        placeholder='e.g. "What does Bowen theory say about triangles?"',
        help="The question or topic the report will address. Pre-filled from your last search.",
    )

    # Single row: Retrieve | Mode | Target words
    rc1, rc2, rc3 = st.columns([1, 2, 1])
    with rc1:
        rpt_k = st.number_input(
            "Retrieve top", min_value=5, max_value=150, value=30,
            help=(
                "How many source chunks to retrieve and pass to the LLM. "
                "More = broader coverage but slower and costlier. "
                "30 is a good starting point; use 50+ for broad topics."
            ),
        )
        st.session_state.rpt_k = rpt_k
    with rc2:
        rpt_mode_opts = ["top-docs (recommended)", "semantic", "keyword", "both"]
        if EMBEDDING_AVAILABLE and idx.embed_matrix is not None:
            rpt_mode_opts.append("embedding")
            if BM25_AVAILABLE:
                rpt_mode_opts.append("hybrid")
        default_mode    = st.session_state.get("default_search_mode", "hybrid")
        rpt_mode_values = [o.split(" ")[0] for o in rpt_mode_opts]
        rpt_default_idx = rpt_mode_values.index(default_mode) if default_mode in rpt_mode_values else 0
        rpt_mode = st.selectbox(
            "Mode", rpt_mode_opts, index=rpt_default_idx,
            help=(
                "Search method used to retrieve source chunks.\n\n"
                "**Hybrid** — best overall coverage.\n\n"
                "**Top Docs** — fast; good for well-indexed topics.\n\n"
                "**Keyword** — good for names and specific terms."
            ),
        )
        st.session_state.rpt_mode = rpt_mode.split(" ")[0]
    with rc3:
        target_words = st.number_input(
            "Target words", min_value=500, max_value=10000, value=2000, step=500,
            help=(
                "Approximate minimum word count for the generated report. "
                "2000 is a solid summary; 4000+ for a deep dive."
            ),
        )

    cb1, cb2 = st.columns(2)
    with cb1:
        # Use session state as the source of truth for boost setting
        st.session_state.rpt_boost = st.checkbox(
            "Authority boost",
            value=st.session_state.get("rpt_boost", True),
            help=(
                "This prioritizes Bowen, Kerr, Papero as a source, but does not eliminate other sources. "
                "Bowen 3×, Kerr and Papero 2×, FSJ articles 1.3×, other named theorists 1.15×. The multiplier moves a result up the ranking (a 3× result in 30th place ranks with an unboosted 10th); it does not multiply the score."
            ),
        )
    with cb2:
        include_appendix = st.checkbox(
            "Include sources as Appendix",
            help="Appends the full formatted text of every cited source after the report body.",
        )

    staged = st.session_state.get("staged_chunks", [])
    if staged:
        st.info(f"{len(staged)} chunks staged from Search will make up this report.")
        if st.button("Clear staged"):
            st.session_state.staged_chunks = []
            st.rerun()

    col_gen, col_clear = st.columns([1, 4])
    with col_gen:
        generate = st.button("Generate Report", type="primary")

    if generate:
        if not query.strip():
            st.warning("Enter a topic or question.")
            return

        with st.spinner("Gathering sources…"):
            try:
                chunks = _gather_chunks(idx, query)
            except RuntimeError as e:
                st.error(str(e))
                return

        # Exact-match guard (spec E6/E8). Hand-staged excerpts are used as staged: no
        # passages are added, and the verification block says so.
        staged = bool(st.session_state.get("staged_chunks"))
        try:
            chunks, _, ex_reason, ex_presence = exact_match.exact_guard(
                idx, query, chunks, k=len(chunks) if staged else st.session_state.get("rpt_k", 30),
                union=not staged)
        except (ValueError, RuntimeError) as e:
            st.error(f"Exact-match check failed: {e}")
            return

        if not chunks:
            st.warning("No relevant sources found.")
            return
        verification = exact_match.verification_block(
            ex_presence, chunks, ex_reason,
            note=("These excerpts were hand-staged on the Search page; no exact-match "
                  "passages were added." if staged else ""))

        # Each retrieved chunk is its own citable unit with a precise locator
        # (chapter + paragraph, or page). No context-window expansion — that would
        # smear one chunk across several paragraphs and make its locator wrong.
        num_to_chunk = dict(enumerate(chunks, start=1))
        num_to_record = {n: citations.record_from_chunk(
            c, st.session_state.get("sources") or SOURCES) for n, c in num_to_chunk.items()}

        context_parts, refs_md_lines = [], []
        for n, c in num_to_chunk.items():
            loc = citations.passage_locator(c)
            tag = f" — {loc}" if loc else ""
            context_parts.append(f"### [[{n}]] {c['doc_name']}{tag}\n{c['text']}")
            refs_md_lines.append(f"[[{n}]] {c['doc_name']}{tag}")
        context = "\n\n---\n\n".join(context_parts)
        refs_md = "\n".join(refs_md_lines)
        st.session_state.last_rpt_context = context

        prompt = build_report_prompt(query, context, refs_md, len(num_to_chunk),
                                     target_words, verification=verification)

        st.subheader("Report")
        st.caption(verification)
        system = st.session_state.get("system_prompt", SYSTEM_PROMPT)
        style  = citations.normalize_style(
            st.session_state.get("citation_style", citations.DEFAULT_STYLE))
        report_ph = st.empty()
        try:
            acc: list = []
            # The model (esp. deepseek reasoning) analyzes all sources before emitting any
            # text, so nothing streams for the first ~10-60s. Show a spinner so the user
            # knows it is working; it clears once text starts arriving / on completion.
            with st.spinner("Reading the sources and writing the report — the model analyzes "
                            "everything before it starts writing, which can take up to a minute…"):
                for tok in _llm_stream([{"role": "user", "content": prompt}], system,
                                       min_budget=_report_min_budget()):
                    acc.append(tok)
                    if len(acc) % 12 == 0:          # throttle live re-render
                        report_ph.markdown("".join(acc))
            result = "".join(acc)
        except usage_limit.UsageLimitError as e:
            st.warning(str(e))
            return
        except Exception as e:
            st.error(f"LLM error: {e}")
            return

        if not result.strip():
            # Empty body but the call succeeded: the model produced no text (e.g. its whole
            # token budget went to internal reasoning). Fail loud instead of showing a
            # misleading references-only page.
            report_ph.empty()
            st.error("The model returned no report text — it may have spent its entire token "
                     "budget on internal reasoning. Try again, or lower **Retrieve top N** on "
                     "the form above so there is less for the model to reason over.")
            return

        # Rewrite [[N]] markers into the chosen style and append the reference list (shared
        # with bowen_ask.py; never raises, a bad record degrades to plain references).
        final_report, note, warn = citations.assemble_report(
            result, num_to_record, num_to_chunk, style)
        report_ph.markdown(final_report)                 # final view replaces raw stream
        (st.warning if warn else st.caption)(note)
        st.session_state.last_report = final_report

        # Build appendix from source texts (chunk-level, with locators)
        if include_appendix and num_to_chunk:
            appendix_parts = ["\n\n---\n\n## Appendix: Source Texts\n"]
            for n, c in num_to_chunk.items():
                loc = citations.passage_locator(c)
                tag = f" — {loc}" if loc else ""
                appendix_parts.append(f"\n### [{n}] {c['doc_name']}{tag}\n")
                appendix_parts.append(_format_chunk_text(c["text"]) + "\n")
                appendix_parts.append("\n---\n")
            st.session_state.last_rpt_appendix = "\n".join(appendix_parts)
        else:
            st.session_state.last_rpt_appendix = ""

    # Show chunks used (after generation)
    if st.session_state.get("last_rpt_context"):
        with st.expander("Audit: show chunks sent to LLM"):
            sections = re.split(r'\n\n---\n\n', st.session_state.last_rpt_context)
            for section in sections:
                lines     = section.strip().split('\n', 1)
                hdr       = lines[0].lstrip('#').strip()
                body      = re.sub(r'\n{3,}', '\n\n', lines[1].strip()) if len(lines) > 1 else ""
                st.markdown(f"**{hdr}**")
                st.text(body)
                st.divider()

    # Appendix (shown after audit, before download)
    if st.session_state.get("last_rpt_appendix"):
        with st.expander("Appendix: Source Texts"):
            st.markdown(st.session_state.last_rpt_appendix)

    # Download buttons — includes appendix when present
    if st.session_state.get("last_report"):
        full_download = st.session_state.last_report
        if st.session_state.get("last_rpt_appendix"):
            full_download += "\n\n" + st.session_state.last_rpt_appendix

        # Build a filename stem from the topic
        topic_stub = (st.session_state.get("last_search_query", "bowen_report")
                      .strip()[:50].replace(" ", "_").replace("/", "-").replace(":", ""))
        if not topic_stub:
            topic_stub = "bowen_report"

        st.markdown("**Download Report**")
        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                "📄 Markdown (.md)",
                data=full_download,
                file_name=f"{topic_stub}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with dl2:
            try:
                docx_bytes = md_to_docx_bytes(full_download)
                st.download_button(
                    "📝 Word (.docx)",
                    data=docx_bytes,
                    file_name=f"{topic_stub}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                )
            except Exception as e:
                st.warning(f"Word export unavailable: {e}")
        with dl3:
            try:
                pdf_bytes = md_to_pdf_bytes(full_download)
                st.download_button(
                    "📕 PDF (.pdf)",
                    data=pdf_bytes,
                    file_name=f"{topic_stub}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as e:
                st.warning(f"PDF export unavailable: {e}")


def _sources_editor():
    """Structured editor for sources.yml: pick a source, edit its bibliographic fields,
    preview the formatted reference, then Save (updates this session's records + writes
    the file) or Download (the durable path on Railway, whose filesystem is ephemeral)."""
    if "sources" not in st.session_state:
        st.session_state.sources = list(SOURCES)
    sources = st.session_state.sources
    if not sources:
        st.info("No sources.yml found. Run `python3 seed_sources.py` to create one, then reload.")
        return

    st.caption("Edits apply to this session's reports immediately. **On Railway, Save is not "
               "permanent** — the filesystem resets on redeploy. Use **Download** and commit the "
               "file to the repo for a lasting change.")

    flt = st.text_input("Filter", placeholder="type part of a document name or title…",
                        key="src_flt").lower()
    options = [i for i, r in enumerate(sources)
               if not flt or flt in str(r.get("pattern", "")).lower()
               or flt in str(r.get("title", "")).lower()]
    if not options:
        st.warning("No sources match that filter.")
        return

    def _label(i):
        r = sources[i]
        return ("✅ " if r.get("verified") else "◻️ ") + str(r.get("pattern", ""))[:70]

    idx = st.selectbox("Source", options, format_func=_label, key="src_sel")
    rec = sources[idx]

    c1, c2 = st.columns(2)
    with c1:
        authors_str = "; ".join(f"{a.get('given','')} {a.get('family','')}".strip()
                                for a in citations._authors_list(rec))
        f_authors = st.text_input("Authors — 'Given Family', separate multiple with ';'",
                                  value=authors_str, key=f"src_a_{idx}")
        f_year = st.text_input("Year", value=str(rec.get("year", "") or ""), key=f"src_y_{idx}")
        f_title = st.text_input("Title", value=rec.get("title", ""), key=f"src_t_{idx}")
        TYPES = ["book", "chapter", "article-journal", "speech", "interview",
                 "report", "webpage", "generic"]
        ct = rec.get("type", "generic")
        f_type = st.selectbox("Type", TYPES,
                              index=TYPES.index(ct) if ct in TYPES else len(TYPES) - 1,
                              key=f"src_ty_{idx}")
    with c2:
        f_pub = st.text_input("Publisher", value=rec.get("publisher", ""), key=f"src_p_{idx}")
        f_place = st.text_input("Publisher place", value=rec.get("publisher_place", ""),
                                key=f"src_pl_{idx}")
        f_cont = st.text_input("Journal / book title (for articles & chapters)",
                               value=rec.get("container_title", ""), key=f"src_c_{idx}")
        v1, v2, v3 = st.columns(3)
        f_vol = v1.text_input("Volume", value=str(rec.get("volume", "") or ""), key=f"src_v_{idx}")
        f_iss = v2.text_input("Issue", value=str(rec.get("issue", "") or ""), key=f"src_i_{idx}")
        f_pg = v3.text_input("Pages", value=str(rec.get("page", "") or ""), key=f"src_pg_{idx}")
    f_ver = st.checkbox("Verified — I have confirmed these details",
                        value=bool(rec.get("verified")), key=f"src_ve_{idx}")

    yr = f_year.strip()
    edited = dict(rec)
    edited.pop("_fallback", None)
    edited["authors"] = citations.parse_author_string(f_authors) if f_authors.strip() else []
    edited["year"] = int(yr) if yr.isdigit() else (yr or "n.d.")
    edited.update({"title": f_title.strip(), "type": f_type, "publisher": f_pub.strip(),
                   "publisher_place": f_place.strip(), "container_title": f_cont.strip(),
                   "volume": f_vol.strip(), "issue": f_iss.strip(), "page": f_pg.strip(),
                   "verified": f_ver})

    style = citations.normalize_style(st.session_state.get("citation_style", citations.DEFAULT_STYLE))
    st.markdown(f"**Reference preview ({style}):**")
    st.markdown("> " + citations.format_reference(edited, style))
    st.caption("In-text: " + (citations.format_intext(edited, style, number=idx + 1) or "—"))

    b1, b2 = st.columns(2)
    with b1:
        if st.button("💾 Save this source", use_container_width=True, key=f"src_save_{idx}"):
            sources[idx] = edited
            try:
                (BASE_DIR / "sources.yml").write_text(citations.dump_sources(sources),
                                                      encoding="utf-8")
                st.success("Saved. This session's reports now use the update. On Railway, also "
                           "Download and commit the file for a permanent change.")
            except Exception as e:
                st.warning(f"Updated for this session, but writing the file failed ({e}). "
                           "Use Download to keep your changes.")
    with b2:
        st.download_button("⬇ Download sources.yml", data=citations.dump_sources(sources),
                           file_name="sources.yml", mime="text/yaml",
                           use_container_width=True, key=f"src_dl_{idx}")


def page_settings():
    st.header("Settings")

    # ── Search defaults ──────────────────────────────────────────────────────
    st.subheader("Search Defaults")

    all_modes = [
        ("Hybrid (BM25 + Embedding) — recommended", "hybrid"),
        ("Top Docs",                                 "top-docs"),
        ("Semantic (TF-IDF)",                        "semantic"),
        ("Keyword",                                  "keyword"),
        ("Both (Semantic + Keyword)",                "both"),
        ("Embedding",                                "embedding"),
    ]
    all_mode_labels = [m[0] for m in all_modes]
    all_mode_values = [m[1] for m in all_modes]
    cur_default     = st.session_state.get("default_search_mode", "hybrid")
    cur_idx         = all_mode_values.index(cur_default) if cur_default in all_mode_values else 0

    chosen = st.selectbox(
        "Default search mode",
        range(len(all_mode_labels)),
        format_func=lambda i: all_mode_labels[i],
        index=cur_idx,
        help="Pre-selected mode on the Search, Report, and Chat pages when you first load them. "
             "Hybrid and Embedding require the embedding index to be built.",
    )
    st.session_state.default_search_mode = all_mode_values[chosen]

    if all_mode_values[chosen] in ("hybrid", "embedding") and not (
        EMBEDDING_AVAILABLE and getattr(_get_index(), "embed_matrix", None) is not None
    ):
        st.warning("Hybrid and Embedding modes require the embedding index. "
                   "If it is not available the pages will fall back to Top Docs.")

    st.divider()
    st.subheader("Citations")
    _cur_style = citations.normalize_style(
        st.session_state.get("citation_style", citations.DEFAULT_STYLE))
    _style = st.selectbox(
        "Citation style (Report references + in-text citations)",
        citations.STYLES,
        index=citations.STYLES.index(_cur_style),
        help="How the Report lists its references and formats in-text citations. "
             "APA/MLA/Chicago/Harvard use author–date or author–page; Vancouver is "
             "numbered [1]. Full citations read from sources.yml; missing fields show "
             "honestly (e.g. 'n.d.') and are never invented.",
    )
    st.session_state.citation_style = _style
    if "sources" not in st.session_state:
        st.session_state.sources = list(SOURCES)
    _srcs = st.session_state.sources
    _verified = sum(1 for r in _srcs if r.get("verified"))
    if _srcs:
        st.caption(f"sources.yml: {len(_srcs)} records, {_verified} verified. "
                   "Unverified records still cite with best-available data; verify the "
                   "works you cite (author, year, title, publisher) for exact references.")
    else:
        st.caption("No sources.yml found — references fall back to document filenames. "
                   "Run `python3 seed_sources.py` to create one.")

    with st.expander("✏️ Edit bibliographic records (sources.yml)"):
        _sources_editor()

    st.divider()
    st.subheader("LLM Provider")
    _providers = ["claude", "openai", "deepseek", "ollama"]
    _cur_provider = st.session_state.get("provider", "deepseek")
    if _cur_provider not in _providers:
        _cur_provider = "deepseek"
    provider = st.radio("Provider", _providers,
                        index=_providers.index(_cur_provider),
                        horizontal=True)
    st.session_state.provider = provider

    def _key_input(label: str, ss_key: str):
        existing = st.session_state.get(ss_key, "")
        if existing:
            st.caption(f"Key saved: ···{existing[-6:]}")
        new_val = st.text_input(
            label, value="", type="password",
            placeholder="Paste new key to update…" if existing else "Paste key here…",
        )
        if new_val:
            st.session_state[ss_key] = new_val

    if provider == "claude":
        st.subheader("Claude (Anthropic)")
        _key_input("API Key", "claude_key")
        model = st.selectbox("Model", CLAUDE_MODELS,
                             index=CLAUDE_MODELS.index(
                                 st.session_state.get("claude_model", CLAUDE_MODELS[0]))
                             if st.session_state.get("claude_model") in CLAUDE_MODELS else 0)
        st.session_state.claude_model = model

    elif provider == "openai":
        st.subheader("OpenAI")
        _key_input("API Key", "openai_key")
        model = st.selectbox("Model", OPENAI_MODELS,
                             index=OPENAI_MODELS.index(
                                 st.session_state.get("openai_model", OPENAI_MODELS[0]))
                             if st.session_state.get("openai_model") in OPENAI_MODELS else 0)
        st.session_state.openai_model = model

    elif provider == "deepseek":
        st.subheader("DeepSeek")
        _key_input("API Key", "deepseek_key")
        model = st.selectbox("Model", DEEPSEEK_MODELS,
                             index=DEEPSEEK_MODELS.index(
                                 st.session_state.get("deepseek_model", "deepseek-v4-flash"))
                             if st.session_state.get("deepseek_model") in DEEPSEEK_MODELS else 0)
        st.session_state.deepseek_model = model
        st.caption(f"Endpoint: {DEEPSEEK_BASE_URL}")

    else:
        st.subheader("Ollama (self-hosted)")
        st.info("Ollama must be running and accessible from the server. "
                "On Railway this requires a separately hosted Ollama instance.")
        url = st.text_input("Server URL", value=st.session_state.get("ollama_url",
                                                                       "http://localhost:11434"))
        st.session_state.ollama_url = url
        model = st.text_input("Model", value=st.session_state.get("ollama_model", "qwen2.5:7b"))
        st.session_state.ollama_model = model

    st.divider()
    st.subheader("System Prompt")
    sp = st.text_area("System Prompt", value=st.session_state.get("system_prompt", SYSTEM_PROMPT),
                      height=200)
    st.session_state.system_prompt = sp

    st.divider()
    if st.button("Test connection", type="primary"):
        with st.spinner("Testing…"):
            try:
                result = "".join(_llm_stream(
                    [{"role": "user", "content": "Reply with exactly: OK"}],
                    "You are a test assistant."
                ))
                if result.strip():
                    st.success(f"Connected — response: {result[:80]}")
                else:
                    st.error("Connected, but the model returned no text (its token budget went to thinking). Try again or ask a shorter question.")
            except usage_limit.UsageLimitError as e:
                st.warning(str(e))
            except Exception as e:
                st.error(f"Connection failed: {e}")


def page_index(idx: IndexManager):
    st.header("Index")

    if idx.loaded:
        docs  = len(set(c["doc_name"] for c in idx.chunks))
        st.metric("Documents", docs)
        st.metric("Chunks", f"{len(idx.chunks):,}")
        st.metric("Embeddings", "loaded" if idx.embed_matrix is not None else "not available")
        st.metric("BM25", "loaded" if idx.bm25 is not None else "not available")
    else:
        st.error("Index not loaded.")

    st.divider()
    st.info(
        "**To update the index:** rebuild locally with the desktop app "
        "(Index tab → Rebuild Index), then commit and push the updated "
        "`rag-document-search/references/` files. Railway redeploys automatically."
    )

    with st.expander("Document list"):
        for doc in idx.list_documents():
            author = doc_author(doc)
            boost  = authority_boost(doc)
            badge  = f" ★ {boost}×" if boost > 1.0 else ""
            st.caption(f"**{doc}**  —  {author}{badge}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

# Streamlit shows a row of changing icons at the top right while the script runs. Replace it
# with a single thinking face; the widget only exists while a run is in progress.
_RUNNING_INDICATOR_CSS = """
<style>
[data-testid="stStatusWidget"] > * { display: none !important; }
[data-testid="stStatusWidget"] { display: flex; align-items: center; gap: 0.35rem; }
[data-testid="stStatusWidget"]::before {      /* the face: bobs, tilts, changes expression */
    content: "\\1F914";
    font-size: 1.25rem;
    display: inline-block;
    transform-origin: 50% 80%;
    animation: bowen-bob 1.2s ease-in-out infinite, bowen-face 3.6s steps(1) infinite;
}
[data-testid="stStatusWidget"]::after {       /* "Thinking" with dots that fill in */
    content: "Thinking";
    font-size: 0.9rem;
    opacity: 0.75;
    animation: bowen-dots 1.6s steps(1) infinite;
}
@keyframes bowen-bob {
    0%, 100% { transform: translateY(0) rotate(-8deg); }
    50%      { transform: translateY(-4px) rotate(8deg); }
}
@keyframes bowen-face {
    0%   { content: "\\1F914"; }    /* thinking */
    30%  { content: "\\1F642"; }    /* slight smile */
    55%  { content: "\\1F9D0"; }    /* curious */
    80%  { content: "\\1F60A"; }    /* happy */
}
@keyframes bowen-dots {
    0%   { content: "Thinking"; }
    25%  { content: "Thinking."; }
    50%  { content: "Thinking.."; }
    75%  { content: "Thinking..."; }
}
</style>
"""


def main():
    st.set_page_config(
        page_title="Bowen Theory RAG",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_RUNNING_INDICATOR_CSS, unsafe_allow_html=True)

    _init_session()
    _ensure_visitor_id()
    _check_auth()

    idx = _get_index()

    _NAV = [
        ("Search",   "Find and browse source passages in the index. "
                     "Check results and stage them to carry into a Report."),
        ("Chat",     "Conversational Q&A with the literature. "
                     "Ask follow-up questions; each turn retrieves fresh source chunks."),
        ("Report",   "Generate a structured, cited research report on a topic. "
                     "Best for getting a comprehensive, referenced answer. "
                     "This is the core workflow for most users."),
        ("Index",    "Admin — view index statistics (document count, chunk count, embedding status). "
                     "Do not modify unless you are rebuilding the index."),
        ("Settings", "Admin — configure the LLM provider, API keys, default search mode, "
                     "and system prompt. Do not change unless you know what you are doing."),
        ("User Guide", "Full documentation — search modes, score badges, Chat, Report, "
                       "and admin workflows for index management and deployment."),
    ]

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Search"

    with st.sidebar:
        st.markdown("### Bowen Theory RAG")
        _provider = st.session_state.get("provider", "claude")
        _model = {
            "claude":   st.session_state.get("claude_model",   CLAUDE_MODELS[0]),
            "openai":   st.session_state.get("openai_model",   OPENAI_MODELS[0]),
            "deepseek": st.session_state.get("deepseek_model", "deepseek-v4-flash"),
            "ollama":   st.session_state.get("ollama_model",   "qwen2.5:7b"),
        }.get(_provider, _provider)
        if idx.loaded:
            docs  = len(set(c["doc_name"] for c in idx.chunks))
            embed = f" · {len(idx.embed_matrix):,} embeddings" if idx.embed_matrix is not None else ""
            st.markdown(
                f'<div style="font-size:12px;color:#4b5563;line-height:1.4;margin:0">'
                f'{docs} docs · {len(idx.chunks):,} chunks{embed}<br>'
                f'🤖 {_provider} · {_model}</div>',
                unsafe_allow_html=True,
            )
        if _provider != "ollama":
            _lim = _get_limiter()
            _left, _ = _lim.remaining(st.session_state.get("usage_uid", ""))
            _w = _lim.weight(_model)
            st.caption(f"Budget left today: {_left:,} of {_lim.per_user_cap:,} "
                       f"(resets 00:00 UTC)"
                       + (f" · this model counts ×{_w:g}" if _w != 1 else ""))
        st.divider()
        for _name, _desc in _NAV:
            _selected = st.session_state["nav_page"] == _name
            _nc, _hc = st.columns([5, 1])
            with _nc:
                if st.button(
                    ("▶ " if _selected else "") + _name,
                    use_container_width=True,
                    key=f"nav_{_name}",
                    type="primary" if _selected else "secondary",
                ):
                    st.session_state["nav_page"] = _name
                    st.session_state[f"show_help_{_name}"] = False
                    st.rerun()
            with _hc:
                if st.button("?", key=f"help_{_name}", use_container_width=True):
                    _tog = f"show_help_{_name}"
                    st.session_state[_tog] = not st.session_state.get(_tog, False)
                    st.rerun()
            if st.session_state.get(f"show_help_{_name}", False):
                st.info(_desc)
        st.divider()
        st.caption("Bowen Family Systems Theory research tool")

    page = st.session_state["nav_page"]

    if page == "Search":
        page_search(idx)
    elif page == "Chat":
        page_chat(idx)
    elif page == "Report":
        page_report(idx)
    elif page == "Index":
        page_index(idx)
    elif page == "Settings":
        page_settings()
    else:
        page_user_guide()


def page_user_guide():
    guide_path = BASE_DIR / "USER_GUIDE.md"
    if guide_path.exists():
        st.markdown(guide_path.read_text(encoding="utf-8"))
    else:
        st.error("USER_GUIDE.md not found. It should be in the project root directory.")


if __name__ == "__main__":
    main()
