# Bowen RAG — User Guide

**Bowen RAG** is a research tool for Bowen Family Systems Theory literature. It searches a private corpus of indexed source documents and uses an AI language model to synthesise answers grounded strictly in those sources — every claim is cited, and the model is instructed not to draw on outside knowledge.

There are two front-ends that share the same search engine:

| Front-end | When to use it |
|---|---|
| **Streamlit web app** (`streamlit_app.py`) | Browser access, Railway deployment, collaborative use |
| **Desktop GUI** (`bowen_rag_gui.py`) | Local Mac/Windows use, offline work |

This guide covers the Streamlit web app. The desktop GUI has the same features with a slightly different layout.

---

## Table of Contents

- [Part 1 — User Guide](#part-1--user-guide)
  - [Navigation](#navigation)
  - [Search](#search)
  - [Chat](#chat)
  - [Report](#report)
  - [Search Tips](#search-tips)
  - [Understanding Score Badges](#understanding-score-badges)
- [Part 2 — Admin Guide](#part-2--admin-guide)
  - [Environment Setup](#environment-setup)
  - [Adding Documents](#adding-documents)
  - [Rebuilding the Search Index](#rebuilding-the-search-index)
  - [Building the Embedding Index](#building-the-embedding-index)
  - [Processing Transcripts](#processing-transcripts)
  - [LLM Provider Configuration](#llm-provider-configuration)
  - [Authority Tiers](#authority-tiers)
  - [Exact Find (command line)](#exact-find-command-line)
  - [Railway Deployment](#railway-deployment)
  - [Desktop App Build](#desktop-app-build)

---

# Part 1 — User Guide

## Navigation

The sidebar has five pages. Use the nav buttons to switch pages; click the **?** beside each button for a one-line description of that page. The sidebar also shows the corpus size (documents, chunks, embeddings) and the active LLM provider and model.

---

## Search

**When to use Search:** You want to find specific passages in the corpus, read them in context, or select a set of excerpts to feed into a Report. Search is the best starting point for any research question.

### Running a search

1. Type your query in the search box and press **Enter** or click **Search**.
2. Results appear ranked by relevance. Each card shows the document name, a short excerpt, location badges, and a score badge.
3. Click **↗** on any card to open the full section text in a formatted popup.
4. Check the boxes on results you want to keep, then click **Stage selected for Report** to carry them into the Report page.

### Search modes

Choose the mode that matches how you are thinking about your question.

| Mode | When to use it | Why |
|---|---|---|
| **Top Docs** | Most queries — broad topics, concepts, questions about the theory | Aggregates chunk scores per document and returns the best match per source. Avoids returning five chunks from the same document and gives a wider view across the corpus. Best default. |
| **Semantic (TF-IDF)** | When you want Bowen's precise vocabulary to drive matching | Matches your query terms against all chunks using TF-IDF cosine similarity. Fast and exact-vocabulary. Use when you know Bowen uses a specific word and want passages that contain it. |
| **Keyword** | Proper names, exact phrases, specific technical terms | Every word must be present; counts word occurrences with simple stemming, and passages with your words together as a phrase come first. Reliable for names ("Papero", "Kerr"), diagnostic terms, or short phrases. Use quoted phrases (`"multigenerational transmission"`) to require an exact string. See [Quoted phrase search](#quoted-phrase-search-keyword-mode). |
| **Both** | When you are unsure whether vocabulary will match | Merges Semantic and Keyword results. Broader than either alone, but the combined score scale can be uneven — try Top Docs first. |
| **Embedding** | Conceptual questions where your phrasing may differ from the source | Uses a sentence-transformer neural model (`all-MiniLM-L6-v2`) to find passages that are *semantically similar* even if the exact words don't match. A query about "emotional autonomy" will find passages about "differentiation of self". Requires the embedding index to be built. |
| **Hybrid** | Highest-quality results for complex questions | Combines BM25 (vocabulary-based) and Embedding (semantic) using Reciprocal Rank Fusion. Best overall quality for nuanced research questions. Requires the embedding index. |
| **Exact phrase** | "Is this term in the sources, and where?" | Lists every passage that contains the phrase, not a top-ranked selection. See [Exact phrase search](#exact-phrase-search). |

**Recommended workflow:**
- Start with **Top Docs** or **Hybrid** for most questions.
- Switch to **Keyword** when searching for a specific name, phrase, or technical term.
- Use **Embedding** when your query is conceptual and you are not sure how Bowen would have phrased it.
- Use **Exact phrase** to find out whether, and where, a term occurs at all.

### Exact phrase search

Choose **Exact phrase (every passage)** in the Mode list (desktop app: the **Exact phrase (every passage)** mode button). The search scans every passage in the corpus, makes no AI call, and shows:

- **The corpus counts** — for example *"emotional programming" (word match): 91 occurrences in 65 passages across 22 documents (of 14,083 passages); 93 counting partial-word (loose) matches*. A loose match is the phrase inside a longer word ("emotional programmings") or with a lost space. These counts are always for the whole corpus, even when the list below is shorter. On the web page they are at the top of the results; in the desktop app they are in the status bar and in the Preview pane.
- **Documents containing it** — each document with its number of hits and passages, the locators (Ch. N ¶ M, ¶ M, or p. X) and an **OCR** flag for scanned documents. On the web page this is an expandable list; in the desktop app it is in the Preview pane until you click a passage.
- **The passages** — most occurrences first, up to the **Results** number. The excerpt on each card is taken from around the first match, and the phrase is marked (bold on the web page, yellow in the desktop Preview). Open a passage (**↗** on the web page, click the card in the desktop app) to read it with every occurrence marked. You can stage passages for a Report as in any other mode.

Options (on the web page they appear when Exact phrase is chosen; in the desktop app they are just below the mode buttons):
- **Match: word** (default) — whole words: "self" does not match "yourself"; "differentiation" matches "self-differentiation".
- **Match: substring** — anywhere, including inside words: "nodal event" also matches "nodal events".
- **Match: regex** — a Python regular expression, for example `programm(ed|ing)`. An invalid expression is reported as an error, not as "no matches".
- **Case-sensitive** — off by default.

Authority boost does not apply in this mode. The author filter narrows the passage list, and a note says how many of the passages are by that author; the counts stay corpus-wide. Line breaks, curly quotes and ligatures in the source do not stop a match. An occurrence broken across a line-end hyphen ("emo- tional") is not found; a few are missed this way.

### Authority boost

The **Authority boost** checkbox prioritizes Bowen, Kerr, and Papero as sources, but does **not** eliminate other sources. It moves results from those sources up the ranking: a passage from a Bowen lecture tape ranks above a passage from a secondary paper that matches about as well, but not above one that matches the query much better.

**When to leave it on (default):** Most research — you want primary Bowen and Kerr material to surface first.

**When to turn it off:** You want to compare all sources on equal footing, or you are specifically looking for secondary commentary and primary sources are crowding out the results.

**Carries over to Report:** If you turn off Authority boost on the Search page, the Report page will use the same setting automatically. You don't need to set it twice.

See [Authority Tiers](#authority-tiers) for the exact multipliers.

### Filtering by author

The author filter dropdown narrows results to a single author's documents. Use it when you want to see how a specific writer (e.g., Kerr, Papero, Friedman) addresses a topic, rather than the full corpus view.

### Quoted phrase search (Keyword mode)

In Keyword mode every word you type must be in the passage (words of two letters or fewer and common words such as "what", "family" and "theory" are ignored). Punctuation is ignored, so `programming?` matches "programming".

- `emotional cutoff` — finds passages containing both words. Passages where they appear together as the phrase "emotional cutoff" are listed first and marked **phrase**; passages with the two words apart come after them, even if they mention the words more often.
- `"emotional cutoff"` — finds only passages containing the exact phrase, as whole words (`"self"` does not match "yourself"). Line breaks and curly quotes in the source do not prevent a match. Phrase hits count 3× over individual word hits.

Mix quoted and unquoted terms: `"emotional cutoff" differentiation` finds chunks containing the exact phrase plus the word "differentiation".

### Viewing a full section

Click **↗** on any result card to open the full section text in a popup. The popup shows the document name, section title, and page or position information, with the text formatted for reading (not raw source markup). Use this to read context around an excerpt before deciding whether to stage it.

### Staging results for a Report

Staging is **optional**. You have two ways to feed sources into a Report:

**Option 1 — Fresh retrieval (simplest):**
Run a Search, then go directly to the Report page, enter your topic, and click Generate. The Report retrieves its own fresh chunks based on your topic.

**Option 2 — Stage specific results:**
Check the boxes on results you want to use, then click **Stage selected for Report**. The Report will use **only those staged chunks** — it does NOT do an additional fresh search. Use this when you've already found the specific sources you want to highlight.

When staged chunks are present, the Report page shows: *"N chunks staged from Search will make up this report."*

---

## Chat

**When to use Chat:** You want to explore a topic conversationally, ask follow-up questions, or think through a concept interactively. Chat is better than repeated Report generation for open-ended inquiry.

**When to use Report instead:** You want a structured, citable document suitable for sharing or saving.

### Chat interaction modes

The **Mode** selector at the top of the Chat page changes how the AI engages with you. Switching modes clears the current conversation and starts a fresh session in the new mode.

| Mode | When to use it | What the AI does |
|---|---|---|
| **Standard** | Research questions, looking something up, exploring a topic | Answers your questions from the retrieved source corpus. Default mode. |
| **Interview** | Exploring your own family system, reflective self-study | Takes the role of researcher-interviewer, exploring how you are doing in three areas: defining a self under relationship pressure, managing emotional reactivity, and maintaining emotional contact. Asks one question at a time, follows your lead, does not evaluate or interpret. |
| **Coach** | Working on your own functioning, applying theory to your own patterns | Focuses entirely on your own part in your system — not on what others are doing, and not on what you should do. Asks questions that help you see your own reactions, positions, and patterns more clearly. Never gives advice or tells you what to try. |
| **Quiz** | Testing your knowledge of Bowen theory, studying for clinical work | Asks one question at a time drawn from the source material, evaluates your answer against the sources, gives feedback with citations, and tracks your running score. |

**Interview and Coach modes** are grounded in the same source corpus as Standard mode — the AI's questions and reflections draw from Bowen and Kerr's actual writing, not generic therapy frameworks.

**Quiz mode** generates questions directly from retrieved source excerpts, so questions vary based on what the corpus contains on the topic you seed the conversation with.

### How Chat works

Each message you send triggers a fresh search of the corpus. The retrieved chunks are included as context for the AI's answer for that turn only — they are not stored in conversation history. Prior turns are kept as bare question-and-answer pairs, so the conversation context grows slowly regardless of how long the conversation goes.

This means:
- The AI always answers from fresh retrieval, not from memory of prior sources.
- You can explore many different facets of a topic without the context window filling up.
- Each answer is as well-sourced as the first.

### Sources expander

Every AI response shows a **Sources** expander beneath it. Expand it to see which document chunks were retrieved for that answer. Each source has a **↗** button to open the full section text. Use this to verify that the AI's answer is grounded in the source, and to read the passage in full context.

### Exact-match check and terminology warning

Retrieval returns the top passages by score, so a term can be in the corpus and still be missing from the passages the AI receives. Before each Chat answer and each Report, the app scans **every indexed passage** for the term and shows the result above the answer as an **EXACT-MATCH VERIFICATION** note, for example: *"emotional programming" occurs 91 times in 65 passages across 22 documents … 6 of the 32 excerpts provided contain it.* This count is computed by the program, not judged by the AI.

What the app checks: every phrase in "double quotes"; if there are none, the question with its question words removed ("What is", "What does Bowen mean by", "define", a trailing "mean" — the list is in `question_frames.yml`), when six words or fewer remain. *What is emotional programming?* is checked as "emotional programming". If fewer than 5 of the retrieved passages contain the term, the app adds passages that do (best first) until 5 do, dropping the lowest-ranked passages without it so the number of passages stays the same. Staged Report chunks are never changed; the note says so.

**When to use quotes.** Longer questions are not checked unless the term is quoted: *How does Bowen describe "emotional cutoff" in families?* Quotes also let you check exactly the term you mean when the question has other words around it.

The AI then opens its answer by restating that count. If none of the excerpts it received contain the term, it says so and labels anything drawn from related wording as an inference. It is not allowed to say on its own that a term is absent from the corpus. This matters in Bowen theory, where "emotional contact" and "emotional connection" are not interchangeable.

To see every document that contains a phrase, without the AI, run `python3 bowen_ask.py --find "emotional programming"` (see the Admin Guide).

Known gap: words hyphenated across a line in the original PDFs ("emo- tional") are not matched, so counts can be slightly low (4 occurrences of "emotional programming" are missed this way).

---

## Report

**When to use Report:** You want a structured written synthesis — suitable for notes, summaries, or sharing — with numbered citations and a reference list. Reports are generated in Markdown and can be downloaded.

### Controls

| Control | What it does | Guidance |
|---|---|---|
| **Retrieve top N** | How many source documents to pull in for the report | 15–20 for focused questions; 30–40 for broad topics or when the corpus is large. More sources = more complete report but longer generation time. |
| **Mode** | Which search method to use for retrieval | Hybrid or Embedding for nuanced topics; Keyword for reports built around specific terms or names. |
| **Target words** | Minimum word count for the generated report | 400–600 for a summary; 800–1200 for a detailed synthesis. The AI will expand to this length using only the provided sources. |
| **Chunks per source** *(desktop app only)* | How many text chunks to include per source document | 1–2 for broad coverage; 3–4 when you want depth on each source. Higher values use more of the context window. |
| **Authority boost** | Prioritizes Bowen, Kerr, Papero as sources (does not eliminate other sources) | Leave on for most reports; turn off when you specifically want secondary sources included on equal footing. Carries over from the Search page automatically. |
| **Include sources as Appendix** | Append full section texts after the report body | Use when you want a self-contained document with all sources readable in one place. Adds significant length. Included in the downloaded file. |
| **Citation style** | The style used for in-text citations and the References list | Vancouver (default), APA, MLA, Chicago, or Harvard. Set it in the Streamlit app under **Settings → Citations**, or on the **Report tab** in the desktop app. See [Citation style](#citation-style) below. |

### Report structure

Generated reports follow this three-part structure:

1. **Executive Summary** (300–500 words) — concise overview of the topic for quick reading
2. **Full Report** — in-depth treatment with sections covering Introduction & Definition, Theoretical Foundations, Key Dimensions, Relationships to Other Concepts, Clinical Presentation, Clinical Implications, Direct Quotations, and Gaps & Limitations
3. **References** — appears once, at the end. In the **web app** each cited passage is listed in number order with its chapter and paragraph (or page), for example `3. Kerr, Bowen (1988) *Family Evaluation* [Ch. 10, ¶ 291–292]. In *Family Evaluation: An Approach Based on Bowen Theory*.`, and a closing line tells you how many of those passages rest on automatically extracted, unverified bibliographic details. In the **desktop app** the list is formatted in your chosen citation style (for author–date styles only the works actually cited, alphabetically; for Vancouver the cited works keep their numbers).

### Citation style

The Report formats its in-text citations in one of five styles (in the desktop app the reference list follows the same style; the web app's reference list is always the passage-by-passage format described above). Set it once in **Settings → Citations** (Streamlit web app) or on the **Report tab** (desktop app); it applies to every report you generate until you change it.

| Style | In-text looks like | Reference list |
|---|---|---|
| **Vancouver** (default) | [1] — the number matches that source's entry in the reference list | Numbered, in source-list order |
| **APA** | (Bowen, 1978) — quotes add a page: (Bowen, 1978, p. 45) | Alphabetical by author |
| **MLA** | (Bowen 45) | Alphabetical by author |
| **Chicago** (author–date) | (Bowen 1978, 45) | Alphabetical by author |
| **Harvard** | (Bowen, 1978, p. 45) | Alphabetical by author |

**Where the citation data comes from.** The index stores author, year, title and chapter for every passage, extracted automatically from the book or the document header (`chapter_map.yml`, `headers_candidates.yml`) — these are **not verified**. A separate file, **`sources.yml`**, holds hand-editable records; a record you mark `verified: true` overrides the extracted data, and an unverified one only fills a missing author or title (never a year). An admin creates it by running `seed_sources.py` (see [Bibliography — sources.yml](#bibliography--sourcesyml) in the Admin guide). Until a source is verified there, its citation shows only what is known — a missing year appears as **`n.d.`** ("no date") — and the report's closing line says how many cited passages are unverified. **The app never invents a citation detail.** For polished references, verify the works you cite in `sources.yml`.

**Quotes.** When the report quotes a specific passage and the source is a PDF with a known page, the in-text citation includes the page (e.g. `p. 45`). Text sources without page numbers cite without a locator.

### Staged chunks

If you staged chunks from the Search page, they appear listed above the Generate button. The report will be built using **only those staged chunks** — no additional fresh search will be performed. To use fresh retrieval instead, clear the staged chunks.

### Audit: show chunks sent to LLM

After generating, expand **Audit: show chunks sent to LLM** to see exactly what source text was passed to the model. Use this to verify the report's claims, understand why certain sources were cited, or debug cases where the report missed something you expected.

### Downloading a report

After generating, three download buttons appear at the bottom of the Report page:

| Format | Use it for |
|---|---|
| 📄 **Markdown (`.md`)** | Editing in a text editor, sharing with anyone, version-controlling, or further processing. The original format. |
| 📝 **Word (`.docx`)** | Sharing with colleagues, opening in Microsoft Word / Google Docs / Pages. Headings, bold, italics, bullet lists, and numbered lists are preserved with native Word styles. |
| 📕 **PDF (`.pdf`)** | Archival, printing, distributing read-only. Formatted with proper heading sizes, spacing, and styling. |

Filenames are auto-generated from your topic (e.g., `triangles_in_bowen_theory.docx`).

If **Include sources as Appendix** was checked, the appendix is included in all three download formats.

In the desktop GUI, click **Save (.md / .docx / .pdf)** and choose the format in the file dialog — the format is detected from the file extension you choose.

---

## Daily Token Limits

On the hosted web app, use of the AI model is limited per visitor per day (300,000 tokens by default), with a shared daily cap for everyone (2,000,000). The sidebar shows how much of your budget is left. More expensive models use the budget faster: the sidebar shows "this model counts ×N". A full report needs roughly 60,000–100,000 tokens, so expect about three to five a day on the default model. Until the operator sets real cost weights in `model_weights.yml`, other models count ×10: they can answer short chat questions while you have plenty of budget left, but a full report on them will be refused. A request that cannot fit in your remaining budget is refused before anything is sent, with a message telling you what to lower (for example "Retrieve top N" or "Chunks per source"). Limits reset at 00:00 UTC. Search never uses tokens. Your allowance is tied to a browser cookie, so a different browser or cleared cookies counts as a new visitor.

## Search Tips

**For best results on conceptual questions:**
Use Hybrid or Embedding mode. These find passages that are semantically related to your question even when the exact words differ.

**For best results on specific terms or names:**
Use Keyword mode with quoted phrases for exact matching. Example: `"nodal events"` rather than `nodal events`.

**If results seem off-topic:**
- Check that you are using the right search mode.
- Try turning off Authority boost to see if a secondary source has better coverage.
- Try rephrasing using Bowen's own terminology — the corpus is indexed on his language, not paraphrases.

**If the AI says a term is not in the excerpts:**
Read the EXACT-MATCH VERIFICATION note above the answer: it gives the whole-corpus count. If it says no check was run, or the question was not found as written, ask again with the term in "double quotes". Do not rely on a Keyword search to prove a term is absent — it also returns only the top results.

**For thorough reports:**
Increase Retrieve top N to 30–40 and use Hybrid mode. Stage the best results from a Search first, then generate to supplement with additional retrieval.

---

## Understanding Score Badges

Each search result shows a score badge indicating how well the result matched your query.

| Badge | Mode | What it means |
|---|---|---|
| `45%` | Top Docs | Aggregate similarity score across the best chunks for that document |
| `45% ×3 ★` | Semantic (TF-IDF) | Cosine similarity; `×3 ★` means the authority boost moved it up |
| `45% ⬡` | Hybrid | Reciprocal Rank Fusion (RRF) score; ⬡ identifies Hybrid mode |
| `45% ⬡ ×2 ★` | Hybrid + boosted | RRF score; the authority multiplier was applied to its rank |
| `45% ×3 ✦` | Embedding | Cosine similarity on sentence-transformer vectors |
| `6 hits phrase ×3 ★` | Keyword | Hit count; *phrase* = your words appear together; ×3 = authority multiplier |
| `3.42 ×3 ★` | BM25 | BM25 relevance score |
| `4 hits` | Exact phrase | Occurrences of the phrase in that passage; no authority boost |

**The ★ and multiplier:** the number is always the unboosted relevance. When the authority boost is on, the multiplier (×3 Bowen, ×2 Kerr and Papero, ×1.3, ×1.15) divides the result's place in the ranking: a ×3 result that is 30th by relevance is placed level with the 10th. So a boosted result can appear above one with a higher number. In Keyword mode, passages with your words together (*phrase*) always come before passages with the words apart. Turn off Authority boost to rank by relevance only.

**The position badge:** Every result also shows a grey location badge — either a PDF page number (`p.5`) or a percentage through the document (`~33%`). This is not a score; it tells you where in the source document the chunk comes from.

---

# Part 2 — Admin Guide

## Environment Setup

Copy `.env.example` to `.env` and fill in your API keys before starting either app.

```bash
cp .env.example .env
```

| Variable | Purpose | Notes |
|---|---|---|
| `ANTHROPIC_API_KEY` | Claude API key | Required for Claude provider |
| `OPENAI_API_KEY` | OpenAI API key | Required for OpenAI provider |
| `DEEPSEEK_API_KEY` | DeepSeek API key | Required for DeepSeek provider |
| `LLM_PROVIDER` | Default provider at startup | `claude`, `openai`, `deepseek`, or `ollama` |
| `ANTHROPIC_MODEL` | Default Claude model | Default: `claude-opus-5-5` |
| `OPENAI_MODEL` | Default OpenAI model | Default: `gpt-6.2-sol` |
| `THINKING_EFFORT` | Thinking depth for Claude and OpenAI | Default: `high` (`low`/`medium`/`high`/`xhigh`/`max`) |
| `DEEPSEEK_MODEL` | Default DeepSeek model | Default: `deepseek-v4-flash` |
| `OLLAMA_MODEL` | Default Ollama model | e.g. `llama3` |
| `OLLAMA_URL` | Ollama server URL | Default: `http://localhost:11434` |
| `APP_PASSWORD` | Optional access password | Web app only; leave blank for open access |
| `DAILY_TOKEN_CAP_PER_USER` / `DAILY_TOKEN_CAP_GLOBAL` / `REPORT_MIN_BUDGET` / `USAGE_DIR` | Daily token limits (defaults 300000 / 2000000 / 60000); `USAGE_DIR` should be a Railway volume. Per-model cost weights are in `model_weights.yml` | Web app only |
| `CLAUDE_EXTRA_MODELS` | Extra Claude model IDs | Comma-separated; added to the model dropdown |
| `OPENAI_EXTRA_MODELS` | Extra OpenAI model IDs | Comma-separated; added to the model dropdown |

**Recommended default:** `LLM_PROVIDER=deepseek` — cheapest, good quality. Switch to `claude` or `openai` for highest-quality report generation.

### Current Claude and OpenAI models (as of December 2026)

All of these run with thinking at the `THINKING_EFFORT` level (default `high`).

| Model | ID | Notes |
|---|---|---|
| Claude Opus 5.5 | `claude-opus-5-5` | Default Claude model |
| Claude Sonnet 5.5 | `claude-sonnet-5-5` | Faster, half the price of Opus |
| Claude Haiku 5.5 | `claude-haiku-5-5` | Fastest, cheapest |
| Claude Fable 5.2 | `claude-fable-5-2` | Most capable, twice the price of Opus |
| GPT-6.2 Sol | `gpt-6.2-sol` | Default OpenAI model |
| GPT-6.2 Astra | `gpt-6.2-astra` | Most capable OpenAI model |
| GPT-6 Luna | `gpt-6-luna` | Cheapest OpenAI model |

---

## Adding Documents

Place `.txt` or `.pdf` files in `source_files/`. After adding files, [rebuild the search index](#rebuilding-the-search-index).

**File format notes:**
- `.txt` files are read as UTF-8 (falls back to UTF-16 and latin-1 if needed).
- `.pdf` files are read with PyPDF2; text extraction quality depends on how the PDF was produced. Scanned PDFs without an OCR text layer will not index usefully.
- Formatted transcripts (files with `## Section N –` headings from `process_transcripts.py`) are chunked one section per chunk, which preserves semantic boundaries.
- All other documents are split into overlapping ~1500-character chunks with 200-character overlap at sentence boundaries.

---

## Rebuilding the Search Index

Run after adding, removing, or changing documents in `source_files/` (building from PDFs needs `pip install -r requirements-build.txt`):

```bash
python3 rag-document-search/scripts/build_index.py source_files/ rag-document-search/references/
python3 rag-document-search/scripts/build_embeddings.py
```

The first command writes three files to `references/`:
- `chunk_metadata.json` — chunk text, section titles, page and paragraph numbers, author/date/chapter metadata
- `tfidf_matrix.npz` — sparse TF-IDF matrix
- `vectorizer.json` — TF-IDF vocabulary and settings

The second rebuilds `embed_matrix.npy`. **Always run both:** the chunk count changes, and a stale `embed_matrix.npy` makes Embedding and Hybrid search fail.

The build lists anything it could not index instead of skipping it quietly. **Scanned PDFs with no text layer cannot be searched** until they are run through OCR (`rag-document-search/scripts/ocr_scans.py`, which needs `brew install tesseract`); the build names each one. OCR'd documents show an **OCR** badge on search results, a warning in the View dialog and "(scan, OCR)" in Chat sources, and web reports (and the email bot) that cite one end with a note that it was read by OCR and may contain recognition errors, so check any quotation against the original. The desktop app does not show this flag yet. A malformed `chapter_map.yml` or `headers_candidates.yml` stops the build with an error.

You can also rebuild from the **Desktop GUI**: Index tab → Rebuild Index. The web app's Index page only shows statistics; rebuild locally and commit the updated `references/` files.

After a rebuild, run `python3 -m unittest test_known_terms`. It checks that about 20 Bowen terms listed in `tests/known_terms.yml` are still found in at least the expected number of documents, and that every search mode, after the exact-match check, gives the model at least one passage containing each term. If a term now fails because documents were deliberately removed, update its counts in that file (the file explains how).

---

## Building the Embedding Index

The embedding index enables Embedding and Hybrid search modes. It is required for best-quality results. Build it after every TF-IDF index rebuild.

**From the app:**
- Web app: Index page → Build Embeddings
- Desktop GUI: Index tab → Build Embeddings

**From the command line:**

```python
python3 - <<'EOF'
import json, numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
REFS = Path("rag-document-search/references")
chunks = json.load(open(REFS / "chunk_metadata.json"))
model = SentenceTransformer("all-MiniLM-L6-v2")
vecs = model.encode([c["text"] for c in chunks], show_progress_bar=True, batch_size=64, convert_to_numpy=True)
np.save(str(REFS / "embed_matrix.npy"), vecs)
print(f"Saved {len(vecs):,} embeddings")
EOF
```

The first run downloads the model (~90 MB to `~/.cache/huggingface/`). On CPU, encoding a large corpus takes a few minutes. The resulting `embed_matrix.npy` (~16 MB for ~11,000 chunks) is committed to the repo so Railway gets it on deploy.

---

## Processing Transcripts

`process_transcripts.py` imports formatted transcript files and converts them to indexed source files.

**What it does:** Reads `*yaml.md` files from `~/transcripts/projects/` (recursively), strips YAML frontmatter, and writes clean `.txt` files to `source_files/`. Files without `## Section N –` headings are skipped silently — they are not transcripts in the expected format.

```bash
python3 process_transcripts.py                        # default paths
python3 process_transcripts.py --dry-run              # preview without writing
python3 process_transcripts.py --transcripts-dir DIR  # override source directory
python3 process_transcripts.py --source-dir DIR       # override output directory
```

After importing, rebuild the index:

```bash
python3 rag-document-search/scripts/build_index.py source_files/ rag-document-search/references/
```

The script prints this command as a reminder after it runs.

---

## LLM Provider Configuration

Configure the LLM provider in **Settings** (web app) or **LLM Settings** (desktop GUI). Changes made here persist to `.env` if you click **Save to .env**.

### Provider comparison

| Provider | Model | Cost | Quality | Notes |
|---|---|---|---|---|
| **DeepSeek** | `deepseek-v4-flash` | Lowest | Good | Recommended default; uses Anthropic SDK with custom base_url |
| **DeepSeek** | `deepseek-v4-pro` | Low | High | Better for complex synthesis |
| **Claude** | `claude-sonnet-5-5` | Medium | Very high | Best for nuanced Bowen theory questions |
| **Claude** | `claude-opus-5-5` | High | Highest | Use for the most demanding reports |
| **OpenAI** | `gpt-6.2-sol` | Medium | Very high | Good alternative to Claude |
| **Ollama** | any local model | Free | Varies | Fully offline; quality depends on model |

### System prompt

The system prompt instructs the model to cite only the provided source excerpts and not draw on outside knowledge. It includes a terminology precision rule (Rule 7): the model restates the program's EXACT-MATCH VERIFICATION count, says when none of its excerpts contain the term, labels inferences from related wording, and may not claim on its own that a term is absent from the corpus. A session still using the previous version of the default prompt is moved to the new one automatically; a prompt you edited yourself is left alone.

**Do not soften these constraints.** The app is used for Bowen Family Systems Theory research where source fidelity is clinically important — "emotional contact" and "emotional connection" are not interchangeable.

Edit the system prompt in Settings if you need to adjust emphasis, but preserve the core citation and terminology-precision rules.

### API key security

In the Settings page, API keys are masked — only the last 6 characters are shown. Keys are stored in `.env` and are never logged or exposed in results.

---

## Authority Tiers

The authority boost ranks Bowen first, Kerr second and Papero equal to Kerr, all three above any other source (decided 2026-11-01).

| Multiplier | Sources |
|---|---|
| **3.0×** | Bowen: *Family Therapy in Clinical Practice* chapters, Bowen lecture tapes, Bowen-Kerr interview series (Bowen is the speaker), Bowen's FSJ articles, other Bowen papers |
| **2.0×** | Kerr: *Family Evaluation*, *Bowen Theory's Secrets*, Kerr papers, lectures and FSJ articles. Papero: *Bowen Family Systems Theory* and his papers and FSJ articles |
| **1.3×** | Other Family Systems Journal articles, Family Center Reports |
| **1.15×** | Friedman, Fogarty, Guerin, Toman, Gilbert, Harrison |
| **1.0×** | Everything else |

**How the multiplier is applied.** It moves a result up the ranking; it does not multiply its score. A result in 30th place from a 3.0× source is placed level with the 10th unboosted result. Before 2026-11-01 the score was multiplied, and a weak match from a 3.0× source could push every strong match from an unboosted source out of the results (for "emotional programming", 0 of the top 12 BM25 results contained the phrase; now 12 of 12, and 10 of 12 even with the old tiers).

**To change the tiers:** edit `authority_tiers.yml` in the project root and restart the app (no index rebuild). Each entry has either a `pattern` (part of the document's file name, any case) or a `regex` (a regular expression searched in the file name) and a `multiplier` of at least 1.0. The first matching entry wins, so put specific entries before general ones:

```yaml
tiers:
  - regex: "^(FSJ|Copy of) [\\d.]+\\.?\\s+(\\(\\d+\\)\\s+)?Bowen\\b"
    multiplier: 3.0
  - pattern: "Bowen Theory Secrets"
    multiplier: 2.0
  - pattern: "FSJ "
    multiplier: 1.3
```

The desktop app bundle does not include this file and uses the same list built into `authority.py`; a test fails if the two differ, so change both. A file that cannot be read is reported in the terminal and the built-in list is used.

---

## Bibliography — sources.yml

`sources.yml` holds the bibliographic details (author, year, title, publisher, journal, volume, pages) used to format Report citations. It is optional: without it, references fall back to cleaned filenames. With it, references are exact and in your chosen [citation style](#citation-style).

**Creating it (one time):**

```bash
python3 seed_sources.py
```

This reads every document in the index and pre-fills a record for each — author from `author_map.yml`, a year scraped from the filename when present, and a title guess from the cleaned filename. It writes **`sources.seeded.yml`** and prints coverage (e.g. "author guessed for 172/330, year for 33/330"). It **never overwrites** an existing `sources.yml`. Review it, then rename:

```bash
mv sources.seeded.yml sources.yml
```

**Every seeded field is a guess** (`verified: false`). Nothing is invented — a year the filename doesn't contain is left as `n.d.`, an unknown author as an empty list. For the works you actually cite, open `sources.yml` and fill in the real details, then set `verified: true`. One record:

```yaml
sources:
  - pattern: "Family Therapy in_Clinical_Practice"   # substring of the filename; longest match wins
    type: book                # book | chapter | article-journal | speech | interview | report | webpage
    authors:
      - {family: "Bowen", given: "Murray"}
    year: 1978
    title: "Family Therapy in Clinical Practice"
    publisher: "Jason Aronson"
    publisher_place: "New York"
    verified: true
```

Records are matched to documents by `pattern` (a case-insensitive substring of the filename); when several match, the **longest/most-specific** wins. No index rebuild is needed — edit the file and restart the app.

### Editing records in the app (Settings → Citations)

You don't have to edit the YAML by hand. In the Streamlit app, open **Settings → Citations → "✏️ Edit bibliographic records (sources.yml)"**:

1. **Filter** and **select** a source (a ✅ marks verified records, ◻️ unverified).
2. Fill in **Authors** (type them naturally as "Given Family", separated by `;`), **Year**, **Title**, **Type**, **Publisher**, journal/**volume/issue/pages**, and tick **Verified** once you've confirmed the details.
3. A live **Reference preview** shows exactly how the citation will render in your chosen style.
4. **Save** applies the change to your current session's reports immediately (and writes `sources.yml`); **Download** saves the updated file.

**Persistence on Railway:** the hosted app's filesystem is *ephemeral* — a **Save** lasts only for that session and is lost on the next redeploy. To make edits permanent on Railway, use **Download**, then commit the downloaded `sources.yml` to the repo and push (Railway redeploys with it). Running locally (desktop app or local Streamlit), **Save** persists normally.

---

## Exact Find (command line)

`bowen_ask.py --find` lists every document that contains a phrase. It scans all indexed passages, makes no AI call and needs no API key.

```bash
python3 bowen_ask.py --find "emotional programming"
echo "emotional programming" | python3 bowen_ask.py --find
python3 bowen_ask.py --find "programm(ed|ing)" --mode regex --json
```

Documents are listed by number of hits, with the passages and their locators (Ch. N ¶ M or p. X) and an OCR flag for scanned documents. `--mode` is `word` (default: whole words, so "self" does not match "yourself"), `substring` or `regex`; `--case` makes the match case-sensitive; `--json` prints machine-readable output. Exit codes: 0 found, 1 not found, 2 empty phrase or invalid regular expression, 4 the index could not be read.

The same lookup is in both apps as the **Exact phrase** search mode (see [Exact phrase search](#exact-phrase-search)); the first line of `--find` output is the same summary the apps show.

Without `--find`, `bowen_ask.py` writes a report as before; the EXACT-MATCH VERIFICATION note is printed at the top of its output as lines starting with "> ".

## Railway Deployment

The Streamlit web app is deployed to Railway. Pushing to `main` on GitHub triggers an automatic redeploy (typically 2–3 minutes).

**Required Railway environment variables** (set in Railway dashboard → Variables):

| Variable | Value |
|---|---|
| `LLM_PROVIDER` | `deepseek` (or your preferred provider) |
| `DEEPSEEK_API_KEY` | Your DeepSeek key |
| `APP_PASSWORD` | Optional; if set, users must enter this to access the app |

**Do not commit `.env` to git.** API keys for Railway are set in the Railway dashboard only.

The `Procfile` controls how Railway starts the app:

```
web: streamlit run streamlit_app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true --logger.level=warning
```

**Deployment checklist after adding documents:**
1. Rebuild TF-IDF index locally
2. Rebuild embedding index locally
3. Commit `chunk_metadata.json`, `tfidf_matrix.npz`, `vectorizer.json`, `embed_matrix.npy`
4. Push to `main`
5. Confirm Railway build completes (check Railway dashboard)

**Note:** `embed_matrix.npy` is ~16 MB — large for git but necessary since Railway has no persistent disk and must have the index at deploy time.

---

## Desktop App Build

GitHub Actions builds `.app` bundles via PyInstaller on push to a `v*` tag — one for `arm64` (Apple Silicon, macOS-14) and one for `x86_64` (Intel, macOS-13).

**To build locally:**

```bash
pip install -r requirements.txt pyinstaller
pyinstaller --name "Bowen RAG" --windowed --onedir \
  --add-data "rag-document-search/scripts:rag-document-search/scripts" \
  --add-data "rag-document-search/references:rag-document-search/references" \
  --add-data "process_transcripts.py:." \
  --hidden-import scipy.sparse \
  --hidden-import sklearn.feature_extraction.text \
  bowen_rag_gui.py
```

**Note:** Including `sentence-transformers` in the bundle adds ~500 MB. Consider excluding it for distribution builds — Embedding and Hybrid search will be unavailable, but all other modes work.

**To trigger a release build:**

```bash
git tag v1.2.0
git push origin v1.2.0
```

GitHub Actions will build both architectures and attach the `.app` bundles to the release.

---

## Running the Apps Locally

**Desktop GUI:**
```bash
./bowen_rag.sh              # starts Ollama if not running, then launches GUI
python3 bowen_rag_gui.py    # launch directly
```

**Streamlit web app:**
```bash
./bowen_rag_web.sh          # starts Ollama if needed, then runs on port 8501
streamlit run streamlit_app.py
```

Open `http://localhost:8501` in your browser.

**Note:** The local Streamlit server does not auto-reload when code changes (file watching is disabled to suppress PyTorch log noise). Restart the server manually after editing `streamlit_app.py`.

---

## Evals / Tests

```bash
cd rag-document-search
python3 test_skill.py   # runs 3 sample queries; writes results to test_results.json
```

Use after rebuilding the index to confirm the search engine is returning sensible results.

The unit tests (the command is in `CLAUDE.md`) include the known-terms check above. GitHub runs the same command on every push (`.github/workflows/tests.yml`, Python 3.11 and 3.12); a test file that is not in that command makes the suite fail.
