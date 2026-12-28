# 🛡️ Cybersecurity Student Club Helpdesk FAQ Chatbot

A lightweight FAQ retrieval chatbot built with **Python**, **NLTK**, **scikit-learn**, and **Streamlit**. It answers common questions for a cybersecurity student club helpdesk using classic NLP preprocessing, TF-IDF vectorization, and cosine similarity—with an uncertainty fallback that suggests the top 3 closest questions.

---

## Features

- **30 curated Q&A pairs** in [`faqs.json`](faqs.json) covering membership, meetings, Discord, CTF competitions, workshops, lab VPN access, ethics & responsible disclosure, certifications, hardware loans, careers, leadership, and sponsorships.
- **NLTK preprocessing pipeline**: lowercasing, tokenization, punctuation/stopword removal, and WordNet lemmatization.
- **TF-IDF + cosine similarity matching** powered by `scikit-learn`.
- **Confidence threshold fallback**: if the best cosine similarity score falls below the configurable threshold (default `0.25`), the bot replies *"I'm not sure"* and offers the **top 3 closest questions** as clickable suggestions.
- **Interactive Streamlit chat UI** with persistent session chat history, a threshold slider, an FAQ browser, starter prompts, and expandable NLP debug details.

---

## Project Structure

```text
.
├── app.py              # Streamlit chat UI
├── chatbot.py          # NLTK preprocessing & TF-IDF cosine similarity matcher
├── faqs.json           # 30 cybersecurity student club Q&A pairs
├── requirements.txt    # Python dependencies
└── README.md           # Setup guide and NLP pipeline explanation
```

---

## Setup & Usage

1. **Create and activate a virtual environment** (recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
   *(On Windows PowerShell: `.venv\Scripts\Activate.ps1`)*

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

> **Note:** On first run, `chatbot.py` automatically checks for and downloads the required NLTK data packages (`punkt`, `punkt_tab`, `stopwords`, `wordnet`, and `omw-1.4`) if they are not already installed.

---

## How the NLP Pipeline Works

When the app starts, all 30 FAQ questions from `faqs.json` are preprocessed and indexed into a TF-IDF matrix. Whenever a user submits a message, the same pipeline runs on the query:

```text
User Query
   │
   ▼
1. Lowercase
   │
   ▼
2. Tokenize (NLTK word_tokenize)
   │
   ▼
3. Remove punctuation & English stopwords (NLTK stopwords)
   │
   ▼
4. Lemmatize (NLTK WordNetLemmatizer)
   │
   ▼
5. TF-IDF Vectorization (scikit-learn TfidfVectorizer)
   │
   ▼
6. Cosine Similarity against all FAQ question vectors
   │
   ├── score ≥ threshold ──► Return best matching FAQ answer
   │
   └── score < threshold ──► Reply "I'm not sure" + suggest top 3 closest questions
```

### Step-by-Step Breakdown

1. **Lowercasing**  
   Converts text to lowercase so tokens like `CTF` and `ctf` or `VPN` and `vpn` map to the same term.

2. **Tokenization (`nltk.tokenize.word_tokenize`)**  
   Splits a sentence into individual words and punctuation tokens while handling contractions cleanly.

3. **Alphanumeric Filtering & Stopword Removal (`nltk.corpus.stopwords`)**  
   Drops pure punctuation (e.g., `?`, `,`, `(`) and common high-frequency English words that carry little retrieval signal (e.g., *how*, *do*, *i*, *the*, *is*, *for*). Alphanumeric tokens such as `2fa` or `ctf` are preserved.

4. **Lemmatization (`nltk.stem.WordNetLemmatizer`)**  
   Reduces words to their base dictionary form (lemma), helping variants match—for example, `meetings` → `meeting`, `competitions` → `competition`, and `workshops` → `workshop`.

5. **TF-IDF Vectorization (`sklearn.feature_extraction.text.TfidfVectorizer`)**  
   Converts each preprocessed FAQ question (and later, each user query) into a numerical vector weighted by:
   - **TF (Term Frequency):** how often a word appears in a given question.
   - **IDF (Inverse Document Frequency):** down-weights words appearing across many FAQs (like `club`) and boosts distinctive words (like `vpn`, `ctf`, `kali`, `voucher`, or `nmap`).

6. **Cosine Similarity (`sklearn.metrics.pairwise.cosine_similarity`)**  
   Measures the cosine of the angle between the user query vector and every FAQ question vector:
   - `1.0` means identical term directions.
   - `0.0` means no shared vocabulary after preprocessing.

7. **Thresholding & Top-3 Fallback**  
   - If the highest similarity score is **≥ threshold** (default `0.25`, adjustable via the sidebar slider), the bot returns that FAQ's answer along with its category and similarity score.
   - If the highest similarity score is **< threshold** (or the query has no remaining tokens after stopword removal), the bot responds with *"I'm not sure about that."* and surfaces the **top 3 closest questions** so the user can pick the closest match or rephrase.

### Worked Example

Suppose a user asks:

> `"How are the weekly meetings scheduled?"`

| Stage | Output |
| --- | --- |
| Lowercase | `"how are the weekly meetings scheduled?"` |
| Tokenize | `["how", "are", "the", "weekly", "meetings", "scheduled", "?"]` |
| Drop punctuation & stopwords | `["weekly", "meetings", "scheduled"]` |
| Lemmatize | `["weekly", "meeting", "scheduled"]` |
| Match | High cosine similarity with *"When and where are weekly club meetings held?"* |

---

## Customization

- **Edit or add FAQs:** Update `faqs.json` (each object needs `id`, `category`, `question`, and `answer`). Restart the Streamlit app or clear its cache to rebuild the TF-IDF matrix.
- **Tune strictness:** Use the **Similarity threshold** slider in the sidebar (or change `default_threshold` in `chatbot.py`). Raise it for fewer false positives; lower it to answer broader phrasings.
