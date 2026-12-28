from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# NLTK datasets required for preprocessing
REQUIRED_NLTK_RESOURCES: List[Tuple[str, str]] = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]

_STOP_WORDS: Optional[set] = None
_LEMMATIZER: Optional[WordNetLemmatizer] = None


def ensure_nltk_resources() -> None:
    """Download required NLTK datasets if they are not already available."""
    for resource_path, package_name in REQUIRED_NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(package_name, quiet=True)
            except Exception:
                # punkt_tab only exists in NLTK >= 3.9; older versions use punkt only
                if package_name != "punkt_tab":
                    raise


def _get_nlp_tools() -> Tuple[set, WordNetLemmatizer]:
    """Lazily initialize and cache stopwords and the WordNet lemmatizer."""
    global _STOP_WORDS, _LEMMATIZER
    if _STOP_WORDS is None or _LEMMATIZER is None:
        ensure_nltk_resources()
        _STOP_WORDS = set(stopwords.words("english"))
        _LEMMATIZER = WordNetLemmatizer()
    return _STOP_WORDS, _LEMMATIZER


def preprocess_text(text: str) -> str:
    """Preprocess text with NLTK: lowercase, tokenize, remove stopwords, and lemmatize."""
    if not text or not text.strip():
        return ""

    stop_words, lemmatizer = _get_nlp_tools()

    # 1. Lowercase
    lowered = text.lower()

    # 2. Tokenize
    tokens = word_tokenize(lowered)

    # 3. Remove punctuation/non-alphanumeric tokens and English stopwords, then lemmatize
    cleaned_tokens: List[str] = []
    for token in tokens:
        if not token.isalnum():
            continue
        if token in stop_words:
            continue
        # 4. Lemmatize (try verb form if noun form is unchanged? Keep default noun/verb clean)
        lemma = lemmatizer.lemmatize(token)
        cleaned_tokens.append(lemma)

    return " ".join(cleaned_tokens)


class FAQChatbot:
    """TF-IDF + cosine similarity FAQ retrieval chatbot."""

    def __init__(
        self,
        faqs_path: str | Path = "faqs.json",
        default_threshold: float = 0.25,
    ) -> None:
        self.faqs_path = Path(faqs_path)
        self.default_threshold = default_threshold

        ensure_nltk_resources()
        self.faqs: List[Dict[str, Any]] = self._load_faqs(self.faqs_path)
        self.questions: List[str] = [item["question"] for item in self.faqs]
        self.processed_questions: List[str] = [
            preprocess_text(question) for question in self.questions
        ]

        self.vectorizer = TfidfVectorizer()
        self.faq_matrix = self.vectorizer.fit_transform(self.processed_questions)

    @staticmethod
    def _load_faqs(path: Path) -> List[Dict[str, Any]]:
        if not path.exists():
            raise FileNotFoundError(f"FAQ dataset not found at: {path}")
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, list) or not data:
            raise ValueError("faqs.json must be a non-empty JSON list of Q&A objects.")
        return data

    def get_response(
        self,
        query: str,
        threshold: Optional[float] = None,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """Return the best matching FAQ answer, or fallback with top_k closest questions."""
        active_threshold = (
            self.default_threshold if threshold is None else threshold
        )
        processed_query = preprocess_text(query)

        if not processed_query:
            fallback_suggestions = [
                {
                    "id": faq["id"],
                    "question": faq["question"],
                    "category": faq.get("category", "General"),
                    "score": 0.0,
                }
                for faq in self.faqs[:top_k]
            ]
            return {
                "matched": False,
                "answer": (
                    "I'm not sure what you're asking—could you rephrase your question? "
                    "Here are a few popular questions you can try:"
                ),
                "matched_question": None,
                "category": None,
                "score": 0.0,
                "processed_query": processed_query,
                "suggestions": fallback_suggestions,
                "top_matches": fallback_suggestions,
            }

        query_vector = self.vectorizer.transform([processed_query])
        similarities = cosine_similarity(query_vector, self.faq_matrix).flatten()

        # Sort FAQ indices from highest to lowest cosine similarity
        ranked_indices = similarities.argsort()[::-1]
        best_idx = int(ranked_indices[0])
        best_score = float(similarities[best_idx])

        top_matches: List[Dict[str, Any]] = []
        for idx in ranked_indices[:top_k]:
            faq = self.faqs[int(idx)]
            top_matches.append(
                {
                    "id": faq["id"],
                    "question": faq["question"],
                    "category": faq.get("category", "General"),
                    "score": float(similarities[int(idx)]),
                }
            )

        if best_score >= active_threshold:
            matched_faq = self.faqs[best_idx]
            return {
                "matched": True,
                "answer": matched_faq["answer"],
                "matched_question": matched_faq["question"],
                "category": matched_faq.get("category", "General"),
                "score": best_score,
                "processed_query": processed_query,
                "suggestions": [],
                "top_matches": top_matches,
            }

        return {
            "matched": False,
            "answer": (
                "I'm not sure about that. Did you mean one of these questions?"
            ),
            "matched_question": None,
            "category": None,
            "score": best_score,
            "processed_query": processed_query,
            "suggestions": top_matches,
            "top_matches": top_matches,
        }
