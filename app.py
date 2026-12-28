from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from chatbot import FAQChatbot

FAQS_FILE = Path(__file__).resolve().parent / "faqs.json"

WELCOME_MESSAGE: Dict[str, Any] = {
    "role": "assistant",
    "content": (
        "Welcome to the **Cybersecurity Student Club Helpdesk**! 🛡️\n\n"
        "Ask me anything about joining the club, weekly meetings, CTF competitions, "
        "workshops, lab VPN access, certifications, ethics rules, or hardware loans."
    ),
    "matched": None,
}

STARTER_QUESTIONS: List[str] = [
    "How do I join the club?",
    "When are weekly meetings?",
    "How do I connect to the lab VPN?",
    "What CTF platforms are best for beginners?",
]


@st.cache_resource(show_spinner="Loading FAQ index and NLTK models...")
def load_chatbot() -> FAQChatbot:
    """Initialize and cache the FAQ chatbot instance."""
    return FAQChatbot(faqs_path=FAQS_FILE, default_threshold=0.25)


def init_session_state() -> None:
    """Initialize chat history and helper state."""
    if "messages" not in st.session_state:
        st.session_state.messages = [WELCOME_MESSAGE.copy()]
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None


def handle_user_query(chatbot: FAQChatbot, query: str, threshold: float) -> None:
    """Append the user query and chatbot response to chat history."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return

    st.session_state.messages.append({"role": "user", "content": cleaned_query})

    result = chatbot.get_response(cleaned_query, threshold=threshold, top_k=3)
    assistant_message: Dict[str, Any] = {
        "role": "assistant",
        "content": result["answer"],
        "matched": result["matched"],
        "matched_question": result["matched_question"],
        "category": result["category"],
        "score": result["score"],
        "suggestions": result["suggestions"],
        "processed_query": result["processed_query"],
        "top_matches": result["top_matches"],
    }
    st.session_state.messages.append(assistant_message)


def render_sidebar(chatbot: FAQChatbot) -> tuple[float, bool]:
    """Render sidebar controls and return (threshold, show_details)."""
    with st.sidebar:
        st.header("Helpdesk Settings")
        threshold = st.slider(
            "Similarity threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.25,
            step=0.05,
            help=(
                "Minimum cosine similarity score required to return a direct FAQ answer. "
                "Lower scores trigger an \"I'm not sure\" reply with top 3 suggestions."
            ),
        )
        show_details = st.toggle(
            "Show NLP details & scores",
            value=True,
            help="Display preprocessed tokens, matched FAQ question, and cosine similarity scores.",
        )

        st.divider()
        st.subheader("Quick Questions")
        for idx, question in enumerate(STARTER_QUESTIONS):
            if st.button(question, key=f"starter_{idx}", use_container_width=True):
                st.session_state.pending_query = question

        st.divider()
        with st.expander(f"Browse all {len(chatbot.faqs)} FAQs"):
            grouped: Dict[str, List[str]] = defaultdict(list)
            for faq in chatbot.faqs:
                grouped[faq.get("category", "General")].append(faq["question"])

            for category, questions in grouped.items():
                st.markdown(f"**{category}**")
                for q in questions:
                    st.markdown(f"- {q}")

        st.divider()
        if st.button("Clear chat history", use_container_width=True):
            st.session_state.messages = [WELCOME_MESSAGE.copy()]
            st.session_state.pending_query = None
            st.rerun()

    return threshold, show_details


def render_chat_history(show_details: bool) -> None:
    """Display all messages stored in Streamlit session state."""
    total_messages = len(st.session_state.messages)

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            if msg["role"] != "assistant" or msg.get("matched") is None:
                continue

            suggestions: List[Dict[str, Any]] = msg.get("suggestions", [])
            is_latest = idx == total_messages - 1

            # Fallback case: display top 3 closest questions
            if not msg["matched"] and suggestions:
                if is_latest:
                    st.caption("Click a question below to ask it:")
                    for s_idx, suggestion in enumerate(suggestions):
                        label = f"{suggestion['question']}"
                        if show_details:
                            label += f" ({suggestion['score']:.2f})"
                        if st.button(
                            label,
                            key=f"suggestion_{idx}_{s_idx}",
                            use_container_width=True,
                        ):
                            st.session_state.pending_query = suggestion["question"]
                            st.rerun()
                else:
                    for suggestion in suggestions:
                        score_suffix = (
                            f" *(similarity: {suggestion['score']:.2f})*"
                            if show_details
                            else ""
                        )
                        st.markdown(f"- {suggestion['question']}{score_suffix}")

            # Optional NLP/scoring details for transparency
            if show_details:
                if msg["matched"]:
                    st.caption(
                        f"Matched: *{msg['matched_question']}* "
                        f"| Category: **{msg['category']}** "
                        f"| Cosine similarity: `{msg['score']:.2f}`"
                    )
                else:
                    st.caption(f"Best cosine similarity: `{msg['score']:.2f}`")

                with st.expander("NLP pipeline details"):
                    tokens_display = msg.get("processed_query") or "(no tokens kept)"
                    st.markdown(f"**Preprocessed query:** `{tokens_display}`")
                    top_matches = msg.get("top_matches", [])
                    if top_matches:
                        st.markdown("**Top 3 closest FAQs:**")
                        for rank, match in enumerate(top_matches, start=1):
                            st.markdown(
                                f"{rank}. {match['question']} — `{match['score']:.3f}`"
                            )


def main() -> None:
    st.set_page_config(
        page_title="CyberSec Club Helpdesk FAQ Bot",
        page_icon="🛡️",
        layout="centered",
    )

    st.title("🛡️ CyberSec Club Helpdesk FAQ Bot")
    st.caption(
        "Powered by NLTK preprocessing, TF-IDF vectorization, and cosine similarity."
    )

    chatbot = load_chatbot()
    init_session_state()

    threshold, show_details = render_sidebar(chatbot)

    # Handle clicks from starter buttons or suggested question buttons
    queued_query = st.session_state.pending_query
    if queued_query:
        st.session_state.pending_query = None
        handle_user_query(chatbot, queued_query, threshold)

    render_chat_history(show_details)

    user_input = st.chat_input("Ask a question about the Cybersecurity Club...")
    if user_input:
        handle_user_query(chatbot, user_input, threshold)
        st.rerun()


if __name__ == "__main__":
    main()
