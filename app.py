"""Streamlit chat UI for the Enterprise RAG Knowledge Assistant."""

from pathlib import Path

import streamlit as st

from src.ingest import ingest_files
from src.qa import stream_answer
from src.retriever import HybridRetriever

PROJECT_ROOT = Path(__file__).resolve().parent
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


@st.cache_resource
def get_retriever() -> HybridRetriever:
    """Initialize and cache the hybrid retriever across Streamlit reruns."""
    return HybridRetriever()


def _render_citations(citations: list[dict]) -> None:
    """Render expandable citation passages under an assistant message."""
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)} passages)"):
        for idx, item in enumerate(citations, start=1):
            st.markdown(
                f"**{idx}. `{item['source']}` (p. {item['page']})** — score: `{item['score']:.3f}`"
            )
            st.caption(item["text"])


def main() -> None:
    st.set_page_config(page_title="Enterprise RAG Knowledge Assistant", layout="wide")
    st.title("Enterprise RAG Knowledge Assistant")
    st.caption(
        "Answers are grounded strictly in your uploaded PDF and Markdown documents, "
        "using hybrid search (ChromaDB + BM25 + RRF), cross-encoder reranking, and Groq."
    )

    retriever = get_retriever()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("Knowledge Base")
        uploaded_files = st.file_uploader(
            "Upload PDF or Markdown files",
            type=["pdf", "md", "markdown"],
            accept_multiple_files=True,
        )

        if st.button("Index Uploaded Files", type="primary", use_container_width=True):
            if not uploaded_files:
                st.warning("Please upload at least one PDF or Markdown file first.")
            else:
                saved_paths: list[Path] = []
                for uf in uploaded_files:
                    dest = UPLOADS_DIR / uf.name
                    dest.write_bytes(uf.getvalue())
                    saved_paths.append(dest)

                with st.spinner("Ingesting, embedding, and indexing documents..."):
                    chunks = ingest_files(saved_paths)
                    total = retriever.index_chunks(chunks)
                st.success(f"Indexed {len(chunks)} new chunks ({total} total in store).")

        if st.button("Clear Index", use_container_width=True):
            retriever.clear()
            st.session_state.messages = []
            st.info("Cleared all indexed documents and chat history.")

        st.divider()
        sources = retriever.list_sources()
        st.subheader(f"Indexed Documents ({len(sources)})")
        if sources:
            for src in sources:
                st.markdown(f"- `{src}`")
        else:
            st.caption("No documents indexed yet.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_citations(msg.get("citations", []))

    if prompt := st.chat_input("Ask a question about your uploaded documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if not retriever.list_sources():
                answer = "Please upload and index at least one document first."
                st.markdown(answer)
                citations: list[dict] = []
            else:
                with st.spinner("Retrieving relevant passages..."):
                    citations = retriever.search(prompt, final_top_k=5)
                answer = st.write_stream(stream_answer(prompt, citations))
                _render_citations(citations)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "citations": citations}
        )


if __name__ == "__main__":
    main()
