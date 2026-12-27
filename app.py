import streamlit as st
from src.llm import generate_grounded_answer
from src.retriever import retrieve
from src.verify import verify_answer

st.set_page_config(page_title="On-Device RAG Assistant", layout="wide")
st.title("On-Device Syllabus RAG Assistant")
st.caption("100% local CPU inference • Ollama (qwen2.5:3b + nomic-embed-text) • FAISS + BM25 RRF")

with st.sidebar:
    mode = st.radio("Retrieval Mode", ["hybrid_rrf", "dense"], index=0)
    top_k = st.slider("Top-K Chunks", min_value=2, max_value=8, value=5)
    is_cold = st.checkbox("Mark next query as cold run", value=False)

query = st.text_input("Ask a question about the AICTE AI & DS curriculum:")

if st.button("Run Query", type="primary") and query.strip():
    with st.spinner("Retrieving local chunks and running CPU inference..."):
        contexts = retrieve(query, mode=mode, top_k=top_k)
        answer, telemetry = generate_grounded_answer(query, contexts, is_cold=is_cold)
        ver = verify_answer(answer, contexts)

    st.subheader("Answer")
    if ver["abstained"]:
        st.warning("Abstained cleanly: **INSUFFICIENT_CONTEXT** (not supported by the syllabus).")
    elif ver["grounded"]:
        st.success(f"Verified & Grounded • Cited pages: {ver['cited_pages']}")
    else:
        st.error(f"Unverified ({ver['reason']}) • Cited: {ver['cited_pages']} | Retrieved: {ver['retrieved_pages']}")

    st.write(answer)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latency (sec)", f"{telemetry['latency_sec']:.2f}")
    c2.metric("Peak RSS (MB)", f"{telemetry['rss_peak_mb']:.2f}")
    c3.metric("Lexical Overlap", f"{ver['overlap_ratio']:.2f}")
    c4.metric("Mode", mode)

    with st.expander("Retrieved Context Chunks"):
        for ctx in contexts:
            st.markdown(f"**{ctx['chunk_id']} — Page {ctx['page_num']}** (score: {ctx['score']})")
            st.write(ctx["text"])
            st.divider()
