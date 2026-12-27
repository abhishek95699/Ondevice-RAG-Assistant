import streamlit as st
from src.llm import generate_grounded_answer
from src.retriever import retrieve
from src.verify import verify_answer

st.set_page_config(page_title="On-Device RAG Assistant", page_icon="⚡", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp {
    background: radial-gradient(ellipse at 15% 0%, rgba(56,189,248,0.14) 0%, transparent 45%),
                radial-gradient(ellipse at 85% 5%, rgba(139,92,246,0.15) 0%, transparent 45%),
                #090D16;
    color: #E2E8F0;
}
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1120px; }
section[data-testid="stSidebar"] { background: rgba(15,23,42,0.88); border-right: 1px solid rgba(148,163,184,0.15); }
.hero-wrap {
    background: linear-gradient(135deg, rgba(15,23,42,0.94) 0%, rgba(30,41,59,0.82) 55%, rgba(37,99,235,0.32) 100%);
    border: 1px solid rgba(96,165,250,0.3); border-radius: 20px; padding: 2rem 2.3rem; margin-bottom: 1.5rem;
    box-shadow: 0 20px 45px rgba(0,0,0,0.45);
}
.hero-badge {
    display: inline-block; background: rgba(16,185,129,0.14); border: 1px solid rgba(16,185,129,0.38);
    color: #6EE7B7; font-size: 0.75rem; font-weight: 700; padding: 0.25rem 0.7rem; border-radius: 999px; margin-bottom: 0.75rem;
}
.hero-title {
    font-size: 2.25rem; font-weight: 800; margin: 0 0 0.45rem 0;
    background: linear-gradient(90deg, #FFFFFF 0%, #BAE6FD 55%, #C4B5FD 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-sub { color: #94A3B8; margin: 0 0 1rem 0; font-size: 1rem; }
.pill { display: inline-block; background: rgba(255,255,255,0.06); border: 1px solid rgba(148,163,184,0.22); color: #E2E8F0; padding: 0.28rem 0.75rem; border-radius: 999px; font-size: 0.78rem; margin-right: 0.4rem; }
.answer-box {
    background: rgba(15,23,42,0.88); border: 1px solid rgba(96,165,250,0.35); border-left: 4px solid #6366F1;
    border-radius: 14px; padding: 1.25rem 1.5rem; margin: 0.75rem 0 1.2rem 0; line-height: 1.65;
}
div[data-testid="stMetric"] {
    background: rgba(15,23,42,0.78); border: 1px solid rgba(148,163,184,0.18); border-top: 3px solid #6366F1;
    border-radius: 12px; padding: 12px 16px;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #2563EB 0%, #6366F1 55%, #8B5CF6 100%) !important;
    color: #FFF !important; border: none !important; border-radius: 12px !important; font-weight: 700 !important;
}
.chunk-card { background: rgba(15,23,42,0.72); border: 1px solid rgba(148,163,184,0.18); border-radius: 12px; padding: 0.9rem 1.1rem; margin-bottom: 0.65rem; }
.page-tag { background: rgba(59,130,246,0.2); border: 1px solid rgba(96,165,250,0.4); color: #93C5FD; font-size: 0.75rem; font-weight: 700; padding: 0.15rem 0.55rem; border-radius: 6px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

st.markdown(
    '<div class="hero-wrap">'
    '<div class="hero-badge">100% Offline &bull; Local CPU</div>'
    '<div class="hero-title">On-Device Syllabus RAG Assistant</div>'
    '<p class="hero-sub">Grounded Q&amp;A over the AICTE AI &amp; Data Science curriculum with citation checks and clean abstention.</p>'
    '<span class="pill">Ollama: qwen2.5:3b</span>'
    '<span class="pill">nomic-embed-text</span>'
    '<span class="pill">FAISS + BM25 RRF</span>'
    '<span class="pill">Zero API Calls</span>'
    '</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Pipeline Controls")
    mode = st.radio("Retrieval Mode", ["hybrid_rrf", "dense"], index=0)
    top_k = st.slider("Top-K Chunks", min_value=2, max_value=8, value=5)
    is_cold = st.checkbox("Mark next query as cold run", value=False)
    st.divider()
    st.success("Local CPU-Only Active\n\nData stays on device.")

if "demo_query" not in st.session_state:
    st.session_state.demo_query = ""

q1, q2, q3 = st.columns(3)
if q1.button("Core AI & ML topics", use_container_width=True):
    st.session_state.demo_query = "What are the core topics covered in the Machine Learning module?"
if q2.button("Data Science prerequisites", use_container_width=True):
    st.session_state.demo_query = "What mathematics and programming prerequisites are required for Data Science?"
if q3.button("Test abstention", use_container_width=True):
    st.session_state.demo_query = "What is the hostel mess fee at IIT Bombay for 2026?"

query = st.text_input("Ask a question about the AICTE AI & DS curriculum:", value=st.session_state.demo_query)

if st.button("Run Local RAG Query", type="primary") and query.strip():
    with st.spinner("Retrieving local chunks & running CPU inference..."):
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

    st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latency (sec)", f"{telemetry['latency_sec']:.2f}")
    c2.metric("Peak RSS (MB)", f"{telemetry['rss_peak_mb']:.2f}")
    c3.metric("Lexical Overlap", f"{ver['overlap_ratio']:.2f}")
    c4.metric("Mode", mode)

    with st.expander("Retrieved Context Chunks"):
        for ctx in contexts:
            page = page = ctx.get("page_num", ctx.get("page", "?"))

            score = ctx.get("score", 0.0)
            text = ctx.get("text", "").replace("<", "&lt;").replace(">", "&gt;")
            st.markdown(
                f'<div class="chunk-card"><span class="page-tag">Page {page}</span> '
                f'<span style="color:#94A3B8;font-family:monospace;font-size:0.78rem;">score: {score:.4f}</span>'
                f'<p style="color:#CBD5E1;margin:0.5rem 0 0 0;font-size:0.88rem;">{text}</p></div>',
                unsafe_allow_html=True,
            )
