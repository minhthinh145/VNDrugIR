"""Streamlit demo: Vietnamese drug-information search and grounded QA (ViMedAQA)."""

import html
import re
import time

import streamlit as st

from vndrugir.rag import demo_backend
from vndrugir.retrieval.dahr import extract_anchors

SYSTEM_LABELS = {"bm25": "BM25", "dense": "Dense (BGE-M3)", "hybrid": "Hybrid (RRF)", "dahr": "DAHR (Hybrid + drug-anchor rerank)"}
DISCLAIMER = (
    "Thông tin chỉ dùng để tham khảo, được trích từ bài viết trong bộ dữ liệu ViMedAQA. "
    "Hệ thống không chẩn đoán, không kê đơn và không thay thế tư vấn của bác sĩ hoặc dược sĩ."
)

st.set_page_config(page_title="Tra cứu thông tin thuốc", layout="wide")


@st.cache_resource(show_spinner="Đang nạp chỉ mục BM25 và BGE-M3...")
def load_retriever():
    return demo_backend.load_retriever()


@st.cache_resource(show_spinner="Đang nạp mô hình ngôn ngữ (Qwen2.5-7B, CPU)...")
def load_pipeline():
    return demo_backend.load_pipeline(load_retriever())


@st.cache_resource
def load_dahr_config():
    return demo_backend.load_dahr_config()


def render_dahr_caption(query):
    config = load_dahr_config()
    anchors = extract_anchors(query, config.lexicon, lexicon_pattern=config.lexicon_pattern)
    detected = ", ".join(anchors.drug) or "không có anchor, giữ nguyên thứ hạng Hybrid"
    st.caption(f"λ cố định = {config.lambdas} · lexicon sha256 {config.lexicon_sha256[:8]} · {detected}")


def render_chunk(rank: int, chunk, score: float | None = None, highlight: str = "") -> None:
    header = f"**[{rank}] {chunk.title}**"
    if chunk.section_title:
        header += f" — {chunk.section_title}"
    if score is not None:
        header += f"  \n<small>score = {score:.4f}</small>"
    st.markdown(header, unsafe_allow_html=True)
    text = html.escape(chunk.content)
    stopwords = {"thuốc", "dụng", "những", "như", "nào", "không", "được", "của"}
    for term in sorted(
        {
            token
            for token in re.findall(r"\w+", highlight.lower())
            if len(token) > 3 and token not in stopwords
        },
        key=len,
        reverse=True,
    ):
        text = re.sub(rf"(?i)\b({re.escape(term)})\b", r"<mark>\1</mark>", text)
    st.markdown(f"<div style='font-size:0.92rem;line-height:1.5'>{text}</div>", unsafe_allow_html=True)
    if chunk.url:
        st.markdown(f"<small>Nguồn: <a href='{html.escape(chunk.url)}' target='_blank'>{html.escape(chunk.url)}</a></small>", unsafe_allow_html=True)


st.title("Tra cứu và hỏi đáp thông tin thuốc tiếng Việt")
st.caption("BM25 · Dense (BGE-M3) · Hybrid RRF · DAHR · RAG có dẫn nguồn — dữ liệu ViMedAQA (drug)")
st.warning(DISCLAIMER)

with st.sidebar:
    st.header("Cấu hình")
    mode = st.radio("Chức năng", ["Tìm kiếm", "Hỏi đáp (RAG)", "So sánh phương pháp"])
    if mode == "Tìm kiếm":
        system = st.selectbox("Phương pháp truy xuất", list(SYSTEM_LABELS), format_func=SYSTEM_LABELS.get, index=2)
        top_k = st.slider("Số kết quả", 3, 20, 10)
    elif mode == "Hỏi đáp (RAG)":
        system = st.selectbox("Phương pháp RAG", ["hybrid", "bm25"], format_func=lambda s: f"{SYSTEM_LABELS[s]}-RAG")
    st.divider()
    st.caption("Mô hình: Qwen2.5-7B-Instruct Q4_K_M (llama.cpp, CPU). Ngữ cảnh: 5 đoạn 200 từ.")

query = st.text_input("Nhập câu hỏi hoặc từ khóa", placeholder="Ví dụ: Thuốc Acarbose có tác dụng phụ gì?")

if mode == "Tìm kiếm" and query:
    try:
        retriever = load_retriever()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    start = time.perf_counter()
    hits = retriever.search(query, system, top_k=top_k)
    elapsed = (time.perf_counter() - start) * 1000
    st.caption(f"{len(hits)} kết quả · {SYSTEM_LABELS[system]} · {elapsed:.0f} ms")
    if system == "dahr":
        render_dahr_caption(query)
    for rank, (chunk_id, score) in enumerate(hits, 1):
        with st.container(border=True):
            render_chunk(rank, retriever.chunk(chunk_id), score, query)

elif mode == "Hỏi đáp (RAG)" and query:
    try:
        pipeline = load_pipeline()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    with st.spinner("Đang truy xuất bằng chứng và sinh câu trả lời (CPU, có thể mất ~1 phút)..."):
        result = pipeline.answer(query, system)
    if result.final_abstain:
        reason = "điểm truy xuất dưới ngưỡng" if result.gate_abstain else "mô hình không tìm thấy thông tin trong các đoạn"
        st.error(f"Không đủ thông tin trong tài liệu để trả lời câu hỏi này. ({reason})")
        if result.answer and not result.llm_abstain:
            with st.expander("Câu trả lời của mô hình (bị chặn bởi ngưỡng truy xuất)"):
                st.write(result.answer)
    else:
        st.subheader("Câu trả lời")
        st.markdown(result.answer)
        if not result.citation_valid:
            st.warning("Câu trả lời có trích dẫn không hợp lệ hoặc không có trích dẫn; hãy kiểm tra lại với nguồn.")
    st.caption(
        f"Truy xuất {result.retrieval_ms:.0f} ms · Sinh {result.generation_ms:.0f} ms · "
        f"điểm ngưỡng {result.gate_score:.3f}"
    )
    st.subheader("Bằng chứng đã đưa cho mô hình")
    cited = set(result.citations)
    for rank, chunk_id in enumerate(result.shown_chunk_ids, 1):
        chunk = pipeline.retriever.chunk(chunk_id)
        label = " · được trích dẫn" if rank in cited else ""
        with st.expander(f"[{rank}] {chunk.title}{label}", expanded=rank in cited):
            render_chunk(rank, chunk, highlight=query)

elif mode == "So sánh phương pháp" and query:
    try:
        retriever = load_retriever()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    cols = st.columns(len(SYSTEM_LABELS))
    for col, system in zip(cols, SYSTEM_LABELS):
        with col:
            st.subheader(SYSTEM_LABELS[system])
            if system == "dahr":
                render_dahr_caption(query)
            start = time.perf_counter()
            hits = retriever.search(query, system, top_k=5)
            st.caption(f"{(time.perf_counter() - start) * 1000:.0f} ms")
            for rank, (chunk_id, score) in enumerate(hits, 1):
                chunk = retriever.chunk(chunk_id)
                with st.expander(f"[{rank}] {chunk.section_title or chunk.title}"):
                    render_chunk(rank, chunk, score, query)
