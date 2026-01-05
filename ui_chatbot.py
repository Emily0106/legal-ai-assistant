import requests
import streamlit as st

API_URL = "http://127.0.0.1:8001/query"

st.set_page_config(page_title="Legal AI Assistant", page_icon="⚖️", layout="wide")
st.title("⚖️ Legal AI Assistant (RAG + Ollama)")
st.caption("Nhập câu hỏi pháp chế. Hệ thống sẽ truy hồi nguồn và tổng hợp câu trả lời có trích dẫn.")

with st.sidebar:
    st.subheader("Cấu hình truy hồi")
    top_k = st.slider("top_k (số nguồn trả về)", 1, 10, 5)
    bm25_k = st.slider("bm25_k", 5, 50, 20)
    vector_k = st.slider("vector_k", 5, 50, 20)
    do_synthesis = st.toggle("Synthesis (Phase 3 style)", value=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

# Hiển thị chat history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Ví dụ: Nghỉ thai sản khác gì nghỉ ốm thường?")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    payload = {
        "query": prompt,
        "top_k": top_k,
        "bm25_k": bm25_k,
        "vector_k": vector_k,
        "do_synthesis": do_synthesis,
    }

    with st.chat_message("assistant"):
        with st.spinner("Đang truy hồi và tổng hợp..."):
            try:
                r = requests.post(API_URL, json=payload, timeout=180)
                r.raise_for_status()
                data = r.json()

                answer = data.get("answer", "")
                sources = data.get("sources", [])

                st.markdown(answer if answer else "_(Không có câu trả lời)_")

                if sources:
                    with st.expander("📌 Nguồn trích dẫn (sources)", expanded=False):
                        for i, s in enumerate(sources, 1):
                            st.markdown(f"**[Nguồn {i}]**")
                            st.write({
                                "law_name": s.get("law_name"),
                                "article": s.get("article"),
                                "file": s.get("file"),
                                "fused_score": s.get("fused_score"),
                                "bm25_or_vector_score": s.get("bm25_or_vector_score"),
                                "matched_keywords": s.get("matched_keywords"),
                            })
                            st.caption(s.get("snippet", "")[:800])
                            st.divider()

                st.session_state.messages.append({"role": "assistant", "content": answer})

            except Exception as e:
                st.error(f"Lỗi gọi API: {e}")
