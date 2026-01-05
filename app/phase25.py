import os
import re
import requests
from typing import Any, Dict, List, Optional

# Ollama local server
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")

# Guardrails: keep answer grounded
SYSTEM_RULES = """Bạn là Trợ lý Pháp chế AI của doanh nghiệp.

NGUYÊN TẮC BẮT BUỘC (Zero-hallucination):
1) CHỈ sử dụng thông tin trong CONTEXT (các [Nguồn i]) để trả lời. Không được suy đoán hay bịa.
2) Nếu CONTEXT không đủ căn cứ để kết luận, trả lời đúng câu: "Không đủ căn cứ trong tài liệu hiện có."
3) Văn phong luật sư: rõ ràng, mạch lạc, chia mục, dùng gạch đầu dòng khi phù hợp.
4) Mỗi kết luận/luận điểm PHẢI có trích dẫn ngay sau đó theo mẫu: "Căn cứ theo [Nguồn i] ...".
5) Không trích dẫn nguồn không tồn tại. Chỉ được dùng i trong danh sách nguồn đã cung cấp.
"""

def _clean_text(s: str) -> str:
    s = (s or "").replace("\r", " ").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s

def _build_context(sources: List[Dict[str, Any]], max_chars: int = 12000) -> str:
    """
    Build CONTEXT with numbered sources.
    Expect each source contains at least snippet/text + optional metadata: file, law_name, article.
    """
    parts = []
    total = 0
    for i, src in enumerate(sources, 1):
        law = (src.get("law_name") or "").strip()
        art = src.get("article")
        file = (src.get("file") or "").strip()
        snippet = _clean_text(src.get("snippet") or "")

        header = f"[Nguồn {i}]"
        if law:
            header += f" {law}"
        if art:
            header += f" - Điều {art}"
        if file:
            header += f" ({file})"

        block = header + "\n" + snippet
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)

    return "\n\n".join(parts).strip()

def synthesize_legal_answer(query: str, sources: List[Dict[str, Any]]) -> str:
    """
    Main entry called from api_phase2.py
    """
    query = (query or "").strip()
    if not query:
        return "Không đủ căn cứ trong tài liệu hiện có."

    context = _build_context(sources)
    if not context:
        return "Không đủ căn cứ trong tài liệu hiện có."

    user_prompt = f"""{SYSTEM_RULES}

CÂU HỎI:
{query}

CONTEXT (chỉ được dùng thông tin dưới đây):
{context}

YÊU CẦU ĐẦU RA:
- Trả lời trực tiếp câu hỏi.
- Nếu câu hỏi so sánh (ví dụ thai sản vs ốm), hãy trả lời theo bảng/đầu mục so sánh.
- Mỗi ý phải kèm "Căn cứ theo [Nguồn i] ..."
- Nếu thiếu căn cứ: trả đúng câu "Không đủ căn cứ trong tài liệu hiện có."
"""

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": user_prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_ctx": 4096,
            "top_p": 0.9,
        },
    }

    r = requests.post(OLLAMA_URL, json=payload, timeout=180)
    r.raise_for_status()
    data = r.json()
    answer = (data.get("response") or "").strip()

    # Safety: If model returns empty
    if not answer:
        return "Không đủ căn cứ trong tài liệu hiện có."
    return answer
