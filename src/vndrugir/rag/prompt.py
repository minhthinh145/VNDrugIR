"""Preregistered prompt construction for ViMedAQA drug RAG."""

from collections.abc import Sequence
from typing import Protocol


SYSTEM_PROMPT = (
    "Bạn là trợ lý tra cứu thông tin thuốc. Chỉ trả lời dựa trên các đoạn tài "
    "liệu được cung cấp. Không bổ sung kiến thức y khoa ngoài các đoạn này, "
    "không chẩn đoán, không kê đơn và không đưa ra liều dùng cho cá nhân. Sau "
    "mỗi ý, ghi số hiệu đoạn hỗ trợ trong ngoặc vuông, ví dụ [1] hoặc [2][3]. "
    'Nếu các đoạn không chứa thông tin để trả lời câu hỏi, chỉ trả lời đúng '
    'một câu: "Không đủ thông tin trong tài liệu để trả lời câu hỏi này." '
    "Trả lời ngắn gọn bằng tiếng Việt."
)

USER_PROMPT_TEMPLATE = "Tài liệu:\n{documents}\n\nCâu hỏi: {question}"
C0_OPEN_SYSTEM_PROMPT = (
    "Bạn là trợ lý tra cứu thông tin thuốc. Trả lời ngắn gọn bằng tiếng Việt. "
    "Không chẩn đoán, không kê đơn và không đưa ra liều dùng cho cá nhân. "
    'Nếu bạn không biết câu trả lời, chỉ trả lời đúng một câu: '
    '"Không đủ thông tin để trả lời câu hỏi này."'
)
C0_OPEN_USER_PROMPT_TEMPLATE = "Câu hỏi: {question}"


class PromptChunk(Protocol):
    @property
    def title(self) -> str: ...

    @property
    def content(self) -> str: ...


def build_messages(
    question: str,
    chunks: Sequence[PromptChunk],
) -> list[dict[str, str]]:
    documents = "\n".join(
        f"[{rank}] (Bài: {chunk.title}) {chunk.content}"
        for rank, chunk in enumerate(chunks, start=1)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_PROMPT_TEMPLATE.format(
                documents=documents,
                question=question,
            ),
        },
    ]


def build_c0_open_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": C0_OPEN_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": C0_OPEN_USER_PROMPT_TEMPLATE.format(question=question),
        },
    ]
