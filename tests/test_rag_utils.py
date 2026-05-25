import unittest

from langchain_core.documents import Document

from rag_utils import (
    build_chunk_metadata,
    clean_text,
    format_context,
    reciprocal_rank_fusion,
)


class RagUtilsTest(unittest.TestCase):
    def test_clean_text_removes_repeated_blank_lines_and_page_noise(self):
        raw = "第一行\r\n\r\n\r\n第 1 页\n\n第二行   继续"

        cleaned = clean_text(raw)

        self.assertEqual(cleaned, "第一行\n第二行 继续")

    def test_build_chunk_metadata_keeps_source_page_and_chunk_identity(self):
        source = Document(
            page_content="费用报销需要审批。",
            metadata={"source": "temp_policy.pdf", "page": 2},
        )

        metadata = build_chunk_metadata(source, "policy.pdf", 3, "pdf")

        self.assertEqual(metadata["source"], "policy.pdf")
        self.assertEqual(metadata["page"], 3)
        self.assertEqual(metadata["chunk_index"], 3)
        self.assertEqual(metadata["doc_type"], "pdf")
        self.assertEqual(metadata["content_type"], "text")

    def test_reciprocal_rank_fusion_combines_vector_and_keyword_rankings(self):
        vector_docs = [
            Document(page_content="A", metadata={"chunk_id": "a"}),
            Document(page_content="B", metadata={"chunk_id": "b"}),
        ]
        keyword_docs = [
            Document(page_content="B", metadata={"chunk_id": "b"}),
            Document(page_content="C", metadata={"chunk_id": "c"}),
        ]

        fused = reciprocal_rank_fusion([vector_docs, keyword_docs], top_k=3, rrf_k=60)

        self.assertEqual([doc.metadata["chunk_id"] for doc in fused], ["b", "a", "c"])

    def test_format_context_deduplicates_and_includes_citation_labels(self):
        docs = [
            Document(
                page_content="费用报销需要直属主管审批。",
                metadata={"source": "policy.pdf", "page": 4, "chunk_id": "x"},
            ),
            Document(
                page_content="费用报销需要直属主管审批。",
                metadata={"source": "policy.pdf", "page": 4, "chunk_id": "x"},
            ),
        ]

        context, sources = format_context(docs, max_chars=500)

        self.assertIn("[1] 来源: policy.pdf, 第 4 页", context)
        self.assertIn("费用报销需要直属主管审批。", context)
        self.assertEqual(sources, [{"id": 1, "source": "policy.pdf", "page": 4}])


if __name__ == "__main__":
    unittest.main()
