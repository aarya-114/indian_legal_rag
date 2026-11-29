import unittest

from src.retrieval.bm25_index import preprocess_for_bm25


class BM25LegalReferenceTokenizationTests(unittest.TestCase):
    def test_section_subsection_and_clause_tokens_are_preserved(self):
        tokens = preprocess_for_bm25("Section 13(1)(ib)")

        self.assertEqual(tokens, [
            "section", "13", "1", "ib", "section_13", "section_13_1",
            "section_13_1_ib",
        ])

    def test_three_digit_section_and_act_terms_are_preserved(self):
        tokens = preprocess_for_bm25(
            "Section 138 of the Negotiable Instruments Act"
        )

        self.assertEqual(tokens, [
            "section", "138", "the", "negotiable", "instruments", "act",
            "section_138",
        ])

    def test_article_number_is_preserved(self):
        self.assertEqual(
            preprocess_for_bm25("Article 21"),
            ["article", "21", "article_21"],
        )

    def test_multiple_section_numbers_are_distinguishable(self):
        tokens = preprocess_for_bm25("Sections 437 and 438")

        self.assertEqual(tokens, [
            "sections", "437", "and", "438", "section_437", "section_438",
        ])
        self.assertNotEqual("section_437", "section_438")

    def test_short_english_words_are_still_filtered(self):
        self.assertEqual(
            preprocess_for_bm25("a law of in act"),
            ["law", "act"],
        )

    def test_same_reference_tokens_are_available_for_query_and_document(self):
        query_tokens = preprocess_for_bm25("Section 13(1)(ib)")
        document_tokens = preprocess_for_bm25(
            "The judgment discusses Section 13(1)(ib) of the Act."
        )

        reference_tokens = {
            "13", "1", "ib", "section_13", "section_13_1", "section_13_1_ib",
        }
        self.assertTrue(reference_tokens.issubset(query_tokens))
        self.assertTrue(reference_tokens.issubset(document_tokens))


if __name__ == "__main__":
    unittest.main()
