from src.verify import extract_cited_pages, verify_answer


def test_extract_cited_pages():
    assert extract_cited_pages("See [p. 12] and Page 45.") == [12, 45]


def test_abstention_clean():
    res = verify_answer("INSUFFICIENT_CONTEXT", [{"page_num": 1, "text": "syllabus"}])
    assert res["abstained"] is True
    assert res["grounded"] is True
    assert res["reason"] == "abstained_cleanly"


def test_citation_mismatch_flagged():
    ctx = [{"page_num": 110, "text": "Internship credits are awarded in semester 8."}]
    res = verify_answer("Internship credits are listed [p. 10].", ctx)
    assert res["grounded"] is False
    assert res["reason"] == "cited_page_not_in_retrieved"
