from olist_assistant.evaluation import (execution_match, keyword_hit, macro_f1, ndcg_at_k,
                                        recall_at_k, reciprocal_rank)


def test_retrieval_metrics():
    ret = ["a", "b", "c"]
    assert recall_at_k(ret, ["b", "z"], 3) == 0.5
    assert reciprocal_rank(ret, ["c"]) == 1 / 3
    assert ndcg_at_k(ret, ["a"], 3) == 1.0
    assert reciprocal_rank(ret, ["z"]) == 0


def test_execution_match_relaxed():
    assert execution_match([(625,)], [(625,)])
    assert execution_match([("canceled", 625)], [(625,)])               # extra label column
    assert execution_match([(4.0899,)], [(4.09,)])                       # rounding
    assert execution_match([("b", 2), ("a", 1)], [("a", 1), ("b", 2)])   # unordered
    assert not execution_match([("b", 2), ("a", 1)], [("a", 1), ("b", 2)], ordered=True)
    assert not execution_match([(1,)], [(2,)])
    assert execution_match([("2017-11",)], [("2017-11", 7544)])         # label only, top-1
    assert not execution_match([("2017-10",)], [("2017-11", 7544)])


def test_keyword_and_f1():
    assert keyword_hit("Il y a 3 346 commandes", ["3 ?346"])
    assert keyword_hit("paiement par carte de crédit", ["carte de crédit|credit_card"])
    assert macro_f1(["a", "b"], ["a", "b"]) == 1.0
