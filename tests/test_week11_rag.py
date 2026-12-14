from src.rag.evaluate_week11 import strategies
from src.rag.hybrid import rrf


def test_grid_truncates_both_inputs_before_fusion():
    dense = [str(i) for i in range(40)]
    lexical = dense[::-1]
    ranks = dict(strategies(dense, lexical))
    assert len(ranks) == 11
    assert ranks["dense"] == dense
    assert ranks["bm25"] == lexical
    assert ranks["hybrid-10-1"] == rrf(dense[:10], lexical[:10], k=1)[:10]
    assert ranks["hybrid-20-60"] == rrf(dense[:20], lexical[:20])[:20]
    assert ranks["hybrid-40-10"] == rrf(dense, lexical, k=10)
