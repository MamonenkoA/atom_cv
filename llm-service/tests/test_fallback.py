from app.analyze_fallback import heuristic_analyze


def test_heuristic_merge_signal():
    ctx = {
        "candidate": {
            "candidate_id": "cand_a",
            "status": "unlabeled",
            "samples_count": 5,
            "face_samples_count": 3,
            "best_face_score": 0.7,
            "best_match_score": 0.88,
        },
        "peer_candidates_for_duplicates": [
            {"candidate_id": "cand_b", "best_match_score": 0.85, "samples_count": 4},
        ],
    }
    out = heuristic_analyze(
        candidate_id="cand_a",
        updated_at="t",
        ctx=ctx,
        valid_peer_ids={"cand_b"},
    )
    assert out.suggested_action == "merge"
    assert "cand_b" in out.possible_duplicates
    assert out.fallback is True
