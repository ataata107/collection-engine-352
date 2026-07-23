from fastapi.testclient import TestClient

from collection_engine.api.app import app

client = TestClient(app)


def test_health_endpoint_reports_ok():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_generate_collections_runs_full_pipeline_and_ranks_candidates():
    response = client.post(
        "/collections/generate",
        json={
            "query": "hiking gear for cold mountain trails",
            "locale": "en-US",
            "user_context": {
                "user_id": "shopper-1",
                "category_affinities": {"footwear": 0.9, "outerwear": 0.9, "kitchen": 0.1},
            },
            "candidate_top_ks": [2, 5],
        },
    )

    assert response.status_code == 200
    ranked = response.json()

    assert len(ranked) == 2
    ranks = [entry["rank"] for entry in ranked]
    assert ranks == [1, 2]

    final_scores = [entry["final_score"] for entry in ranked]
    assert final_scores == sorted(final_scores, reverse=True)

    for entry in ranked:
        assert entry["collection"]["locale"] == "en-US"
        assert 0.0 <= entry["evaluation"]["overall_score"] <= 1.0
        assert 0.0 <= entry["personalization_score"] <= 1.0


def test_generate_collections_rejects_empty_candidate_top_ks():
    response = client.post(
        "/collections/generate",
        json={
            "query": "hiking gear",
            "locale": "en-US",
            "user_context": {"user_id": "shopper-1", "category_affinities": {}},
            "candidate_top_ks": [],
        },
    )

    assert response.status_code == 422
