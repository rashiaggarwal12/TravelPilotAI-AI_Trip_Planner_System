import eval.monitoring_eval as me
from tests.conftest import make_travel_response


def test_heldout_scoring_reports_agreement_and_kappa(tmp_path, monkeypatch):
    plan = make_travel_response()  # day 1: fort, lunch, beach, cruise, dinner
    plans = {1: plan}
    original = {"1.1.0": True, "1.1.2": True, "1.1.3": True, "1.2.0": False}
    sheet = tmp_path / "heldout.csv"
    sheet.write_text(
        "id,destination,category,title,location,outdoor\n"
        "1.1.0,Goa,sightseeing,Fort,Fort Aguada,y\n"
        "1.1.2,Goa,rest,Beach,Baga Beach,y\n"
        "1.1.3,Goa,activity,Cruise,Mandovi River,n\n"   # disagrees with original
        "1.2.0,Goa,sightseeing,Churches,Basilica,n\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(me, "HELDOUT_PATH", sheet)

    out = me.eval_heldout(plans, original)

    assert out["n_heldout_labeled"] == 4
    assert out["agreement_with_original_labels_pct"] == 75.0
    assert out["cohens_kappa"] == 0.5
    assert len(out["disagreements"]) == 1
    assert out["n_tuning"] == 0


def test_unfilled_sheet_is_reported_not_scored(tmp_path, monkeypatch):
    sheet = tmp_path / "heldout.csv"
    sheet.write_text("id,destination,category,title,location,outdoor\n1.1.0,Goa,x,y,z,\n", encoding="utf-8")
    monkeypatch.setattr(me, "HELDOUT_PATH", sheet)
    assert me.eval_heldout({}, {})["status"] == "sheet not labeled yet"
