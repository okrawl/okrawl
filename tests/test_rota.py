"""The rota picks up crawlers started on chain and drops stopped ones without restarting the crawlers."""
from crawler.worker import Rota


def test_rota_takes_turns_and_refreshes():
    current = [("t1", "team", None), ("x1", "alice", "0xa")]
    rota = Rota(list(current), refresh=lambda: list(current), every_s=0)
    assert [rota.next()[0] for _ in range(4)] == ["t1", "x1", "t1", "x1"]

    current.append(("x2", "bob", "0xb"))       # bob starts a crawler on chain
    seen = {rota.next()[0] for _ in range(6)}
    assert seen == {"t1", "x1", "x2"}

    current.remove(("x1", "alice", "0xa"))     # alice stops hers
    assert "x1" not in {rota.next()[0] for _ in range(6)}


def test_rota_keeps_turns_when_refresh_fails_or_is_empty():
    calls = {"n": 0}

    def broken():
        calls["n"] += 1
        raise RuntimeError("database busy")

    rota = Rota([("t1", "team", None)], refresh=broken, every_s=0)
    assert rota.next()[0] == "t1" and calls["n"] == 1
    rota = Rota([("t1", "team", None)], refresh=lambda: [], every_s=0)
    assert rota.next()[0] == "t1"


def test_rota_refreshes_at_most_every_interval():
    calls = {"n": 0}

    def count():
        calls["n"] += 1
        return [("t1", "team", None)]

    rota = Rota([("t1", "team", None)], refresh=count, every_s=3600)
    for _ in range(50):
        rota.next()
    assert calls["n"] == 0


def test_rota_continues_where_it_stopped_after_a_restart():
    specs = [("a", "a", None), ("b", "b", None), ("c", "c", None)]
    assert [Rota(specs, start_id="b").next()[0] for _ in range(1)] == ["b"]
    r = Rota(specs, start_id="gone")   # a crawler that stopped meanwhile: start from the first
    assert [r.next()[0] for _ in range(4)] == ["a", "b", "c", "a"]
