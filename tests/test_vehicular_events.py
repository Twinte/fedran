import pytest

from vehicular.events import Contact, Transfer, replay_transfers


def test_shared_capacity_reallocates_after_completion():
    contacts = [Contact(vehicle, "rsu", "west", 0, 3, 1_000_000)
                for vehicle in ("a", "b")]
    transfers = [Transfer("a-up", "a", "west", "upload", 62_500, 0, 3),
                 Transfer("b-up", "b", "west", "upload", 125_000, 0, 3)]
    results = replay_transfers(contacts, transfers, {"rsu": 1_000_000})
    assert [r.status for r in results] == ["complete", "complete"]
    assert [r.completed_at_s for r in results] == pytest.approx([1.0, 1.5])


def test_deadline_and_region_cancellation_prevent_full_delivery():
    contacts = [Contact("a", "rsu", "west", 0, 2, 800)]
    transfers = [Transfer("late", "a", "west", "upload", 150, 0, 1),
                 Transfer("crossed", "a", "west", "download", 150, 0, 2,
                          cancel_s=0.5)]
    results = replay_transfers(contacts, transfers, {"rsu": 800})
    assert results[0].status == "deadline_incomplete"
    assert results[1].status == "cancelled"
    assert sum(r.bytes_completed for r in results) == pytest.approx(100.0)


def test_no_matching_contact_does_not_deliver():
    results = replay_transfers([Contact("a", "rsu", "east", 0, 2, 1000)],
                               [Transfer("t", "a", "west", "upload", 100, 0, 2)],
                               {"rsu": 1000})
    assert results[0].bytes_completed == 0
    assert results[0].status == "deadline_incomplete"
