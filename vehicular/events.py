"""Byte-conserving transfer replay over declared contact intervals."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Contact:
    vehicle: str
    rsu: str
    server: str
    start_s: float
    end_s: float
    link_bps: float


@dataclass(frozen=True)
class Transfer:
    transfer_id: str
    vehicle: str
    server: str
    direction: str
    bytes_requested: int
    start_s: float
    deadline_s: float
    cancel_s: float | None = None


@dataclass(frozen=True)
class TransferResult:
    transfer_id: str
    bytes_completed: float
    completed_at_s: float | None
    status: str


def replay_transfers(contacts: list[Contact], transfers: list[Transfer],
                     rsu_capacity_bps: dict[str, float]) -> list[TransferResult]:
    """Equal-share processor service with deterministic association and deadlines.

    At each event boundary, eligible transfers select their best available RSU.
    All transfers at an RSU share its capacity equally; unused shares are not
    borrowed from a different RSU. A completion immediately frees its share.
    """
    if len({t.transfer_id for t in transfers}) != len(transfers):
        raise ValueError("Duplicate transfer IDs")
    for t in transfers:
        if t.bytes_requested < 0 or t.deadline_s <= t.start_s:
            raise ValueError("Invalid transfer size or time window")
    for c in contacts:
        if c.end_s <= c.start_s or c.link_bps <= 0:
            raise ValueError("Invalid contact interval")
        if c.rsu not in rsu_capacity_bps or rsu_capacity_bps[c.rsu] <= 0:
            raise ValueError(f"Missing positive capacity for {c.rsu}")
    boundaries = sorted({time for c in contacts for time in (c.start_s, c.end_s)} |
                        {time for t in transfers for time in
                         (t.start_s, t.deadline_s, t.cancel_s) if time is not None})
    remaining = {t.transfer_id: float(t.bytes_requested) for t in transfers}
    finished: dict[str, float] = {t.transfer_id: t.start_s for t in transfers
                                  if t.bytes_requested == 0}
    delivered = {t.transfer_id: 0.0 for t in transfers}
    if not boundaries:
        return []
    for left, right in zip(boundaries, boundaries[1:]):
        now = left
        while now < right - 1e-12:
            active = [t for t in transfers if t.transfer_id not in finished
                      and t.start_s <= now < t.deadline_s
                      and (t.cancel_s is None or now < t.cancel_s)]
            chosen = {}
            for transfer in active:
                eligible = [c for c in contacts if c.vehicle == transfer.vehicle
                            and c.server == transfer.server
                            and c.start_s <= now < c.end_s]
                if eligible:
                    contact = min(eligible, key=lambda c: (-c.link_bps, c.rsu))
                    chosen[transfer.transfer_id] = contact
            users: dict[str, int] = {}
            for contact in chosen.values():
                users[contact.rsu] = users.get(contact.rsu, 0) + 1
            rates = {transfer_id: min(contact.link_bps,
                                     rsu_capacity_bps[contact.rsu] / users[contact.rsu]) / 8
                     for transfer_id, contact in chosen.items()}
            if not rates:
                break
            duration = min(right - now,
                           min(remaining[transfer_id] / rate
                               for transfer_id, rate in rates.items()))
            if duration <= 0:
                raise RuntimeError("Transfer service made no progress")
            for transfer_id, rate in rates.items():
                amount = min(remaining[transfer_id], rate * duration)
                remaining[transfer_id] -= amount
                delivered[transfer_id] += amount
            now += duration
            for transfer_id in rates:
                if remaining[transfer_id] <= 1e-8:
                    finished[transfer_id] = now
    return _results(transfers, finished, delivered)


def _results(transfers, finished, delivered) -> list[TransferResult]:
    results = []
    for t in transfers:
        completed_at = finished.get(t.transfer_id)
        status = "complete" if completed_at is not None else (
            "cancelled" if t.cancel_s is not None and t.cancel_s <= t.deadline_s
            else "deadline_incomplete")
        results.append(TransferResult(t.transfer_id,
                                      float(t.bytes_requested) if completed_at is not None
                                      else delivered[t.transfer_id],
                                      completed_at, status))
    return results


def replay_transfers_indexed(contacts: list[Contact], transfers: list[Transfer],
                             rsu_capacity_bps: dict[str, float]) -> list[TransferResult]:
    """Same service rule as `replay_transfers`, with contacts indexed by
    (vehicle, server) and event boundaries restricted to vehicles that have
    transfers. Intended for city-scale replays; equality with the reference
    implementation is tested on randomized cases."""
    if len({t.transfer_id for t in transfers}) != len(transfers):
        raise ValueError("Duplicate transfer IDs")
    for t in transfers:
        if t.bytes_requested < 0 or t.deadline_s <= t.start_s:
            raise ValueError("Invalid transfer size or time window")
    wanted = {(t.vehicle, t.server) for t in transfers}
    index: dict[tuple[str, str], list[Contact]] = {}
    for c in contacts:
        if c.end_s <= c.start_s or c.link_bps <= 0:
            raise ValueError("Invalid contact interval")
        if c.rsu not in rsu_capacity_bps or rsu_capacity_bps[c.rsu] <= 0:
            raise ValueError(f"Missing positive capacity for {c.rsu}")
        if (c.vehicle, c.server) in wanted:
            index.setdefault((c.vehicle, c.server), []).append(c)
    boundaries = sorted({time for group in index.values() for c in group
                         for time in (c.start_s, c.end_s)} |
                        {time for t in transfers for time in
                         (t.start_s, t.deadline_s, t.cancel_s) if time is not None})
    remaining = {t.transfer_id: float(t.bytes_requested) for t in transfers}
    finished: dict[str, float] = {t.transfer_id: t.start_s for t in transfers
                                  if t.bytes_requested == 0}
    delivered = {t.transfer_id: 0.0 for t in transfers}
    if not boundaries:
        return []
    for left, right in zip(boundaries, boundaries[1:]):
        now = left
        while now < right - 1e-12:
            chosen = {}
            for transfer in transfers:
                if (transfer.transfer_id in finished
                        or not transfer.start_s <= now < transfer.deadline_s
                        or (transfer.cancel_s is not None and now >= transfer.cancel_s)):
                    continue
                eligible = [c for c in index.get((transfer.vehicle, transfer.server), ())
                            if c.start_s <= now < c.end_s]
                if eligible:
                    chosen[transfer.transfer_id] = min(
                        eligible, key=lambda c: (-c.link_bps, c.rsu))
            if not chosen:
                break
            users: dict[str, int] = {}
            for contact in chosen.values():
                users[contact.rsu] = users.get(contact.rsu, 0) + 1
            rates = {tid: min(c.link_bps, rsu_capacity_bps[c.rsu] / users[c.rsu]) / 8
                     for tid, c in chosen.items()}
            duration = min(right - now, min(remaining[tid] / rate
                                            for tid, rate in rates.items()))
            if duration <= 0:
                raise RuntimeError("Transfer service made no progress")
            for tid, rate in rates.items():
                amount = min(remaining[tid], rate * duration)
                remaining[tid] -= amount
                delivered[tid] += amount
            now += duration
            for tid in rates:
                if remaining[tid] <= 1e-8:
                    finished[tid] = now
    return _results(transfers, finished, delivered)
