"""Tests for ero2.models - Event, Client, Statistics."""

import pytest
from ero2.models import Client, Event, Statistics


class TestEvent:
    def test_ordering_by_time(self):
        e1 = Event(time=1.0, event_id=1, type="arrival", client_id=1)
        e2 = Event(time=0.5, event_id=2, type="arrival", client_id=2)
        assert e2 < e1

    def test_ordering_tie_broken_by_event_id(self):
        e1 = Event(time=1.0, event_id=2, type="arrival", client_id=1)
        e2 = Event(time=1.0, event_id=1, type="departure", client_id=2)
        assert e2 < e1

    def test_default_queue_stage(self):
        e = Event(time=0.0, event_id=0, type="arrival", client_id=0)
        assert e.queue_stage == 1

    def test_custom_queue_stage(self):
        e = Event(time=0.0, event_id=0, type="departure", client_id=0, queue_stage=2)
        assert e.queue_stage == 2


class TestClient:
    def test_sojourn_time(self):
        c = Client(id=1, arrival_time=0.0, departure_time=5.0)
        assert c.sojourn_time == pytest.approx(5.0)

    def test_sojourn_time_not_departed_raises(self):
        c = Client(id=1, arrival_time=0.0)
        with pytest.raises(ValueError, match="has not departed"):
            _ = c.sojourn_time

    def test_rejected_default_false(self):
        c = Client(id=1, arrival_time=1.0)
        assert c.rejected is False

    def test_population_default(self):
        c = Client(id=1, arrival_time=0.0)
        assert c.population == "default"

    def test_sojourn_time_zero(self):
        c = Client(id=1, arrival_time=3.0, departure_time=3.0)
        assert c.sojourn_time == pytest.approx(0.0)


class TestStatistics:
    def test_construction_all_fields(self):
        s = Statistics(
            mean_sojourn=2.5,
            variance_sojourn=0.4,
            rejection_rate=0.1,
            blank_rate=0.05,
            server_utilization=0.8,
            ci_low=2.0,
            ci_high=3.0,
            cohen_d=0.3,
        )
        assert s.mean_sojourn == pytest.approx(2.5)
        assert s.ci_low == pytest.approx(2.0)
        assert s.cohen_d == pytest.approx(0.3)

    def test_construction_defaults(self):
        s = Statistics(
            mean_sojourn=1.0,
            variance_sojourn=0.1,
            rejection_rate=0.0,
            blank_rate=0.0,
            server_utilization=0.5,
        )
        assert s.ci_low == pytest.approx(0.0)
        assert s.ci_high == pytest.approx(0.0)
        assert s.cohen_d is None


def test_statistics_queue_length_defaults_to_zero():
    st = Statistics(mean_sojourn=1.0, variance_sojourn=0.1, rejection_rate=0.0,
                    blank_rate=0.0, server_utilization=0.5)
    assert st.mean_queue_length == 0.0
