"""Tests for RepairKnowledgeStore: durable cross-session (signature -> fix)
persistence, replacing the in-memory-only ring buffer."""
import json

from jiuwen_atm.monitoring.repair_knowledge_store import (
    RepairKnowledgeStore, make_signature,
)


class TestSignature:
    def test_stable_and_order_sensitive_to_inputs(self):
        assert make_signature("Task", "registry_miss", "general-purpose") == \
            make_signature("Task", "registry_miss", "general-purpose")
        assert make_signature("Task", "registry_miss", "a") != \
            make_signature("Task", "registry_miss", "b")


class TestRepairKnowledgeStore:
    def test_recall_on_empty_store_is_none(self, tmp_path):
        store = RepairKnowledgeStore(path=tmp_path / "rks.json")
        assert store.recall("nothing-known") is None

    def test_remember_then_recall_round_trips(self, tmp_path):
        store = RepairKnowledgeStore(path=tmp_path / "rks.json")
        store.remember("sig1", {"chosen": "explore_agent"}, 0.9)
        entry = store.recall("sig1")
        assert entry is not None
        assert entry.fix == {"chosen": "explore_agent"}
        assert entry.confidence == 0.9

    def test_persists_across_instances(self, tmp_path):
        path = tmp_path / "rks.json"
        RepairKnowledgeStore(path=path).remember("sig1", {"chosen": "x"}, 0.8)
        reloaded = RepairKnowledgeStore(path=path)
        assert reloaded.recall("sig1").fix == {"chosen": "x"}

    def test_recall_prefers_highest_confidence(self, tmp_path):
        store = RepairKnowledgeStore(path=tmp_path / "rks.json", max_entries_per_signature=5)
        store.remember("sig1", {"chosen": "low"}, 0.5)
        store.remember("sig1", {"chosen": "high"}, 0.95)
        assert store.recall("sig1").fix == {"chosen": "high"}

    def test_max_entries_per_signature_is_bounded(self, tmp_path):
        store = RepairKnowledgeStore(path=tmp_path / "rks.json", max_entries_per_signature=2)
        for i in range(5):
            store.remember("sig1", {"chosen": f"opt{i}"}, 0.5)
        assert len(store._data["sig1"]) == 2

    def test_record_use_bumps_usage_and_persists(self, tmp_path):
        path = tmp_path / "rks.json"
        store = RepairKnowledgeStore(path=path)
        store.remember("sig1", {"chosen": "x"}, 0.8)
        store.record_use("sig1")
        store.record_use("sig1")
        reloaded = RepairKnowledgeStore(path=path)
        assert reloaded.recall("sig1").uses == 3  # 1 initial + 2 record_use calls

    def test_corrupt_file_degrades_to_empty_store_without_raising(self, tmp_path):
        path = tmp_path / "rks.json"
        path.write_text("{not valid json", encoding="utf-8")
        store = RepairKnowledgeStore(path=path)  # must not raise
        assert store.recall("anything") is None
        assert store.signature_count == 0

    def test_unwritable_directory_degrades_without_raising(self, tmp_path):
        # A path whose parent can never be created (a file standing where a
        # directory is expected) -- remember() must not raise, just skip persistence.
        blocker = tmp_path / "blocker"
        blocker.write_text("x", encoding="utf-8")
        store = RepairKnowledgeStore(path=blocker / "sub" / "rks.json")
        store.remember("sig1", {"chosen": "x"}, 0.8)  # must not raise
        assert store.recall("sig1").fix == {"chosen": "x"}  # still readable in-process

    def test_written_file_is_valid_json(self, tmp_path):
        path = tmp_path / "rks.json"
        RepairKnowledgeStore(path=path).remember("sig1", {"chosen": "x"}, 0.8)
        with path.open() as f:
            data = json.load(f)
        assert "sig1" in data
