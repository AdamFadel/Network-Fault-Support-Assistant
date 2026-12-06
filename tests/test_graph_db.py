"""Tests for GraphDB (Student 5) - work WITHOUT a running Neo4j.

Run from the project root:   python -m unittest tests.test_graph_db -v
Live tests (need Neo4j running + graph loaded) run only if NEO4J_PASSWORD is set.

FakeRecord.data() mimics the real neo4j driver: Node -> dict, Relationship ->
(start_dict, type, end_dict). That is why graph_queries must keep Record objects.
"""
import json
import os
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from GraphDB import graph_queries as gq  # noqa: E402
from GraphDB import graph_setup as gs  # noqa: E402
from GraphDB.graph_schema import NODE_KEYS  # noqa: E402

KNOWLEDGE = ROOT / "GraphDB" / "knowledge.json"


# ----------------------------------------------------------- fake driver
class FakeNode(dict):
    def __init__(self, labels, **props):
        super().__init__(props)
        self.labels = frozenset(labels)


class FakeRel(dict):
    def __init__(self, type_, start, end, **props):
        super().__init__(props)
        self.type, self.start_node, self.end_node = type_, start, end


def _export(x):
    if isinstance(x, FakeNode):
        return dict(x)
    if isinstance(x, FakeRel):
        return (dict(x.start_node), x.type, dict(x.end_node))
    if isinstance(x, list):
        return [_export(i) for i in x]
    return x


class FakeRecord:
    def __init__(self, **values):
        self._v = values

    def __getitem__(self, key):
        return self._v[key]

    def data(self):  # same lossy behaviour as the real driver
        return {k: _export(v) for k, v in self._v.items()}


class FakeTx:
    def __init__(self, driver):
        self.driver = driver

    def run(self, cypher, **params):
        self.driver.calls.append((cypher, params))
        return list(self.driver.records)


class FakeSession:
    def __init__(self, driver):
        self.driver = driver

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute_read(self, fn, *args):
        if self.driver.fail:
            raise RuntimeError("database is down")
        return fn(FakeTx(self.driver), *args)


class FakeDriver:
    def __init__(self, records=(), fail=False):
        self.records, self.fail, self.calls, self.closed = list(records), fail, [], False

    def session(self):
        return FakeSession(self)

    def close(self):
        self.closed = True


def sample_records():
    loss = FakeNode(["Fault"], fault_id="packet-loss", name="Packet loss", description="d")
    cause = FakeNode(["Cause"], cause_id="network-congestion", name="Network congestion")
    src = FakeNode(["Source"], source_id="techtarget-packet-loss", title="What is packet loss?",
                   url="https://example.com")
    edge = FakeRel("POSSIBLE_CAUSE", loss, cause, source_id="techtarget-packet-loss", evidence="e")
    return [FakeRecord(node=loss, matched_terms=["packet", "loss"], relationship=edge,
                       neighbor=cause, sources=[src])]


# ------------------------------------------------------------------ tests
class SearchTermTests(unittest.TestCase):
    def test_stop_words_removed(self):
        self.assertEqual(gq._search_terms("What causes packet loss?"), ["cause", "packet", "loss"])

    def test_plurals(self):
        self.assertIn("fault", gq._search_terms("faults"))
        self.assertIn("latency", gq._search_terms("latencies"))
        self.assertIn("device", gq._search_terms("devices"))

    def test_no_duplicates_and_short_words(self):
        self.assertEqual(gq._search_terms("router router is on"), ["router"])

    def test_only_stop_words(self):
        self.assertEqual(gq._search_terms("what is the"), [])


class QueryFunctionTests(unittest.TestCase):
    def test_invalid_questions(self):
        for bad in ["", "   ", None, 5, ["x"]]:
            with self.assertRaises(ValueError):
                gq.query_network_graph(bad, driver=FakeDriver())

    def test_invalid_limit(self):
        for bad in [0, 51, -1, "5", True, 2.5]:
            with self.assertRaises(ValueError):
                gq.query_network_graph("packet loss", driver=FakeDriver(), limit=bad)

    def test_no_terms_returns_empty_shape_without_db(self):
        d = FakeDriver()
        out = gq.query_network_graph("what is the", driver=d)
        self.assertEqual(d.calls, [])
        for key in ("question", "nodes", "relationships", "sources", "results", "ambiguous"):
            self.assertIn(key, out)
        self.assertEqual(out["nodes"], [])

    def test_no_match_returns_empty_lists(self):
        out = gq.query_network_graph("packet loss", driver=FakeDriver(records=[]))
        self.assertEqual((out["nodes"], out["relationships"], out["results"]), ([], [], []))
        self.assertFalse(out["ambiguous"])

    def test_realistic_result_shape(self):
        out = gq.query_network_graph("What causes packet loss?", driver=FakeDriver(sample_records()))
        self.assertEqual(len(out["results"]), 1)
        labels = {tuple(n["labels"]) for n in out["nodes"]}
        self.assertEqual(labels, {("Fault",), ("Cause",)})
        self.assertEqual(out["relationships"][0]["type"], "POSSIBLE_CAUSE")
        self.assertEqual(out["sources"][0]["properties"]["source_id"], "techtarget-packet-loss")
        self.assertFalse(out["ambiguous"])

    def test_user_text_is_a_parameter_not_cypher(self):
        d = FakeDriver()
        gq.query_network_graph("packet loss'; DROP", driver=d)
        cypher, params = d.calls[0]
        self.assertNotIn("DROP", cypher)
        self.assertIn("drop", params["terms"])

    def test_ambiguous_when_top_scores_tie(self):
        a = FakeNode(["Fault"], fault_id="a", name="A")
        b = FakeNode(["Fault"], fault_id="b", name="B")
        recs = [FakeRecord(node=a, matched_terms=["x"], relationship=None, neighbor=None, sources=[]),
                FakeRecord(node=b, matched_terms=["x"], relationship=None, neighbor=None, sources=[])]
        self.assertTrue(gq.query_network_graph("xyz", driver=FakeDriver(recs))["ambiguous"])

    def test_given_driver_is_not_closed(self):
        d = FakeDriver()
        gq.query_network_graph("packet loss", driver=d)
        self.assertFalse(d.closed)

    def test_database_failure_propagates(self):
        with self.assertRaises(Exception):
            gq.query_network_graph("packet loss", driver=FakeDriver(fail=True))


class KnowledgeFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = json.loads(KNOWLEDGE.read_text(encoding="utf-8"))
        cls.nodes = [gs._clean_node(n) for n in data["nodes"]]
        cls.rels = [gs._clean_relationship(r) for r in data["relationships"]]
        cls.ids = {(l, p[NODE_KEYS[l]]) for l, p in cls.nodes}

    def test_every_node_and_relationship_validates(self):
        self.assertGreater(len(self.nodes), 0)
        self.assertGreater(len(self.rels), 0)

    def test_no_duplicate_ids(self):
        self.assertEqual(len(self.ids), len(self.nodes))

    def test_relationship_endpoints_exist(self):
        for r in self.rels:
            for key in ((r["start_label"], r["start_id"]), (r["end_label"], r["end_id"]),
                        ("Source", r["source_id"])):
                self.assertIn(key, self.ids)

    def test_every_node_is_connected(self):
        linked = set()
        for r in self.rels:
            linked |= {(r["start_label"], r["start_id"]), (r["end_label"], r["end_id"]),
                       ("Source", r["source_id"])}
        self.assertEqual(sorted(self.ids - linked), [], "isolated nodes: fix knowledge.json")

    def test_every_relationship_has_evidence_and_source(self):
        for r in self.rels:
            self.assertTrue(r["evidence"] and r["source_id"])

    def test_cautious_relationship_names(self):
        self.assertTrue({r["type"] for r in self.rels} <= {t for _, t, _ in gs.RELATIONSHIPS})


@unittest.skipUnless(os.getenv("NEO4J_PASSWORD"), "needs running Neo4j with graph loaded")
class LiveNeo4jTests(unittest.TestCase):
    def test_packet_loss_question(self):
        out = gq.query_network_graph("What causes packet loss?")
        self.assertTrue(out["nodes"])
        types = {r["type"] for r in out["relationships"]}
        self.assertIn("POSSIBLE_CAUSE", types)
        self.assertTrue(out["sources"])

    def test_unknown_topic_is_empty_not_error(self):
        out = gq.query_network_graph("zzzzqqqq")
        self.assertEqual(out["nodes"], [])


if __name__ == "__main__":
    unittest.main()