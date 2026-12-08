"""Unit tests for ROADGUARD A15 — Graph Connectivity and Adjacency."""

import json
from pathlib import Path
import tempfile
import unittest

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse

from backend.app.ml.traffic import (
    AdjacencyConfig,
    GeoBounds,
    TrafficGraphConfig,
    align_observations_to_road_segments,
    build_road_adjacency,
    build_road_graph,
    load_road_adjacency,
    map_sensors_to_road_network,
    save_road_adjacency,
    save_sensor_mappings,
)


def _make_config(tmp: Path, **adj_overrides) -> TrafficGraphConfig:
    adj_cfg = AdjacencyConfig(**adj_overrides)
    return TrafficGraphConfig(
        region_name="A15 Test Network",
        extraction_mode="bbox",
        bounds=GeoBounds(min_lat=34.00, max_lat=34.10, min_lon=-118.30, max_lon=-118.20),
        cache_dir=tmp / "cache",
        output_dir=tmp / "road_network",
        adjacency=adj_cfg,
    )


def _make_a15_test_graph(tmp: Path, **adj_overrides) -> tuple[nx.MultiDiGraph, TrafficGraphConfig]:
    """Build a graph with one-way chain, parallel edges, bidirectional link, and isolated bridge."""
    raw = nx.MultiDiGraph()
    raw.add_node(1, osmid=1, y=34.050, x=-118.260, street_count=2)
    raw.add_node(2, osmid=2, y=34.050, x=-118.250, street_count=3)
    raw.add_node(3, osmid=3, y=34.055, x=-118.240, street_count=2)
    raw.add_node(4, osmid=4, y=34.045, x=-118.250, street_count=2)
    # Isolated disconnected bridge nodes 10 -> 11
    raw.add_node(10, osmid=10, y=34.051, x=-118.251, street_count=1)
    raw.add_node(11, osmid=11, y=34.051, x=-118.249, street_count=1)

    # Parallel one-way edges 1 -> 2 (key=0 and key=1)
    raw.add_edge(1, 2, key=0, osmid=101, highway="primary", oneway=True, length=900.0)
    raw.add_edge(1, 2, key=1, osmid=102, highway="primary_link", oneway=True, length=920.0)
    # One-way continuation 2 -> 3
    raw.add_edge(2, 3, key=0, osmid=103, highway="primary", oneway=True, length=1100.0)
    # Bidirectional road 2 <-> 4
    raw.add_edge(2, 4, key=0, osmid=104, highway="secondary", oneway=False, length=550.0)
    # Isolated one-way bridge 10 -> 11 (physically close to node 2, NOT connected)
    raw.add_edge(10, 11, key=0, osmid=105, highway="motorway", oneway=True, bridge="yes", length=200.0)

    cfg = _make_config(tmp, **adj_overrides)
    graph = build_road_graph(raw, cfg)
    return graph, cfg


class TestA15GraphConnectivityAndAdjacency(unittest.TestCase):
    """Test suite covering all A15 connectivity, adjacency, and ML-export requirements."""

    def test_directed_oneway_and_parallel_adjacency(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            graph, cfg = _make_a15_test_graph(Path(tmpdir), mode="topological", directed=True)
            artifact = build_road_adjacency(graph, cfg)

            self.assertIsInstance(artifact.matrix, sparse.csr_matrix)
            num_segs = len(artifact.segments)
            # Edges: (1->2 k0), (1->2 k1), (2->3), (2->4), (4->2), (10->11) = 6 segments
            self.assertEqual(num_segs, 6)
            self.assertEqual(artifact.matrix.shape, (6, 6))
            # Self-loops disabled by default
            self.assertTrue(np.allclose(artifact.matrix.diagonal(), 0.0))

            seg_by_nodes_key = {
                (s.u_node_id, s.v_node_id, s.key): s.canonical_segment_idx
                for s in artifact.segments
            }
            i_12_k0 = seg_by_nodes_key[("osm_node:1", "osm_node:2", 0)]
            i_12_k1 = seg_by_nodes_key[("osm_node:1", "osm_node:2", 1)]
            i_23 = seg_by_nodes_key[("osm_node:2", "osm_node:3", 0)]
            i_24 = seg_by_nodes_key[("osm_node:2", "osm_node:4", 0)]
            i_42 = seg_by_nodes_key[("osm_node:4", "osm_node:2", 0)]
            i_iso = seg_by_nodes_key[("osm_node:10", "osm_node:11", 0)]

            # Both parallel edges (1->2) connect to outgoing (2->3) and (2->4), NOT reverse
            self.assertEqual(artifact.matrix[i_12_k0, i_23], 1.0)
            self.assertEqual(artifact.matrix[i_12_k1, i_23], 1.0)
            self.assertEqual(artifact.matrix[i_12_k0, i_24], 1.0)
            self.assertEqual(artifact.matrix[i_23, i_12_k0], 0.0)
            # Matrix must be asymmetric for directed one-way network
            self.assertFalse(
                np.allclose(artifact.matrix.toarray(), artifact.matrix.toarray().T)
            )

            # Bidirectional (4->2) connects to (2->3) and (2->4)
            self.assertEqual(artifact.matrix[i_42, i_23], 1.0)
            self.assertEqual(artifact.matrix[i_42, i_24], 1.0)

            # Isolated bridge segment has zero incoming and zero outgoing links
            self.assertEqual(artifact.matrix[i_iso, :].sum(), 0.0)
            self.assertEqual(artifact.matrix[:, i_iso].sum(), 0.0)

    def test_undirected_bidirectional_adjacency_and_self_loops(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            graph, cfg = _make_a15_test_graph(
                Path(tmpdir), mode="topological", directed=False, include_self_loops=True
            )
            artifact = build_road_adjacency(graph, cfg)

            dense = artifact.matrix.toarray()
            # Undirected topological adjacency is symmetric
            self.assertTrue(np.allclose(dense, dense.T))
            # Self-loops enabled explicitly
            self.assertTrue(np.allclose(dense.diagonal(), 1.0))

    def test_disconnected_components_and_isolated_reporting(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            graph, cfg = _make_a15_test_graph(Path(tmpdir))
            artifact = build_road_adjacency(graph, cfg)
            summary = artifact.connectivity_summary

            node_conn = summary["node_graph_connectivity"]
            seg_conn = summary["segment_graph_connectivity"]

            # Main cluster {1,2,3,4} + isolated bridge {10,11} => 2 weakly connected components
            self.assertEqual(node_conn["weakly_connected_components_count"], 2)
            self.assertEqual(node_conn["disconnected_regions_count"], 1)
            self.assertGreater(node_conn["strongly_connected_components_count"], 2)

            # Segment graph: isolated bridge segment (10->11) reported explicitly
            self.assertEqual(seg_conn["weakly_connected_components_count"], 2)
            self.assertEqual(seg_conn["isolated_road_segments_count"], 1)

    def test_deterministic_ordering_and_ml_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            graph, cfg = _make_a15_test_graph(tmp)

            art1 = build_road_adjacency(graph, cfg)
            art2 = build_road_adjacency(graph, cfg)
            self.assertEqual(art1.edge_to_idx, art2.edge_to_idx)
            self.assertTrue(np.array_equal(art1.edge_index, art2.edge_index))
            self.assertTrue(np.allclose(art1.matrix.toarray(), art2.matrix.toarray()))

            paths = save_road_adjacency(art1, cfg)
            expected_keys = {
                "road_adjacency_matrix_npz",
                "road_edge_index_npy",
                "road_edge_attributes_csv",
                "road_segment_index_csv",
                "road_connectivity_json",
            }
            self.assertEqual(set(paths.keys()), expected_keys)
            for path in paths.values():
                self.assertTrue(path.exists(), f"Missing A15 artifact: {path}")

            reloaded = load_road_adjacency(cfg.region_output_dir())
            reloaded_mat = reloaded["matrix"]
            reloaded_ei = reloaded["edge_index"]
            seg_index_df = reloaded["segment_index"]

            self.assertEqual(reloaded_ei.shape[0], 2)
            self.assertEqual(reloaded_ei.shape[1], reloaded_mat.nnz)
            self.assertEqual(len(seg_index_df), len(art1.segments))

            # Every edge_index pair must match a non-zero entry in sparse matrix & valid segment index
            valid_indices = set(seg_index_df["canonical_segment_idx"].tolist())
            for src, dst in zip(reloaded_ei[0], reloaded_ei[1]):
                self.assertIn(int(src), valid_indices)
                self.assertIn(int(dst), valid_indices)
                self.assertGreater(reloaded_mat[int(src), int(dst)], 0.0)

            connectivity_json = json.loads(paths["road_connectivity_json"].read_text(encoding="utf-8"))
            self.assertIn("relationship_definitions", connectivity_json)
            self.assertIn("weak_vs_strong_explanation", connectivity_json)

    def test_invalid_road_references_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(Path(tmpdir))
            empty = nx.MultiDiGraph()
            with self.assertRaises(ValueError):
                build_road_adjacency(empty, cfg)

            bad = nx.MultiDiGraph()
            bad.add_node("n1", y=34.05, x=-118.25)
            bad.add_node("n2", y=34.06, x=-118.24)
            bad.add_edge("n1", "n2", key=0, edge_id="dup_edge")
            bad.add_edge("n2", "n1", key=0, edge_id="dup_edge")
            with self.assertRaises(ValueError):
                build_road_adjacency(bad, cfg)

    def test_sensor_mapping_and_observation_alignment(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            graph, cfg = _make_a15_test_graph(tmp)

            sensors_df = pd.DataFrame(
                [
                    {"sensor_id": "773869", "latitude": 34.0500, "longitude": -118.2550},
                    {"sensor_id": "767541", "latitude": 34.0525, "longitude": -118.2450},
                    # Far away sensor outside 250m max_snap_distance_m
                    {"sensor_id": "999999", "latitude": 34.0900, "longitude": -118.2100},
                ]
            )
            mappings = map_sensors_to_road_network(graph, sensors_df, cfg)
            self.assertEqual(len(mappings), 3)

            matched = [m for m in mappings if m.matched]
            unmatched = [m for m in mappings if not m.matched]
            self.assertEqual(len(matched), 2)
            self.assertEqual(len(unmatched), 1)
            self.assertEqual(unmatched[0].sensor_id, "999999")
            for m in matched:
                self.assertNotEqual(m.sensor_id, m.edge_id)
                self.assertIsNotNone(m.canonical_segment_idx)

            obs_df = pd.DataFrame(
                {
                    "timestamp": ["2026-01-01 00:00:00", "2026-01-01 00:05:00"],
                    "773869": [64.5, 62.0],
                    "767541": [58.0, 55.5],
                    "999999": [70.0, 70.0],
                }
            )
            aligned = align_observations_to_road_segments(obs_df, mappings)
            self.assertIn("timestamp", aligned.columns)
            self.assertNotIn("999999", aligned.columns)
            self.assertEqual(len(aligned), 2)

            mapping_csv = save_sensor_mappings(mappings, tmp / "out")
            self.assertTrue(mapping_csv.exists())
