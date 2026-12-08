"""Unit tests for ROADGUARD A14 — Road Network Construction."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

import networkx as nx
import pandas as pd

from backend.app.ml.traffic import (
    EmptyRoadNetworkError,
    GeoBounds,
    RoadEdgeRecord,
    RoadNodeRecord,
    RoadNetworkExtractionError,
    TrafficGraphConfig,
    add_road_edge,
    add_road_node,
    build_road_graph,
    build_road_network,
    create_empty_road_graph,
    extract_intersections,
    extract_road_network,
    extract_road_segments,
    get_cache_path,
    load_cached_network,
    load_road_network,
    save_road_network,
)


def _make_sample_config(tmp: Path, **overrides) -> TrafficGraphConfig:
    params = {
        "region_name": "Test Corridor",
        "extraction_mode": "bbox",
        "bounds": GeoBounds(min_lat=34.00, max_lat=34.10, min_lon=-118.30, max_lon=-118.20),
        "cache_dir": tmp / "cache",
        "output_dir": tmp / "road_network",
    }
    params.update(overrides)
    return TrafficGraphConfig(**params)


def _make_synthetic_osm_graph() -> nx.MultiDiGraph:
    """Build a realistic synthetic OSMnx-style MultiDiGraph for A14 testing."""
    g = nx.MultiDiGraph()

    # Intersection node 101 (4-way), 102, 103, 104, and bridge/underpass nodes 201, 202
    g.add_node(101, osmid=101, y=34.0500, x=-118.2500, street_count=4)
    g.add_node(102, osmid=102, y=34.0550, x=-118.2500, street_count=2)
    g.add_node(103, osmid=103, y=34.0500, x=-118.2450, street_count=3)
    g.add_node(104, osmid=104, y=34.0450, x=-118.2500, street_count=1)
    # Grade-separated overpass passing geographically close to 101 without connecting
    g.add_node(201, osmid=201, y=34.0501, x=-118.2501, street_count=1)
    g.add_node(202, osmid=202, y=34.0501, x=-118.2490, street_count=1)

    # 1. One-way motorway ramp (101 -> 102), missing maxspeed & lanes
    g.add_edge(
        101,
        102,
        key=0,
        osmid=1001,
        highway="motorway_link",
        oneway=True,
        length=555.0,
        geometry="LINESTRING (-118.2500 34.0500, -118.2500 34.0550)",
    )
    # 2. Parallel edge between 101 -> 102 with merged osm_way_id tuple and mph speed
    g.add_edge(
        101,
        102,
        key=1,
        osmid=[1002, 1003],
        highway="primary",
        oneway="yes",
        maxspeed="35 mph",
        lanes="2",
        name="Main Bypass",
    )
    # 3. Bidirectional road (101 <-> 103) where source only listed (101, 103) with oneway=False
    g.add_edge(
        101,
        103,
        key=0,
        osmid=1004,
        highway="secondary",
        oneway=False,
        maxspeed="50 km/h",
        lanes="2",
        name="Oak Ave",
        # Omit length intentionally to test geometric fallback calculation
    )
    # 4. Reversed one-way road (104 -> 101 declared as 101 -> 104 with oneway="-1")
    g.add_edge(
        101,
        104,
        key=0,
        osmid=1005,
        highway="tertiary",
        oneway="-1",
        length=550.0,
    )
    # 5. Grade-separated bridge edge (201 -> 202), disconnected from 101 despite proximity
    g.add_edge(
        201,
        202,
        key=0,
        osmid=1006,
        highway="motorway",
        oneway=True,
        bridge="yes",
        length=101.0,
    )
    # 6. Excluded footway edge (must be filtered out by default)
    g.add_edge(
        103,
        104,
        key=0,
        osmid=1007,
        highway="footway",
        oneway=False,
        length=700.0,
    )
    return g


class TestA14RoadNetworkConstruction(unittest.TestCase):
    """Test suite covering all A14 road-network construction requirements."""

    def test_oneway_bidirectional_parallel_and_filtering(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_sample_config(Path(tmpdir))
            raw = _make_synthetic_osm_graph()
            graph = build_road_graph(raw, cfg)

            # Footway (103 <-> 104) must be excluded
            for _, _, _, attrs in graph.edges(keys=True, data=True):
                self.assertNotEqual(attrs.get("highway"), "footway")

            # Parallel edges 101 -> 102 (keys 0 and 1) preserved
            self.assertEqual(graph.number_of_edges("osm_node:101", "osm_node:102"), 2)
            # One-way 101 -> 102 must NOT create reverse 102 -> 101
            self.assertEqual(graph.number_of_edges("osm_node:102", "osm_node:101"), 0)

            # Bidirectional 101 <-> 103 must have both directions
            self.assertEqual(graph.number_of_edges("osm_node:101", "osm_node:103"), 1)
            self.assertEqual(graph.number_of_edges("osm_node:103", "osm_node:101"), 1)

            # Reversed one-way ("-1" on 101->104) must become 104 -> 101 only
            self.assertEqual(graph.number_of_edges("osm_node:104", "osm_node:101"), 1)
            self.assertEqual(graph.number_of_edges("osm_node:101", "osm_node:104"), 0)

            # Bridge (201 -> 202) must NOT be falsely connected to nearby 101
            self.assertFalse(graph.has_edge("osm_node:101", "osm_node:201"))
            self.assertFalse(graph.has_edge("osm_node:201", "osm_node:101"))

    def test_geometry_length_and_missing_attributes_not_fabricated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_sample_config(Path(tmpdir))
            graph = build_road_graph(_make_synthetic_osm_graph(), cfg)
            segments = extract_road_segments(graph)

            ramp = next(s for s in segments if s.highway == "motorway_link")
            # Unavailable maxspeed, lanes, name must remain None
            self.assertIsNone(ramp.maxspeed_kph)
            self.assertIsNone(ramp.lanes)
            self.assertIsNone(ramp.name)
            self.assertEqual(ramp.geometry_wkt, "LINESTRING (-118.25 34.05, -118.25 34.055)")
            self.assertEqual(ramp.length_m, 555.0)

            # Oak Ave omitted length -> computed geometrically (~460 m)
            oak = next(s for s in segments if s.name == "Oak Ave")
            self.assertIsNotNone(oak.length_m)
            self.assertGreater(oak.length_m, 300.0)
            self.assertEqual(oak.maxspeed_kph, 50.0)

            # Parallel primary edge had 35 mph -> converted to kph
            bypass = next(s for s in segments if s.name == "Main Bypass")
            self.assertEqual(bypass.osm_way_id, (1002, 1003))
            self.assertAlmostEqual(bypass.maxspeed_kph, 56.33, places=2)
            self.assertEqual(bypass.lanes, 2)

            bridge = next(s for s in segments if s.bridge == "yes")
            self.assertEqual(bridge.bridge, "yes")
            self.assertIsNone(bridge.tunnel)

    def test_intersection_extraction_and_ambiguity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_sample_config(Path(tmpdir))
            graph = build_road_graph(_make_synthetic_osm_graph(), cfg)
            intersections = extract_intersections(graph)

            node_ids = {i.node_id for i in intersections}
            self.assertIn("osm_node:101", node_ids)
            self.assertIn("osm_node:103", node_ids)
            # Dead-end 104 (street_count=1) and bridge endpoint 201 must not be intersections
            self.assertNotIn("osm_node:104", node_ids)
            self.assertNotIn("osm_node:201", node_ids)

            inter_101 = next(i for i in intersections if i.node_id == "osm_node:101")
            self.assertTrue(inter_101.is_complex)  # street_count == 4
            self.assertTrue(inter_101.is_ambiguous)  # parallel edges present
            self.assertGreaterEqual(inter_101.connected_segment_count, 4)

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_sample_config(Path(tmpdir))
            g = create_empty_road_graph(cfg)
            n1 = RoadNodeRecord(node_id="osm_node:1", osm_node_id=1, lat=34.05, lon=-118.25)
            n2 = RoadNodeRecord(node_id="osm_node:2", osm_node_id=2, lat=34.06, lon=-118.24)
            add_road_node(g, n1)
            add_road_node(g, n2)

            e1 = RoadEdgeRecord(edge_id="edge:dup", u_node_id="osm_node:1", v_node_id="osm_node:2", key=0)
            e2 = RoadEdgeRecord(edge_id="edge:dup", u_node_id="osm_node:1", v_node_id="osm_node:2", key=1)
            add_road_edge(g, e1)
            with self.assertRaises(ValueError):
                add_road_edge(g, e2)

            # Duplicate node_id in raw graph
            raw_dup = nx.MultiDiGraph()
            raw_dup.add_node("a", osmid=99, y=34.05, x=-118.25)
            raw_dup.add_node("b", osmid=99, y=34.06, x=-118.24)
            raw_dup.add_edge("a", "b", key=0, highway="primary")
            with self.assertRaises(ValueError):
                build_road_graph(raw_dup, cfg)

    def test_serialization_and_reload_preserves_ids_and_attributes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = _make_sample_config(tmp)
            graph = build_road_graph(_make_synthetic_osm_graph(), cfg)
            artifacts = save_road_network(graph, cfg)

            expected_keys = {
                "graphml",
                "road_nodes_geojson",
                "road_segments_geojson",
                "road_segments_csv",
                "intersections_csv",
                "graph_metadata_json",
            }
            self.assertEqual(set(artifacts.keys()), expected_keys)
            for path in artifacts.values():
                self.assertTrue(path.exists(), f"Missing artifact: {path}")

            reloaded = load_road_network(artifacts["graphml"])
            self.assertEqual(reloaded.number_of_nodes(), graph.number_of_nodes())
            self.assertEqual(reloaded.number_of_edges(), graph.number_of_edges())

            orig_segs = {s.edge_id: s for s in extract_road_segments(graph)}
            reload_segs = {s.edge_id: s for s in extract_road_segments(reloaded)}
            self.assertEqual(set(orig_segs.keys()), set(reload_segs.keys()))

            for eid, orig in orig_segs.items():
                rel = reload_segs[eid]
                self.assertEqual(rel.osm_way_id, orig.osm_way_id)
                self.assertEqual(rel.canonical_segment_idx, orig.canonical_segment_idx)
                self.assertEqual(rel.oneway, orig.oneway)
                self.assertEqual(rel.highway, orig.highway)
                self.assertEqual(rel.geometry_wkt, orig.geometry_wkt)
                self.assertEqual(rel.maxspeed_kph, orig.maxspeed_kph)

            # Verify GeoJSON & CSV & metadata JSON content
            nodes_geo = json.loads(artifacts["road_nodes_geojson"].read_text(encoding="utf-8"))
            self.assertEqual(nodes_geo["type"], "FeatureCollection")
            self.assertEqual(len(nodes_geo["features"]), graph.number_of_nodes())

            segs_df = pd.read_csv(artifacts["road_segments_csv"])
            self.assertEqual(len(segs_df), graph.number_of_edges())
            self.assertIn("road_id", segs_df.columns)

            meta = json.loads(artifacts["graph_metadata_json"].read_text(encoding="utf-8"))
            self.assertEqual(meta["region_name"], "Test Corridor")
            self.assertEqual(meta["edge_count"], graph.number_of_edges())

    def test_mocked_extraction_caching_and_error_handling(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_sample_config(Path(tmpdir))
            mock_ox = MagicMock()
            mock_ox.graph_from_bbox.return_value = _make_synthetic_osm_graph()

            # First call hits mocked OSMnx and populates cache
            graph1 = build_road_network(cfg, osmnx_module=mock_ox)
            self.assertEqual(mock_ox.graph_from_bbox.call_count, 1)
            self.assertTrue(get_cache_path(cfg).exists())
            self.assertIsNotNone(load_cached_network(cfg))

            # Second call reuses cache without calling OSMnx again
            graph2 = build_road_network(cfg, osmnx_module=mock_ox)
            self.assertEqual(mock_ox.graph_from_bbox.call_count, 1)
            self.assertEqual(graph2.number_of_edges(), graph1.number_of_edges())

            # Empty extraction raises EmptyRoadNetworkError
            mock_ox.graph_from_bbox.return_value = nx.MultiDiGraph()
            with self.assertRaises(EmptyRoadNetworkError):
                extract_road_network(cfg, force_refresh=True, osmnx_module=mock_ox)

            # Network timeout raises RoadNetworkExtractionError
            mock_ox.graph_from_bbox.side_effect = TimeoutError("Overpass API timed out")
            with self.assertRaises(RoadNetworkExtractionError):
                extract_road_network(cfg, force_refresh=True, osmnx_module=mock_ox)

            # All edges filtered out raises EmptyRoadNetworkError
            only_footway = nx.MultiDiGraph()
            only_footway.add_node(1, y=34.05, x=-118.25)
            only_footway.add_node(2, y=34.06, x=-118.24)
            only_footway.add_edge(1, 2, key=0, highway="footway")
            with self.assertRaises(EmptyRoadNetworkError):
                build_road_graph(only_footway, cfg)
