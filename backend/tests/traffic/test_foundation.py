"""Foundation unit tests for ROADGUARD A.4 road-network graph preparation."""

import json
from pathlib import Path
import tempfile
import unittest

import networkx as nx
import numpy as np
from scipy import sparse

from backend.app.ml.traffic import (
    AdjacencyConfig,
    AdjacencyRecord,
    GeoBounds,
    GraphMetadata,
    IntersectionRecord,
    RoadEdgeRecord,
    RoadNodeRecord,
    SensorMappingConfig,
    SensorMappingRecord,
    TrafficGraphConfig,
    ValidationIssue,
    ValidationResult,
    add_road_edge,
    add_road_node,
    create_empty_road_graph,
    extract_graph_metadata,
    load_traffic_graph_config,
)
from backend.app.ml.traffic.utils import (
    build_canonical_index_mapping,
    build_linestring_wkt,
    haversine_distance_m,
    load_graph_pickle,
    load_sparse_adjacency,
    make_edge_id,
    make_intersection_id,
    make_node_id,
    normalize_sensor_id,
    save_graph_pickle,
    save_sparse_adjacency,
)


class TestTrafficConfig(unittest.TestCase):
    """Tests for configuration loading and invalid configuration handling."""

    def test_load_config_from_json_and_overrides(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg_path = tmp / "region_config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "region_name": "Bay Area Corridor",
                        "extraction_mode": "bbox",
                        "bounds": {
                            "min_lat": 37.2,
                            "max_lat": 37.8,
                            "min_lon": -122.4,
                            "max_lon": -121.8,
                        },
                        "included_road_types": ["motorway", "trunk", "primary"],
                        "excluded_road_types": ["footway", "cycleway"],
                        "adjacency": {"mode": "topological", "directed": True},
                        "sensor_mapping": {"max_snap_distance_m": 150.0},
                    }
                ),
                encoding="utf-8",
            )

            cfg = load_traffic_graph_config(
                config_path=cfg_path,
                overrides={"cache_dir": tmp / "cache", "output_dir": tmp / "out"},
            )
            self.assertEqual(cfg.region_name, "Bay Area Corridor")
            self.assertEqual(cfg.extraction_mode, "bbox")
            self.assertIsNotNone(cfg.bounds)
            self.assertEqual(cfg.bounds.as_osmnx_bbox(), (-122.4, 37.2, -121.8, 37.8))
            self.assertEqual(cfg.included_road_types, ("motorway", "trunk", "primary"))
            self.assertEqual(cfg.sensor_mapping.max_snap_distance_m, 150.0)
            self.assertEqual(cfg.region_output_dir(), tmp / "out" / "bay_area_corridor")

    def test_invalid_configurations_raise_value_error(self):
        # Missing bounds for bbox mode
        with self.assertRaises(ValueError):
            TrafficGraphConfig(region_name="Test", extraction_mode="bbox")

        # Missing place_query for place mode
        with self.assertRaises(ValueError):
            TrafficGraphConfig(region_name="Test", extraction_mode="place")

        # Invalid GeoBounds (min_lat >= max_lat)
        with self.assertRaises(ValueError):
            GeoBounds(min_lat=38.0, max_lat=37.0, min_lon=-122.0, max_lon=-121.0)

        # Overlapping included and excluded road types
        with self.assertRaises(ValueError):
            TrafficGraphConfig(
                region_name="Test",
                extraction_mode="place",
                place_query="Bengaluru, India",
                included_road_types=("primary", "service"),
                excluded_road_types=("service", "footway"),
            )

        # Invalid adjacency threshold
        with self.assertRaises(ValueError):
            AdjacencyConfig(distance_threshold_m=-10.0)

        # Invalid sensor mapping snap distance
        with self.assertRaises(ValueError):
            SensorMappingConfig(max_snap_distance_m=0.0)

        # Missing config file
        with self.assertRaises(FileNotFoundError):
            load_traffic_graph_config(config_path=Path("non_existent_config_12345.json"))


class TestTrafficSchemas(unittest.TestCase):
    """Tests for data contract validation and ID separation."""

    def test_valid_records_preserve_missing_attributes_as_none(self):
        node = RoadNodeRecord(
            node_id="osm_node:1001",
            osm_node_id=1001,
            lat=34.0522,
            lon=-118.2437,
            is_intersection=True,
            street_count=4,
        )
        self.assertEqual(node.osm_node_id, 1001)

        edge = RoadEdgeRecord(
            edge_id="edge:abc:k0",
            u_node_id="osm_node:1001",
            v_node_id="osm_node:1002",
            key=0,
            canonical_segment_idx=0,
            osm_way_id=555123,
            highway="motorway",
            length_m=420.5,
            oneway=True,
        )
        # Optional unavailable attributes must remain None (not fabricated)
        self.assertIsNone(edge.maxspeed_kph)
        self.assertIsNone(edge.lanes)
        self.assertIsNone(edge.name)

        intersection = IntersectionRecord(
            intersection_id="int:osm_node:1001",
            node_id="osm_node:1001",
            lat=34.0522,
            lon=-118.2437,
            osm_node_id=1001,
            incoming_edge_ids=("edge:in:k0",),
            outgoing_edge_ids=("edge:abc:k0",),
        )
        self.assertFalse(intersection.is_complex)

        sensor = SensorMappingRecord(
            sensor_id="773869",
            edge_id="edge:abc:k0",
            canonical_segment_idx=0,
            snap_distance_m=12.4,
            sensor_lat=34.0522,
            sensor_lon=-118.2437,
            matched=True,
        )
        self.assertNotEqual(sensor.sensor_id, sensor.edge_id)

    def test_schema_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            RoadNodeRecord(node_id="n1", lat=95.0, lon=10.0)

        with self.assertRaises(ValueError):
            RoadEdgeRecord(
                edge_id="e1",
                u_node_id="n1",
                v_node_id="n2",
                length_m=-5.0,
            )

        with self.assertRaises(ValueError):
            AdjacencyRecord(
                source_idx=0,
                target_idx=1,
                source_edge_id="e1",
                target_edge_id="e2",
                weight=float("nan"),
            )

        with self.assertRaises(ValueError):
            SensorMappingRecord(sensor_id="773869", matched=True)

        result = ValidationResult.from_issues(
            [
                ValidationIssue(
                    rule_id="R1",
                    category="entities",
                    severity="WARNING",
                    message="Minor warning",
                )
            ]
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.warning_count, 1)


class TestStableIdsAndGeoUtils(unittest.TestCase):
    """Tests for deterministic ID generation and geospatial helpers."""

    def test_id_generation_is_deterministic_and_distinct(self):
        n1 = make_node_id(osm_node_id=123456)
        n2 = make_node_id(osm_node_id=123457)
        n_syn = make_node_id(fallback_coords=(34.0522, -118.2437))

        self.assertEqual(n1, "osm_node:123456")
        self.assertEqual(n_syn, make_node_id(fallback_coords=(34.0522, -118.2437)))
        self.assertNotEqual(n1, n2)

        e_k0 = make_edge_id(n1, n2, key=0, osm_way_id=999)
        e_k1 = make_edge_id(n1, n2, key=1, osm_way_id=999)
        e_rev = make_edge_id(n2, n1, key=0, osm_way_id=999)

        self.assertEqual(e_k0, make_edge_id(n1, n2, key=0, osm_way_id=999))
        self.assertNotEqual(e_k0, e_k1)
        self.assertNotEqual(e_k0, e_rev)
        self.assertEqual(make_intersection_id(n1), "int:osm_node:123456")
        self.assertEqual(normalize_sensor_id(773869), "773869")

        edge_to_idx, idx_to_edge = build_canonical_index_mapping([e_k1, e_k0, e_rev, e_k0])
        self.assertEqual(len(edge_to_idx), 3)
        self.assertEqual(set(edge_to_idx.values()), {0, 1, 2})
        for eid, idx in edge_to_idx.items():
            self.assertEqual(idx_to_edge[idx], eid)

    def test_geo_helpers(self):
        dist = haversine_distance_m(34.0522, -118.2437, 34.0522, -118.2437)
        self.assertEqual(dist, 0.0)
        wkt = build_linestring_wkt([(-118.2437, 34.0522), (-118.2400, 34.0550)])
        self.assertTrue(wkt.startswith("LINESTRING ("))


class TestBasicGraphCreation(unittest.TestCase):
    """Tests for basic MultiDiGraph object creation and artifact I/O."""

    def test_create_and_populate_multidigraph(self):
        cfg = TrafficGraphConfig(
            region_name="Synthetic Corridor",
            extraction_mode="bbox",
            bounds=GeoBounds(min_lat=34.0, max_lat=34.1, min_lon=-118.3, max_lon=-118.2),
        )
        graph = create_empty_road_graph(cfg)
        self.assertIsInstance(graph, nx.MultiDiGraph)
        self.assertTrue(graph.is_directed())

        n1 = RoadNodeRecord(
            node_id=make_node_id(osm_node_id=10),
            osm_node_id=10,
            lat=34.05,
            lon=-118.25,
            is_intersection=True,
            street_count=3,
        )
        n2 = RoadNodeRecord(
            node_id=make_node_id(osm_node_id=20),
            osm_node_id=20,
            lat=34.06,
            lon=-118.24,
            is_intersection=False,
            street_count=2,
        )
        add_road_node(graph, n1)
        add_road_node(graph, n2)

        # Two parallel directed edges between the same nodes (testing MultiDiGraph support)
        e0 = RoadEdgeRecord(
            edge_id=make_edge_id(n1.node_id, n2.node_id, key=0, osm_way_id=501),
            u_node_id=n1.node_id,
            v_node_id=n2.node_id,
            key=0,
            canonical_segment_idx=0,
            osm_way_id=501,
            highway="primary",
            length_m=1420.0,
            oneway=True,
        )
        e1 = RoadEdgeRecord(
            edge_id=make_edge_id(n1.node_id, n2.node_id, key=1, osm_way_id=502),
            u_node_id=n1.node_id,
            v_node_id=n2.node_id,
            key=1,
            canonical_segment_idx=1,
            osm_way_id=502,
            highway="primary_link",
            length_m=310.0,
            oneway=True,
        )
        add_road_edge(graph, e0)
        add_road_edge(graph, e1)

        meta = extract_graph_metadata(graph)
        self.assertIsInstance(meta, GraphMetadata)
        self.assertEqual(meta.node_count, 2)
        self.assertEqual(meta.edge_count, 2)
        self.assertEqual(meta.intersection_count, 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            g_path = save_graph_pickle(graph, tmp / "graph.pkl")
            loaded_graph = load_graph_pickle(g_path)
            self.assertEqual(loaded_graph.number_of_edges(), 2)

            adj = sparse.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
            adj_path = save_sparse_adjacency(adj, tmp / "adj.npz")
            loaded_adj = load_sparse_adjacency(adj_path)
            self.assertEqual(loaded_adj.shape, (2, 2))
