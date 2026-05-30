# -*- coding: utf-8 -*-
import json
import numpy as np
import torch
import dgl

from OCC.Core.BRep import BRep_Tool
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Extend import TopologyUtils
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Solid, topods
from OCC.Core.GProp import GProp_GProps
from OCC.Core.BRepGProp import (
    brepgprop_LinearProperties,
    brepgprop_SurfaceProperties,
    brepgprop_VolumeProperties,
)
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib_Add
from OCC.Core.GeomAbs import (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, 
                              GeomAbs_Sphere, GeomAbs_Torus, GeomAbs_BezierSurface, 
                              GeomAbs_BSplineSurface, GeomAbs_Line, GeomAbs_Circle, 
                              GeomAbs_Ellipse)

from occwl.edge_data_extractor import EdgeDataExtractor, EdgeConvexity
from occwl.edge import Edge
from occwl.face import Face
from occwl.solid import Solid
from occwl.uvgrid import uvgrid
from occwl.graph import face_adjacency


def scale_solid_to_unit_box(solid):
    """
    Scale the solid or shell to a unit box [-1, 1]^3
    """
    if isinstance(solid, Solid):
        return solid.scale_to_unit_box(copy=True)
    solid_wrapper = Solid(solid, allow_compound=True)
    solid_wrapper = solid_wrapper.scale_to_unit_box(copy=True)
    return solid_wrapper.topods_shape()


def extract_solids_from_compound(compound):
    solids = []
    explorer = TopExp_Explorer(compound, TopAbs_SOLID)

    while explorer.More():
        solid = explorer.Current()
        if BRepCheck_Analyzer(solid).IsValid():
            solids.append(topods.Solid(solid))
        explorer.Next()

    return solids


def get_largest_solid(compound):
    solids = extract_solids_from_compound(compound)
    if not solids:
        return None

    largest_solid = None
    largest_volume = 0.0
    for solid in solids:
        props = GProp_GProps()
        brepgprop_VolumeProperties(solid, props)
        volume = props.Mass()
        if volume > largest_volume:
            largest_volume = volume
            largest_solid = solid

    return largest_solid


def process_compound_shape(shape):
    if isinstance(shape, TopoDS_Compound):
        return get_largest_solid(shape) or shape
    return shape


class TopologyChecker:
    # modified from BREPNET: https://github.com/AutodeskAILab/BRepNet/blob/master/pipeline/extract_brepnet_data_from_step.py
    def find_edges_from_wires(self, top_exp):
        edge_set = set()
        for wire in top_exp.wires():
            wire_exp = TopologyUtils.WireExplorer(wire)
            for edge in wire_exp.ordered_edges():
                edge_set.add(edge)
        return edge_set

    def find_edges_from_top_exp(self, top_exp):
        edge_set = set(top_exp.edges())
        return edge_set

    def check_closed(self, body):
        top_exp = TopologyUtils.TopologyExplorer(body, ignore_orientation=False)
        edges_from_wires = self.find_edges_from_wires(top_exp)
        edges_from_top_exp = self.find_edges_from_top_exp(top_exp)
        missing_edges = edges_from_top_exp - edges_from_wires
        return len(missing_edges) == 0

    def check_manifold(self, top_exp):
        faces = set()
        for shell in top_exp.shells():
            for face in top_exp._loop_topo(TopAbs_FACE, shell):
                if face in faces:
                    return False
                faces.add(face)
        return True

    def check_unique_coedges(self, top_exp):
        coedge_set = set()
        for loop in top_exp.wires():
            wire_exp = TopologyUtils.WireExplorer(loop)
            for coedge in wire_exp.ordered_edges():
                orientation = coedge.Orientation()
                tup = (coedge, orientation)
                if tup in coedge_set:
                    return False
                coedge_set.add(tup)
        return True

    def __call__(self, body):
        top_exp = TopologyUtils.TopologyExplorer(body, ignore_orientation=True)
        if top_exp.number_of_faces() == 0:
            return False
        analyzer = BRepCheck_Analyzer(body)
        if not analyzer.IsValid(body):
            return False
        if not self.check_manifold(top_exp):
            return False
        if not self.check_closed(body):
            return False
        if not self.check_unique_coedges(top_exp):
            return False
        return True


class AAGExtractor:
    def __init__(
        self, 
        step_file, 
        attribute_schema, 
        scale_body=True,
        max_faces=None  
    ):
        self.step_file = step_file
        self.attribute_schema = attribute_schema
        self.scale_body = scale_body
        self.max_faces = max_faces  
        self.use_uv = "UV-grid" in self.attribute_schema.keys()
        self.topchecker = TopologyChecker()
        self.shape = None
        if self.use_uv:
            self.num_srf_u = self.attribute_schema["UV-grid"]["num_srf_u"]
            self.num_srf_v = self.attribute_schema["UV-grid"]["num_srf_v"]
            self.num_crv_u = self.attribute_schema["UV-grid"]["num_crv_u"]

    def process(self):
        """Create an attributed adjacency graph from the given STEP body."""
        if self.shape is None:
            self.body = self.load_body_from_step()
        else:
            self.body = self.shape
            
        if self.body is None:
            return None, "LOAD_STEP_FAILED"
        
        if not self.topchecker(self.body):
            return None, "INVALID_TOPOLOGY"
        
        
        if self.max_faces is not None:
            face_explorer = TopologyUtils.TopologyExplorer(self.body)
            num_faces = face_explorer.number_of_faces()
            if num_faces > self.max_faces:
                return None, f"SKIPPED_HIGH_FACES_{num_faces}"

        if not isinstance(self.body, TopoDS_Solid):
            if isinstance(self.body, TopoDS_Compound):
                self.body = process_compound_shape(self.body)
                if not isinstance(self.body, TopoDS_Solid):
                    return None, "COMPOUND_TO_SOLID_FAILED"
            else:
                return None, "NOT_SOLID_OR_COMPOUND"
        
        if self.scale_body:
            self.body = scale_solid_to_unit_box(self.body)

        graph_nx = face_adjacency(Solid(self.body))

        graph_face_attr = []
        graph_face_grid = []
        graph_face_aabb = []
        graph_face_uv_params_list = [] 

        len_of_face_attr = len(self.attribute_schema["face_attributes"]) + (
            2 if "FaceCentroidAttribute" in self.attribute_schema["face_attributes"] else 0
        )
        
        for face_idx in graph_nx.nodes:
            face = graph_nx.nodes[face_idx]["face"]
            face_attr_val = self.extract_attributes_from_face(face.topods_shape())
            if len_of_face_attr != len(face_attr_val):
                return None, "FACE_ATTRIBUTES_DIMENSION_MISMATCH"
            graph_face_attr.append(face_attr_val)
            
            if self.use_uv and self.num_srf_u and self.num_srf_v:
                uv_grid_data, uv_params_data = self.extract_face_point_grid(face) 
                
                if uv_grid_data is not None:
                    graph_face_grid.append(uv_grid_data.tolist())
                else:
                    return None, "UV_GRID_GENERATION_FAILED"

                if uv_params_data is not None:
                    graph_face_uv_params_list.append(uv_params_data.tolist())
                else:
                    return None, "UV_PARAMS_GENERATION_FAILED"
            elif self.use_uv:
                return None, "UV_CONFIG_INVALID"
            
            bbox = Bnd_Box()
            brepbndlib_Add(face.topods_shape(), bbox)

            if bbox.IsVoid():
                return None, "FACE_BOUNDING_BOX_VOID"

            xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()
            min_coords = np.array([xmin, ymin, zmin])
            max_coords = np.array([xmax, ymax, zmax])

            center = (min_coords + max_coords) / 2.0
            extent = (max_coords - min_coords) / 2.0
            extent = np.maximum(extent, 0.0)

            aabb_params = np.concatenate((center, extent))
            graph_face_aabb.append(aabb_params.tolist())

        graph_edge_attr = []
        graph_edge_grid = []
        for edge_idx in graph_nx.edges:
            edge = graph_nx.edges[edge_idx]["edge"]
            if not edge.has_curve():
                continue
            edge_shape = edge.topods_shape()
            edge_attr_val = self.extract_attributes_from_edge(edge_shape)
            if len(self.attribute_schema["edge_attributes"]) != len(edge_attr_val):
                return None, "EDGE_ATTRIBUTES_DIMENSION_MISMATCH"
            graph_edge_attr.append(edge_attr_val)
            if self.use_uv and self.num_crv_u:
                u_grid = self.extract_edge_point_grid(edge_shape)
                if u_grid.shape[0] != 12:
                    return None, "EDGE_GRID_DIMENSION_MISMATCH"
                graph_edge_grid.append(u_grid.tolist())

        def _clean_feature_list(data, max_abs_value=1e10):
            cleaned_data = []
            for row in data:
                row_np = np.array(row, dtype=np.float64)
                has_non_finite = not np.all(np.isfinite(row_np))
                has_extreme = np.any(np.abs(row_np) > max_abs_value)

                if has_non_finite or has_extreme:
                    return None

                cleaned_data.append(row_np.tolist())
            return cleaned_data
        
        cleaned_face_attr = _clean_feature_list(graph_face_attr)
        if cleaned_face_attr is None:
            return None, "FACE_ATTRIBUTES_INVALID"
        graph_face_attr = cleaned_face_attr

        cleaned_edge_attr = _clean_feature_list(graph_edge_attr)
        if cleaned_edge_attr is None:
            return None, "EDGE_ATTRIBUTES_INVALID"
        graph_edge_attr = cleaned_edge_attr

        cleaned_face_aabb = _clean_feature_list(graph_face_aabb)
        if cleaned_face_aabb is None:
            return None, "FACE_AABB_INVALID"
        graph_face_aabb = cleaned_face_aabb

        validation_result = self._validate_extracted_features(
            graph_face_attr, graph_edge_attr, graph_face_aabb,
            graph_face_grid, graph_edge_grid, len(graph_nx.nodes), len(graph_nx.edges)
        )

        if not validation_result['valid']:
            return None, f"FEATURE_VALIDATION_FAILED: {validation_result['reason']}"

        edges = list(graph_nx.edges)
        src = [e[0] for e in edges]
        dst = [e[1] for e in edges]
        graph_structure = {
            'edges': (src, dst),
            'num_nodes': len(graph_nx.nodes)
        }

        output_dict = {
            'graph_structure': graph_structure,
            'graph_face_attr': graph_face_attr,
            'graph_face_grid': graph_face_grid,
            'graph_face_aabb': graph_face_aabb,
            'graph_edge_attr': graph_edge_attr,
            'graph_edge_grid': graph_edge_grid,
        }

        if self.use_uv:
            if len(graph_face_uv_params_list) == len(graph_nx.nodes):
                output_dict['graph_face_uv_params'] = graph_face_uv_params_list
        
        return output_dict, "SUCCESS"

    def _validate_extracted_features(self, graph_face_attr, graph_edge_attr, graph_face_aabb,
                                   graph_face_grid, graph_edge_grid, num_nodes, num_edges):
        """Validate extracted feature lists before writing AAG data."""
        if not graph_face_attr or len(graph_face_attr) != num_nodes:
            return {'valid': False, 'reason': f'Face attributes missing or count mismatch: expected {num_nodes}, got {len(graph_face_attr) if graph_face_attr else 0}'}

        if not graph_edge_attr or len(graph_edge_attr) != num_edges:
            return {'valid': False, 'reason': f'Edge attributes missing or count mismatch: expected {num_edges}, got {len(graph_edge_attr) if graph_edge_attr else 0}'}

        if graph_edge_attr:
            edge_attr_dims = [len(attr) for attr in graph_edge_attr]
            if len(set(edge_attr_dims)) > 1:
                return {'valid': False, 'reason': f'Inconsistent edge attribute dimensions: {set(edge_attr_dims)}'}

            edge_attr_np = np.array(graph_edge_attr)
            if edge_attr_np.size == 0:
                return {'valid': False, 'reason': 'Edge attributes are empty'}

        if not graph_face_grid or len(graph_face_grid) != num_nodes:
            return {'valid': False, 'reason': f'Face grid missing or count mismatch: expected {num_nodes}, got {len(graph_face_grid) if graph_face_grid else 0}'}

        if not graph_face_aabb or len(graph_face_aabb) != num_nodes:
            return {'valid': False, 'reason': f'Face AABB missing or count mismatch: expected {num_nodes}, got {len(graph_face_aabb) if graph_face_aabb else 0}'}

        if not graph_edge_grid or len(graph_edge_grid) != num_edges:
            return {'valid': False, 'reason': f'Edge grid missing or count mismatch: expected {num_edges}, got {len(graph_edge_grid) if graph_edge_grid else 0}'}

        if graph_face_attr:
            face_attr_dim = len(graph_face_attr[0]) if graph_face_attr[0] else 0
            if face_attr_dim == 0:
                return {'valid': False, 'reason': 'Face attributes have zero dimension'}

        if graph_edge_attr:
            edge_attr_dim = len(graph_edge_attr[0]) if graph_edge_attr[0] else 0
            if edge_attr_dim == 0:
                return {'valid': False, 'reason': 'Edge attributes have zero dimension'}

        return {'valid': True, 'reason': 'All features are valid'}


    def load_body_from_step(self):
        """
        Load the body from the step file.  
        We expect only one body in each file
        """
        step_filename_str = str(self.step_file)
        reader = STEPControl_Reader()
        reader.ReadFile(step_filename_str)
        reader.TransferRoots()
        shape = reader.OneShape()
        return shape


    @staticmethod
    def _surface_type(face):
        return BRepAdaptor_Surface(face).GetType()

    @staticmethod
    def _curve_type(edge):
        return BRepAdaptor_Curve(edge).GetType()

    @staticmethod
    def _face_area(face):
        properties = GProp_GProps()
        brepgprop_SurfaceProperties(face, properties)
        return properties.Mass()

    @staticmethod
    def _face_centroid(face):
        properties = GProp_GProps()
        brepgprop_SurfaceProperties(face, properties)
        return properties.CentreOfMass().Coord()

    @staticmethod
    def _rational_nurbs_face(face):
        surf = BRepAdaptor_Surface(face)
        if surf.GetType() == GeomAbs_BSplineSurface:
            spline = surf.BSpline()
        elif surf.GetType() == GeomAbs_BezierSurface:
            spline = surf.Bezier()
        else:
            spline = None
        return 1.0 if spline is not None and (spline.IsURational() or spline.IsVRational()) else 0.0

    def extract_attributes_from_face(self, face) -> list:
        surf_type = self._surface_type(face)
        face_attributes = []
        for attribute in self.attribute_schema["face_attributes"]:
            if attribute == "Plane":
                face_attributes.append(float(surf_type == GeomAbs_Plane))
            elif attribute == "Cylinder":
                face_attributes.append(float(surf_type == GeomAbs_Cylinder))
            elif attribute == "Cone":
                face_attributes.append(float(surf_type == GeomAbs_Cone))
            elif attribute == "SphereFaceAttribute":
                face_attributes.append(float(surf_type == GeomAbs_Sphere))
            elif attribute == "TorusFaceAttribute":
                face_attributes.append(float(surf_type == GeomAbs_Torus))
            elif attribute == "FaceAreaAttribute":
                face_attributes.append(self._face_area(face))
            elif attribute == "RationalNurbsFaceAttribute":
                face_attributes.append(self._rational_nurbs_face(face))
            elif attribute == "FaceCentroidAttribute":
                face_attributes.extend(self._face_centroid(face))
            else:
                raise ValueError(f"Unknown face attribute: {attribute}")
        return face_attributes

    @staticmethod
    def _edge_length(edge):
        properties = GProp_GProps()
        brepgprop_LinearProperties(edge, properties)
        return properties.Mass()

    @staticmethod
    def _edge_curve_name(edge):
        return Edge(edge).curve_type()

    @staticmethod
    def _edge_convexity(edge, faces):
        edge_data = EdgeDataExtractor(Edge(edge), faces, use_arclength_params=False)
        if not edge_data.good:
            return 0.0
        return edge_data.edge_convexity(0.0872664626)

    @staticmethod
    def _convexity_attribute(convexity, attribute):
        if attribute == "Convex edge":
            return convexity == EdgeConvexity.CONVEX
        if attribute == "Concave edge":
            return convexity == EdgeConvexity.CONCAVE
        if attribute == "Smooth":
            return convexity == EdgeConvexity.SMOOTH
        raise ValueError(f"Unknown convexity attribute: {attribute}")

    def extract_attributes_from_edge(self, edge) -> list:
        top_exp = TopologyUtils.TopologyExplorer(self.body, ignore_orientation=True)
        faces_of_edge = [Face(f) for f in top_exp.faces_from_edge(edge)]
        attribute_list = self.attribute_schema["edge_attributes"]

        convexity = None
        if any(attribute in attribute_list for attribute in ("Concave edge", "Convex edge", "Smooth")):
            convexity = self._edge_convexity(edge, faces_of_edge)

        curve_type = self._curve_type(edge)
        edge_attributes = []
        for attribute in attribute_list:
            if attribute in ("Concave edge", "Convex edge", "Smooth"):
                edge_attributes.append(self._convexity_attribute(convexity, attribute))
            elif attribute == "EdgeLengthAttribute":
                edge_attributes.append(self._edge_length(edge))
            elif attribute == "CircularEdgeAttribute":
                edge_attributes.append(float(curve_type == GeomAbs_Circle))
            elif attribute == "ClosedEdgeAttribute":
                edge_attributes.append(float(BRep_Tool().IsClosed(edge)))
            elif attribute == "EllipticalEdgeAttribute":
                edge_attributes.append(float(curve_type == GeomAbs_Ellipse))
            elif attribute == "HelicalEdgeAttribute":
                raise NotImplementedError("HelicalEdgeAttribute is not implemented for the OCC pipeline")
            elif attribute == "IntcurveEdgeAttribute":
                raise NotImplementedError("IntcurveEdgeAttribute is not implemented for the OCC pipeline")
            elif attribute == "StraightEdgeAttribute":
                edge_attributes.append(float(curve_type == GeomAbs_Line))
            elif attribute == "HyperbolicEdgeAttribute":
                edge_attributes.append(float(self._edge_curve_name(edge) == "hyperbola"))
            elif attribute == "ParabolicEdgeAttribute":
                edge_attributes.append(float(self._edge_curve_name(edge) == "parabola"))
            elif attribute == "BezierEdgeAttribute":
                edge_attributes.append(float(self._edge_curve_name(edge) == "bezier"))
            elif attribute == "NonRationalBSplineEdgeAttribute":
                occwl_edge = Edge(edge)
                edge_attributes.append(float(occwl_edge.curve_type() == "bspline" and not occwl_edge.rational()))
            elif attribute == "RationalBSplineEdgeAttribute":
                occwl_edge = Edge(edge)
                edge_attributes.append(float(occwl_edge.curve_type() == "bspline" and occwl_edge.rational()))
            elif attribute == "OffsetEdgeAttribute":
                edge_attributes.append(float(self._edge_curve_name(edge) == "offset"))
            else:
                raise ValueError(f"Unknown edge attribute: {attribute}")
        return edge_attributes


    def extract_face_point_grid(self, face) -> tuple[np.ndarray | None, np.ndarray | None]:
        uv_params_for_grid = None
        points = uvgrid(face, self.num_srf_u, self.num_srf_v, method="point")
        normals = uvgrid(face, self.num_srf_u, self.num_srf_v, method="normal")
        mask_raw = uvgrid(face, self.num_srf_u, self.num_srf_v, method="inside")

        if points is None or normals is None or mask_raw is None:
            return None, None
        
        if mask_raw.ndim != 2:
            if mask_raw.ndim == 3 and 1 in mask_raw.shape:
                mask_raw = np.squeeze(mask_raw)
            
                if mask_raw.ndim != 2:
                    return None, None
        
        points_ch = points.transpose(2, 0, 1) 
        normals_ch = normals.transpose(2, 0, 1) 
        mask_ch = mask_raw[np.newaxis, :, :]
        
        uv_data = np.concatenate((points_ch, normals_ch, mask_ch), axis=0)

        u_coords = np.linspace(0.0, 1.0, self.num_srf_u, dtype=np.float32)
        v_coords = np.linspace(0.0, 1.0, self.num_srf_v, dtype=np.float32)
        u_mesh, v_mesh = np.meshgrid(u_coords, v_coords, indexing='ij') 
        uv_params_for_grid = np.stack((u_mesh, v_mesh), axis=0) # Shape [2, num_srf_u, num_srf_v]
        
        return uv_data, uv_params_for_grid


    def extract_edge_point_grid(self, edge) -> np.array:
        """
        Extract a edge grid (aligned with the coedge direction).

        The edge grids will be of size

            [ 12 x num_u ]

        The values are

            - x, y, z    (coordinates of the points)
            - tx, ty, tz (tangent of the curve, oriented to match the coedge)
            - Lx, Ly, Lz (Normal for the left face)
            - Rx, Ry, Rz (Normal for the right face)
        """

        top_exp = TopologyUtils.TopologyExplorer(self.body, ignore_orientation=True)
        faces_of_edge = [Face(f) for f in top_exp.faces_from_edge(edge)]

        edge_data = EdgeDataExtractor(Edge(edge), faces_of_edge,
            num_samples=self.num_crv_u, use_arclength_params=True)
        if not edge_data.good:
            raise ValueError(f"Edge data extraction failed for edge. This indicates problematic geometry.")

        single_grid = np.concatenate(
            [
                edge_data.points, 
                edge_data.tangents, 
                edge_data.left_normals,
                edge_data.right_normals
            ],
            axis = 1
        )
        return np.transpose(single_grid, (1, 0))



def load_json(pathname):
    with open(pathname, "r") as fp:
        return json.load(fp)


def save_json_data(pathname, data):
    """Write JSON data to disk."""
    with open(pathname, 'w', encoding='utf8') as fp:
        json.dump(data, fp, indent=4, ensure_ascii=False, sort_keys=False)


def _validate_aag_features_for_dgl(aag_data, num_nodes, num_edges):
    """Validate AAG data before converting it to DGL."""
    required_keys = ['graph_face_attr', 'graph_edge_attr', 'graph_face_grid', 'graph_face_aabb']
    for key in required_keys:
        if key not in aag_data:
            return {'valid': False, 'reason': f'Missing required key: {key}'}

    face_attr = aag_data.get('graph_face_attr', [])
    if not face_attr or len(face_attr) != num_nodes:
        return {'valid': False, 'reason': f'Face attributes count mismatch: expected {num_nodes}, got {len(face_attr)}'}

    edge_attr = aag_data.get('graph_edge_attr', [])
    if not edge_attr or len(edge_attr) != num_edges:
        return {'valid': False, 'reason': f'Edge attributes count mismatch: expected {num_edges}, got {len(edge_attr)}'}

    if edge_attr:
        edge_attr_dims = [len(attr) for attr in edge_attr if attr]
        if not edge_attr_dims:
            return {'valid': False, 'reason': 'All edge attributes are empty'}
        if len(set(edge_attr_dims)) > 1:
            return {'valid': False, 'reason': f'Inconsistent edge attribute dimensions: {set(edge_attr_dims)}'}

    face_grid = aag_data.get('graph_face_grid', [])
    if not face_grid or len(face_grid) != num_nodes:
        return {'valid': False, 'reason': f'Face grid count mismatch: expected {num_nodes}, got {len(face_grid)}'}

    face_aabb = aag_data.get('graph_face_aabb', [])
    if not face_aabb or len(face_aabb) != num_nodes:
        return {'valid': False, 'reason': f'Face AABB count mismatch: expected {num_nodes}, got {len(face_aabb)}'}

    if face_attr and face_attr[0]:
        face_attr_dim = len(face_attr[0])
        if face_attr_dim == 0:
            return {'valid': False, 'reason': 'Face attributes have zero dimension'}

    if edge_attr and edge_attr[0]:
        edge_attr_dim = len(edge_attr[0])
        if edge_attr_dim == 0:
            return {'valid': False, 'reason': 'Edge attributes have zero dimension'}

    return {'valid': True, 'reason': 'All features are valid for DGL conversion'}


def aag_to_dgl(aag_data, attr_stat, normalize_features=True):
    """Convert one AAG dictionary to a DGL graph."""

    if 'graph_structure' not in aag_data:
        if 'graph' in aag_data:
            aag_data['graph_structure'] = aag_data.pop('graph')
        else:
            return None, None

    src, dst = aag_data['graph_structure']['edges']
    num_nodes = aag_data['graph_structure']['num_nodes']
    num_edges = len(src)

    validation_result = _validate_aag_features_for_dgl(aag_data, num_nodes, num_edges)
    if not validation_result['valid']:
        return None, None

    g = dgl.graph((src, dst), num_nodes=num_nodes)
    
    face_attr = np.array(aag_data['graph_face_attr'], dtype=np.float64)

    if not np.all(np.isfinite(face_attr)):
        return None, None

    if np.any(np.abs(face_attr) > 1e10):
        return None, None

    if normalize_features and attr_stat is not None:
        mean_face = np.array(attr_stat.get('mean_face_attr', [0]), dtype=np.float64)
        std_face = np.array(attr_stat.get('std_face_attr', [1]), dtype=np.float64)
        if mean_face.shape != face_attr.shape[1:] or std_face.shape != face_attr.shape[1:]:
            return None, None
        std_face = np.maximum(std_face, 1e-6)
        face_attr = (face_attr - mean_face) / std_face

    face_attr = face_attr.astype(np.float32)
    if not np.all(np.isfinite(face_attr)):
        return None, None
    
    node_feat = torch.tensor(face_attr, dtype=torch.float32)
    
    g.ndata['feat'] = node_feat
    
    if 'graph_edge_attr' in aag_data and len(aag_data['graph_edge_attr']) > 0:
        edge_attr = np.array(aag_data['graph_edge_attr'], dtype=np.float64)

        if not np.all(np.isfinite(edge_attr)):
            return None, None

        if np.any(np.abs(edge_attr) > 1e10):
            return None, None

        if normalize_features and attr_stat is not None:
            mean_edge = np.array(attr_stat.get('mean_edge_attr', [0]), dtype=np.float64)
            std_edge = np.array(attr_stat.get('std_edge_attr', [1]), dtype=np.float64)
            if mean_edge.shape != edge_attr.shape[1:] or std_edge.shape != edge_attr.shape[1:]:
                return None, None
            std_edge = np.maximum(std_edge, 1e-6)
            edge_attr = (edge_attr - mean_edge) / std_edge

        edge_attr = edge_attr.astype(np.float32)
        if not np.all(np.isfinite(edge_attr)):
            return None, None

        g.edata['feat'] = torch.tensor(edge_attr, dtype=torch.float32)
    
    if 'graph_face_grid' in aag_data and len(aag_data['graph_face_grid']) > 0:
        face_grid = aag_data['graph_face_grid']
        if len(face_grid) == num_nodes:
            face_grid_np = np.array(face_grid, dtype=np.float64)

            if not np.all(np.isfinite(face_grid_np)):
                return None, None

            if np.any(np.abs(face_grid_np) > 1e10):
                return None, None

            face_grid_np = face_grid_np.astype(np.float32)
            g.ndata['grid'] = torch.tensor(face_grid_np, dtype=torch.float32)
        else:
            return None, None
    
    if 'graph_face_aabb' in aag_data and len(aag_data['graph_face_aabb']) > 0:
        face_aabb_params_np = np.array(aag_data['graph_face_aabb'], dtype=np.float64)

        if not np.all(np.isfinite(face_aabb_params_np)):
            return None, None

        if np.any(np.abs(face_aabb_params_np) > 1e10):
            return None, None

        face_aabb_params_np = face_aabb_params_np.astype(np.float32)
        
        g.ndata['aabb_params_raw'] = torch.tensor(face_aabb_params_np.copy(), dtype=torch.float32)

        face_aabb_params_for_norm = face_aabb_params_np 
        if normalize_features and attr_stat is not None:
            if 'mean_face_aabb' not in attr_stat or 'std_face_aabb' not in attr_stat:
                return None, None

            mean_aabb = np.array(attr_stat['mean_face_aabb'], dtype=np.float32)
            std_aabb = np.array(attr_stat['std_face_aabb'], dtype=np.float32)
            expected_shape = face_aabb_params_for_norm.shape[1:]
            if mean_aabb.shape != expected_shape or std_aabb.shape != expected_shape:
                return None, None

            std_aabb = np.maximum(std_aabb, 1e-6)

            if not np.all(np.isfinite(face_aabb_params_for_norm)):
                return None, None

            face_aabb_params_for_norm = (face_aabb_params_for_norm - mean_aabb) / std_aabb

        g.ndata['aabb_params_norm'] = torch.tensor(face_aabb_params_for_norm, dtype=torch.float32)

    if 'grid' in g.ndata and 'aabb_params_raw' in g.ndata:
        original_grid = g.ndata['grid']
        if original_grid.ndim == 4 and original_grid.shape[1] >= 3:
            grid_coords_global = original_grid[:, :3, :, :] # [N, 3, H, W]

            raw_aabb = g.ndata['aabb_params_raw']
            face_centers_raw = raw_aabb[:, :3].unsqueeze(-1).unsqueeze(-1) # [N, 3, 1, 1]
            face_extents_raw = raw_aabb[:, 3:].unsqueeze(-1).unsqueeze(-1) # [N, 3, 1, 1]

            extent_half = face_extents_raw / 2.0

            min_extent_for_division = 1e-12 
            extent_half_safe = torch.maximum(extent_half, torch.tensor(min_extent_for_division, device=extent_half.device))

            grid_coords_local_norm = (grid_coords_global - face_centers_raw) / extent_half_safe

            max_abs_coord = torch.max(torch.abs(grid_coords_local_norm))
            if max_abs_coord > 10.0:  
                return None, None

            if not torch.all(torch.isfinite(grid_coords_local_norm)):
                return None, None

            grid_local_norm_full = original_grid.clone()
            grid_local_norm_full[:, :3, :, :] = grid_coords_local_norm
            g.ndata['grid_local_norm'] = grid_local_norm_full
        else:
            return None, None
    elif 'grid' in g.ndata and 'aabb_params_raw' not in g.ndata:
        return None, None

    if 'graph_edge_grid' in aag_data and len(aag_data['graph_edge_grid']) > 0:
        g.edata['grid'] = torch.tensor(aag_data['graph_edge_grid'], dtype=torch.float32)
    
    g = dgl.remove_self_loop(g)
    g = dgl.add_self_loop(g)
    
    return g, g.ndata.get('feat')


def find_standardization_stream(json_file_paths_iterator):
    """Compute standardization parameters from AAG JSON files with online variance."""

    face_agg = (0, np.array([0.0]), np.array([0.0]))
    edge_agg = (0, np.array([0.0]), np.array([0.0]))
    face_aabb_agg = (0, np.array([0.0]), np.array([0.0]))
    first_file = True

    def update_stats(existing_aggregate, new_values_list, max_abs_value=1e10):

        new_values = np.array(new_values_list, dtype=np.float64)

        if new_values.ndim == 0 or new_values.size == 0:
            return existing_aggregate
        if new_values.ndim == 1:
            new_values = new_values.reshape(1, -1)

        finite_mask = np.all(np.isfinite(new_values), axis=1)
        extreme_mask = np.all(np.abs(new_values) <= max_abs_value, axis=1)
        valid_mask = finite_mask & extreme_mask

        if not np.all(valid_mask):
            new_values = new_values[valid_mask]
            if new_values.shape[0] == 0:
                return existing_aggregate

        count, mean, M2 = existing_aggregate
        
        if count == 0:
            count = new_values.shape[0]
            mean = np.mean(new_values, axis=0)
            M2 = np.sum((new_values - mean)**2, axis=0)
            return (count, mean.astype(np.float64), M2.astype(np.float64))

        new_count = new_values.shape[0]
        total_count = count + new_count
        
        mean = mean.astype(np.float64)
        M2 = M2.astype(np.float64)

        delta = new_values - mean
        mean += np.sum(delta / total_count, axis=0)
        delta2 = new_values - mean
        M2 += np.sum(delta * delta2, axis=0)
        
        return (total_count, mean, M2)

    for file_path in json_file_paths_iterator:
        with open(file_path, 'r') as f:
            data = json.load(f)

        face_attr = data.get('graph_face_attr')
        edge_attr = data.get('graph_edge_attr')
        face_aabb = data.get('graph_face_aabb')

        if first_file:
            if face_attr is not None and len(face_attr) > 0:
                d_face = len(face_attr[0])
                face_agg = (0, np.zeros(d_face, dtype=np.float64), np.zeros(d_face, dtype=np.float64))
            if edge_attr is not None and len(edge_attr) > 0:
                d_edge = len(edge_attr[0])
                edge_agg = (0, np.zeros(d_edge, dtype=np.float64), np.zeros(d_edge, dtype=np.float64))
            if face_aabb is not None and len(face_aabb) > 0:
                d_aabb = len(face_aabb[0])
                face_aabb_agg = (0, np.zeros(d_aabb, dtype=np.float64), np.zeros(d_aabb, dtype=np.float64))
            first_file = False

        if face_attr:
            face_agg = update_stats(face_agg, face_attr, max_abs_value=1e10)
        if edge_attr:
            edge_agg = update_stats(edge_agg, edge_attr, max_abs_value=1e10)
        if face_aabb:
            face_aabb_agg = update_stats(face_aabb_agg, face_aabb, max_abs_value=1e10)

    def finalize_stats(aggregate, max_reasonable_value=1000.0):
        count, mean, M2 = aggregate
        if count < 2:
            var = np.zeros_like(mean)
        else:
            var = M2 / count

        mean = np.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0)
        var = np.nan_to_num(var, nan=0.0, posinf=0.0, neginf=0.0)

        mean = np.clip(mean, -max_reasonable_value, max_reasonable_value)
        var = np.clip(var, 0.0, max_reasonable_value**2)

        std = np.sqrt(var)
        std = np.maximum(std, 1e-6)

        std = np.where(std > max_reasonable_value, 1.0, std)

        return mean.tolist(), std.tolist()

    if face_agg[0] == 0:
        raise ValueError("No valid face attribute data found in any processed files.")
    if edge_agg[0] == 0:
        raise ValueError("No valid edge attribute data found in any processed files.")
    if face_aabb_agg[0] == 0:
        raise ValueError("No valid face AABB data found in any processed files.")

    mean_face, std_face = finalize_stats(face_agg)
    mean_edge, std_edge = finalize_stats(edge_agg)
    mean_aabb, std_aabb = finalize_stats(face_aabb_agg)

    return {
        'mean_face_attr': mean_face,
        'std_face_attr': std_face,
        'mean_edge_attr': mean_edge,
        'std_edge_attr': std_edge,
        'mean_face_aabb': mean_aabb,
        'std_face_aabb': std_aabb
    }
