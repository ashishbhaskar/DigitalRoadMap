import networkx as nx
try:
    from rtree import Rtree as _Rtree
except Exception:
    _Rtree = None
# Optional GDAL/OGR import; fall back to Shapely/JSON when unavailable
try:
    from osgeo import ogr as _ogr
except Exception:
    _ogr = None
try:
    from shapely import wkb as _shapely_wkb
    from shapely.geometry import LineString as _ShapelyLineString
except Exception:
    _shapely_wkb = None
    _ShapelyLineString = None
from .spatial_func import SPoint, distance
from .mbr import MBR
import copy
import os
import json
import warnings
from topology_construction.write_shp import read_shp, write_shp


# Lightweight fallback spatial index if rtree is unavailable
class _ListSpatialIndex:
    def __init__(self):
        self._boxes = {}

    def insert(self, eid, bbox):
        # bbox: (minx, miny, maxx, maxy)
        self._boxes[eid] = bbox

    def delete(self, eid, bbox=None):
        # bbox unused; keep signature compatibility with rtree
        self._boxes.pop(eid, None)

    def intersection(self, bbox):
        minx, miny, maxx, maxy = bbox
        res = []
        for eid, (a, b, c, d) in self._boxes.items():
            # overlap if not separated along x or y
            if not (c < minx or a > maxx or d < miny or b > maxy):
                res.append(eid)
        return res


_warned_index_fallback = False


def _make_spatial_index():
    global _warned_index_fallback
    if _Rtree is not None:
        return _Rtree()
    else:
        if not _warned_index_fallback:
            warnings.warn(
                "rtree not available; using a simple list-based spatial index. Performance may degrade.",
                RuntimeWarning,
            )
            _warned_index_fallback = True
        return _ListSpatialIndex()


class UndirRoadNetwork(nx.Graph):
    def __init__(self, g, edge_spatial_idx, edge_idx):
        super(UndirRoadNetwork, self).__init__(g)
        # entry: eid
        self.edge_spatial_idx = edge_spatial_idx
        # eid -> edge key (start_coord, end_coord)
        self.edge_idx = edge_idx

    def to_directed(self, as_view=False):
        """
        new edge will have new eid, and each original edge will have two edge with reversed coords
        :return:
        """
        assert as_view is False, "as_view is not supported"
        avail_eid = max([eid for u, v, eid in self.edges.data(data='eid')]) + 1
        g = nx.DiGraph()
        edge_spatial_idx = _make_spatial_index()
        edge_idx = {}
        # add nodes
        for n, data in self.nodes(data=True):
            new_data = copy.deepcopy(data)
            g.add_node(n, **new_data)
        # add edges
        for u, v, data in self.edges(data=True):
            mbr = MBR.cal_mbr(data['coords'])
            # add forward edge
            forward_data = copy.deepcopy(data)
            g.add_edge(u, v, **forward_data)
            edge_spatial_idx.insert(forward_data['eid'], (mbr.min_lng, mbr.min_lat, mbr.max_lng, mbr.max_lat))
            edge_idx[forward_data['eid']] = (u, v)
            # add backward edge
            backward_data = copy.deepcopy(data)
            backward_data['eid'] = avail_eid
            avail_eid += 1
            backward_data['coords'].reverse()
            g.add_edge(v, u, **backward_data)
            edge_spatial_idx.insert(backward_data['eid'], (mbr.min_lng, mbr.min_lat, mbr.max_lng, mbr.max_lat))
            edge_idx[backward_data['eid']] = (v, u)
        print('# of nodes:{}'.format(g.number_of_nodes()))
        print('# of edges:{}'.format(g.number_of_edges()))
        return RoadNetwork(g, edge_spatial_idx, edge_idx)

    def range_query(self, mbr):
        """
        spatial range query
        :param mbr: query mbr
        :return: qualified edge keys
        """
        eids = self.edge_spatial_idx.intersection((mbr.min_lng, mbr.min_lat, mbr.max_lng, mbr.max_lat))
        return [self.edge_idx[eid] for eid in eids]

    def remove_edge(self, u, v):
        edge_data = self[u][v]
        coords = edge_data['coords']
        mbr = MBR.cal_mbr(coords)
        # delete self.edge_idx[eifrom edge index
        del self.edge_idx[edge_data['eid']]
        # delete from spatial index
        self.edge_spatial_idx.delete(edge_data['eid'], (mbr.min_lng, mbr.min_lat, mbr.max_lng, mbr.max_lat))
        # delete from graph
        super(UndirRoadNetwork, self).remove_edge(u, v)

    def add_edge(self, u_of_edge, v_of_edge, **attr):
        coords = attr['coords']
        mbr = MBR.cal_mbr(coords)
        attr['length'] = sum([distance(coords[i], coords[i + 1]) for i in range(len(coords) - 1)])
        # add edge to edge index
        self.edge_idx[attr['eid']] = (u_of_edge, v_of_edge)
        # add edge to spatial index
        self.edge_spatial_idx.insert(attr['eid'], (mbr.min_lng, mbr.min_lat, mbr.max_lng, mbr.max_lat))
        # add edge to graph
        super(UndirRoadNetwork, self).add_edge(u_of_edge, v_of_edge, **attr)


class RoadNetwork(nx.DiGraph):
    def __init__(self, g, edge_spatial_idx, edge_idx):
        super(RoadNetwork, self).__init__(g)
        # entry: eid
        self.edge_spatial_idx = edge_spatial_idx
        # eid -> edge key (start_coord, end_coord)
        self.edge_idx = edge_idx

    def range_query(self, mbr):
        """
        spatial range query
        :param mbr: query mbr
        :return: qualified edge keys
        """
        eids = self.edge_spatial_idx.intersection((mbr.min_lng, mbr.min_lat, mbr.max_lng, mbr.max_lat))
        return [self.edge_idx[eid] for eid in eids]

    def remove_edge(self, u, v):
        edge_data = self[u][v]
        coords = edge_data['coords']
        mbr = MBR.cal_mbr(coords)
        # delete self.edge_idx[eifrom edge index
        del self.edge_idx[edge_data['eid']]
        # delete from spatial index
        self.edge_spatial_idx.delete(edge_data['eid'], (mbr.min_lng, mbr.min_lat, mbr.max_lng, mbr.max_lat))
        # delete from graph
        super(RoadNetwork, self).remove_edge(u, v)

    def add_edge(self, u_of_edge, v_of_edge, **attr):
        coords = attr['coords']
        mbr = MBR.cal_mbr(coords)
        attr['length'] = sum([distance(coords[i], coords[i + 1]) for i in range(len(coords) - 1)])
        # add edge to edge index
        self.edge_idx[attr['eid']] = (u_of_edge, v_of_edge)
        # add edge to spatial index
        self.edge_spatial_idx.insert(attr['eid'], (mbr.min_lng, mbr.min_lat, mbr.max_lng, mbr.max_lat))
        # add edge to graph
        super(RoadNetwork, self).add_edge(u_of_edge, v_of_edge, **attr)


def load_rn_shp(path, is_directed=True):
    edge_spatial_idx = _make_spatial_index()
    edge_idx = {}
    # node uses coordinate as key
    # edge uses coordinate tuple as key
    g = None
    # Detect shapefile directory vs JSON fallback
    has_shp = False
    if os.path.isdir(path):
        try:
            has_shp = any(name.endswith('.shp') for name in os.listdir(path))
        except Exception:
            has_shp = False
    elif os.path.isfile(path) and path.endswith('.shp'):
        has_shp = True

    if has_shp and _ogr is not None:
        # Load from shapefile directory
        g = read_shp(path, simplify=True, strict=False)
        if not is_directed:
            g = g.to_undirected()
        # node attrs: nid, pt, ...
        for n, data in g.nodes(data=True):
            data['pt'] = SPoint(n[1], n[0])
            if 'ShpName' in data:
                del data['ShpName']
        # edge attrs: eid, length, coords, ...
        for u, v, data in g.edges(data=True):
            coords = []
            if 'Wkb' in data and data['Wkb'] is not None:
                if _ogr is not None:
                    geom_line = _ogr.CreateGeometryFromWkb(data['Wkb'])
                    for i in range(geom_line.GetPointCount()):
                        geom_pt = geom_line.GetPoint(i)
                        coords.append(SPoint(geom_pt[1], geom_pt[0]))
                    env = geom_line.GetEnvelope()
                    mbr_tuple = (env[0], env[2], env[1], env[3])
                elif _shapely_wkb is not None:
                    ls = _shapely_wkb.loads(data['Wkb'])
                    for x, y in ls.coords:
                        coords.append(SPoint(y, x))
                    minx, miny, maxx, maxy = ls.bounds
                    mbr_tuple = (minx, miny, maxx, maxy)
                else:
                    raise RuntimeError('Neither OGR nor Shapely available to parse WKB in shapefile.')
            elif 'coords' in data:
                # Rare case: coords stored directly
                coords = [SPoint(c.lat, c.lng) if isinstance(c, SPoint) else SPoint(c[1], c[0]) for c in data['coords']]
                mbr = MBR.cal_mbr(coords)
                mbr_tuple = (mbr.min_lng, mbr.min_lat, mbr.max_lng, mbr.max_lat)
            else:
                raise RuntimeError('Edge geometry missing (no Wkb/coords).')

            data['coords'] = coords
            data['length'] = sum([distance(coords[i], coords[i + 1]) for i in range(len(coords) - 1)])
            edge_spatial_idx.insert(data['eid'], mbr_tuple)
            edge_idx[data['eid']] = (u, v)
            # Clean up shapefile-specific attrs if present
            for k in ['ShpName', 'Json', 'Wkt', 'Wkb']:
                if k in data:
                    del data[k]
        print('# of nodes:{}'.format(g.number_of_nodes()))
        print('# of edges:{}'.format(g.number_of_edges()))
    else:
        # JSON fallback loader
        json_path = None
        if os.path.isdir(path):
            candidates = [f for f in os.listdir(path) if f.endswith('.json')]
            # Prefer well-known names
            preferred = ['extracted_rn.json', 'linked_rn.json', 'final_rn.json']
            for name in preferred:
                if name in candidates:
                    json_path = os.path.join(path, name)
                    break
            if json_path is None and candidates:
                json_path = os.path.join(path, candidates[0])
        elif os.path.isfile(path) and path.endswith('.json'):
            json_path = path

        if json_path is None:
            raise FileNotFoundError('No shapefiles or JSON network found at {}'.format(path))

        with open(json_path, 'r') as f:
            data = json.load(f)

        g = nx.DiGraph()
        # nodes: list of [lng, lat]
        for n in data.get('nodes', []):
            lng, lat = float(n[0]), float(n[1])
            g.add_node((lng, lat))
            g.nodes[(lng, lat)]['pt'] = SPoint(lat, lng)
        # edges: {u:[lng,lat], v:[lng,lat], eid, type, coords:[[lng,lat],...]}
        for e in data.get('edges', []):
            u = (float(e['u'][0]), float(e['u'][1]))
            v = (float(e['v'][0]), float(e['v'][1]))
            coords_list = e.get('coords', [])
            coords = [SPoint(float(c[1]), float(c[0])) for c in coords_list]
            g.add_edge(u, v, eid=e.get('eid'), type=e.get('type', 'pred'), coords=coords)
        # Build spatial index and edge_idx
        for u, v, d in g.edges(data=True):
            coords = d['coords']
            d['length'] = sum([distance(coords[i], coords[i + 1]) for i in range(len(coords) - 1)])
            mbr = MBR.cal_mbr(coords)
            edge_spatial_idx.insert(d['eid'], (mbr.min_lng, mbr.min_lat, mbr.max_lng, mbr.max_lat))
            edge_idx[d['eid']] = (u, v)

        print('# of nodes:{}'.format(g.number_of_nodes()))
        print('# of edges:{}'.format(g.number_of_edges()))

    if not is_directed:
        return UndirRoadNetwork(g, edge_spatial_idx, edge_idx)
    else:
        return RoadNetwork(g, edge_spatial_idx, edge_idx)


def store_rn_shp(rn, target_path):
    print('# of nodes:{}'.format(rn.number_of_nodes()))
    print('# of edges:{}'.format(rn.number_of_edges()))

    if _ogr is None:
        # JSON fallback writer (non-destructive to input graph)
        os.makedirs(target_path, exist_ok=True)
        base = os.path.basename(os.path.normpath(target_path)) or 'rn'
        out_path = os.path.join(target_path, f'{base}.json')
        def _pt_tuple_to_list(pt_tuple):
            return [float(pt_tuple[0]), float(pt_tuple[1])]
        def _coords_to_list(coords):
            return [[float(c.lng), float(c.lat)] for c in coords]
        data = {
            'nodes': [_pt_tuple_to_list(n) for n in rn.nodes()],
            'edges': [
                {
                    'u': _pt_tuple_to_list(u),
                    'v': _pt_tuple_to_list(v),
                    'eid': d.get('eid'),
                    'type': d.get('type'),
                    'coords': _coords_to_list(d.get('coords', []))
                }
                for u, v, d in rn.edges(data=True)
            ]
        }
        with open(out_path, 'w') as f:
            json.dump(data, f)
        print('GDAL not available: wrote JSON fallback to', out_path)
        return

    # Shapefile writer using OGR (mutates attributes like original implementation)
    for _, data in rn.nodes(data=True):
        if 'pt' in data:
            del data['pt']
    for _, _, data in rn.edges(data=True):
        geo_line = _ogr.Geometry(_ogr.wkbLineString)
        for coord in data['coords']:
            geo_line.AddPoint(coord.lng, coord.lat)
        data['Wkb'] = geo_line.ExportToWkb()
        if 'coords' in data:
            del data['coords']
        if 'length' in data:
            del data['length']
    if not rn.is_directed():
        rn = rn.to_directed()
    write_shp(rn, target_path)
