import networkx as nx
import os
try:
    from osgeo import ogr
except ImportError:
    ogr = None

def read_shp(path):
    """
    Generates a graph from a shapefile or directory of shapefiles.
    Replica of networkx.read_shp (pre-2.6) behavior.
    """
    if ogr is None:
        raise ImportError("osgeo.ogr is required for read_shp")
        
    net = nx.DiGraph()
    
    def get_args(f):
        return [f.GetField(i) for i in range(f.GetFieldCount())]
    
    def read_layer(layer):
        layer_defn = layer.GetLayerDefn()
        fields = [layer_defn.GetFieldDefn(i).GetName() for i in range(layer_defn.GetFieldCount())]
        
        for f in layer:
            geom = f.GetGeometryRef()
            if not geom: continue
            
            # Points -> Nodes
            if geom.GetGeometryType() in [ogr.wkbPoint, ogr.wkbPoint25D]:
                attributes = dict(zip(fields, get_args(f)))
                attributes['ShpName'] = layer.GetName()
                net.add_node((geom.GetX(), geom.GetY()), **attributes)
                
            # Lines -> Edges
            elif geom.GetGeometryType() in [ogr.wkbLineString, ogr.wkbLineString25D]:
                attributes = dict(zip(fields, get_args(f)))
                attributes['ShpName'] = layer.GetName()
                attributes['Wkb'] = geom.ExportToWkb()
                attributes['Wkt'] = geom.ExportToWkt()
                attributes['Json'] = geom.ExportToJson()
                
                # Add edge
                p_first = geom.GetPoint(0)
                p_last = geom.GetPoint(geom.GetPointCount() - 1)
                net.add_edge((p_first[0], p_first[1]), (p_last[0], p_last[1]), **attributes)

    if os.path.isdir(path):
        for root, dirs, files in os.walk(path):
            for name in files:
                if name.endswith('.shp'):
                    ds = ogr.Open(os.path.join(root, name))
                    if ds:
                        for i in range(ds.GetLayerCount()):
                            read_layer(ds.GetLayer(i))
    else:
        ds = ogr.Open(path)
        if ds:
            for i in range(ds.GetLayerCount()):
                read_layer(ds.GetLayer(i))
                
    return net

def write_shp(G, outdir):
    """
    Writes a graph to shapefiles (nodes.shp and edges.shp).
    Replica of networkx.write_shp (pre-2.6) behavior.
    """
    if ogr is None:
        raise ImportError("osgeo.ogr is required for write_shp")
        
    os.makedirs(outdir, exist_ok=True)
    driver = ogr.GetDriverByName("ESRI Shapefile")

    def get_field_type(val):
        if isinstance(val, int): return ogr.OFTInteger
        if isinstance(val, float): return ogr.OFTReal
        return ogr.OFTString

    # --- Nodes ---
    nodes_path = os.path.join(outdir, "nodes.shp")
    if os.path.exists(nodes_path):
        driver.DeleteDataSource(nodes_path)
    
    nodes_ds = driver.CreateDataSource(nodes_path)
    nodes_layer = nodes_ds.CreateLayer("nodes", geom_type=ogr.wkbPoint)
    
    # Infer node fields
    node_fields = {}
    for n, data in G.nodes(data=True):
        for k, v in data.items():
            if k not in ['ShpName', 'Wkb', 'Wkt', 'Json']:
                target_type = get_field_type(v)
                if k not in node_fields:
                    node_fields[k] = target_type
                else:
                    # Upgrade: Int -> Real -> String
                    current = node_fields[k]
                    if target_type == ogr.OFTString:
                        node_fields[k] = ogr.OFTString
                    elif target_type == ogr.OFTReal and current == ogr.OFTInteger:
                        node_fields[k] = ogr.OFTReal
                    
    for f, ftype in node_fields.items():
        nodes_layer.CreateField(ogr.FieldDefn(str(f), ftype))

    node_defn = nodes_layer.GetLayerDefn()

    for n, data in G.nodes(data=True):
        feat = ogr.Feature(node_defn)
        feat.SetGeometry(ogr.CreateGeometryFromWkt(f"POINT ({n[0]} {n[1]})"))
        for k, ftype in node_fields.items():
            if k in data:
                 feat.SetField(str(k), data[k])
        nodes_layer.CreateFeature(feat)
        feat = None
    
    nodes_ds = None

    # --- Edges ---
    edges_path = os.path.join(outdir, "edges.shp")
    if os.path.exists(edges_path):
        driver.DeleteDataSource(edges_path)
        
    edges_ds = driver.CreateDataSource(edges_path)
    edges_layer = edges_ds.CreateLayer("edges", geom_type=ogr.wkbLineString)
    
    edge_fields = {}
    for u, v, data in G.edges(data=True):
        for k, v in data.items():
            if k not in ['ShpName', 'Wkb', 'Wkt', 'Json', 'coords']:
                target_type = get_field_type(v)
                if k not in edge_fields:
                    edge_fields[k] = target_type
                else:
                    current = edge_fields[k]
                    if target_type == ogr.OFTString:
                        edge_fields[k] = ogr.OFTString
                    elif target_type == ogr.OFTReal and current == ogr.OFTInteger:
                        edge_fields[k] = ogr.OFTReal
                    
    for f, ftype in edge_fields.items():
        edges_layer.CreateField(ogr.FieldDefn(str(f), ftype))

    edge_defn = edges_layer.GetLayerDefn()

    for u, v, data in G.edges(data=True):
        feat = ogr.Feature(edge_defn)
        
        # Geometry
        if 'Wkb' in data:
            try:
                geom = ogr.CreateGeometryFromWkb(data['Wkb'])
            except:
                geom = None
        elif 'Wkt' in data:
            geom = ogr.CreateGeometryFromWkt(data['Wkt'])
        elif 'Json' in data:
            geom = ogr.CreateGeometryFromJson(data['Json'])
        else:
             geom = None
             
        if not geom:
             geom = ogr.Geometry(ogr.wkbLineString)
             geom.AddPoint(float(u[0]), float(u[1]))
             geom.AddPoint(float(v[0]), float(v[1]))
             
        feat.SetGeometry(geom)
        
        for k, ftype in edge_fields.items():
            if k in data:
                feat.SetField(str(k), data[k])
        edges_layer.CreateFeature(feat)
        feat = None
        
    edges_ds = None
