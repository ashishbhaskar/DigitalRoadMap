import geopandas as gpd
from shapely.geometry import Point, LineString, MultiLineString
import networkx as nx
import os

def write_shp(G, out_path):
    """
    Replacement for nx.write_shp(G, out_path).
    Saves the graph as two shapefiles: nodes.shp and edges.shp.
    """
    # Ensure output directory exists
    if not os.path.exists(out_path):
        os.makedirs(out_path)

    # --- 1. Process Nodes ---
    # Extract node data and create Point geometries
    # Assumes node keys are (x, y) tuples, common in spatial graphs.
    # If nodes are IDs with 'pos' attributes, adjust usage of data[key].
    node_data = []
    for node, data in G.nodes(data=True):
        # Create a dict for the row, initializing with attributes
        row = data.copy()
        
        # Create geometry. Handle case where node is (x, y) vs id
        if isinstance(node, tuple) and len(node) == 2:
            row['geometry'] = Point(node)
            # Store ID as string to satisfy shapefile constraints if needed
            row['node_id'] = str(node) 
        elif 'x' in data and 'y' in data:
             row['geometry'] = Point(data['x'], data['y'])
             row['node_id'] = node
        else:
            # Fallback or specific handling for your graph structure
            pass
            
        node_data.append(row)

    gdf_nodes = gpd.GeoDataFrame(node_data, crs="EPSG:4326") # Adjust CRS as needed
    gdf_nodes.to_file(os.path.join(out_path, "nodes.shp"))

    # --- 2. Process Edges ---
    edge_data = []
    for u, v, data in G.edges(data=True):
        row = data.copy()
        
        # Create geometry. 
        # If the graph was read from shapefile previously, it might have 'Wkt' or 'geometry' in data.
        # Otherwise, construct LineString from node coordinates.
        if 'geometry' in data:
            row['geometry'] = data['geometry']
        elif 'Wkt' in data:
            # Load WKT if explicitly stored
            from shapely.wkt import loads
            row['geometry'] = loads(data['Wkt'])
        else:
            # Construct simple straight line between u and v
            # Requires u and v to be coordinates or looking up coords from G.nodes
            p1 = Point(u) if isinstance(u, tuple) else Point(G.nodes[u]['x'], G.nodes[u]['y'])
            p2 = Point(v) if isinstance(v, tuple) else Point(G.nodes[v]['x'], G.nodes[v]['y'])
            row['geometry'] = LineString([p1, p2])

        edge_data.append(row)

    gdf_edges = gpd.GeoDataFrame(edge_data, crs="EPSG:4326") # Adjust CRS as needed
    gdf_edges.to_file(os.path.join(out_path, "edges.shp"))


def read_shp(path, simplify=True, geom_attrs=True, strict=True):
    """
    Drop-in replacement for nx.read_shp.
    
    Args:
        path (str): Path to shapefile or directory.
        simplify (bool): If True, convert MultiLineString to LineString.
        geom_attrs (bool): If True, include Wkt/geometry attributes on edges.
        strict (bool): If True, raise Error on missing geometry. If False, skip them.
    """
    G = nx.DiGraph()

    # 1. Handle file/directory input
    if os.path.isdir(path):
        shp_files = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.shp')]
    elif os.path.isfile(path) and path.endswith('.shp'):
        shp_files = [path]
    else:
        raise ValueError(f"Path {path} must be a .shp file or a directory of .shp files")

    for shp_file in shp_files:
        # Read file using GeoPandas
        try:
            gdf = gpd.read_file(shp_file)
        except Exception as e:
            if strict:
                raise ImportError(f"Could not read shapefile {shp_file}: {e}")
            continue

        for _, row in gdf.iterrows():
            geom = row.geometry
            
            # --- Handle 'strict' behavior for bad/missing geometries ---
            if geom is None:
                if strict:
                    raise nx.NetworkXError("Bad data: feature missing geometry")
                else:
                    continue

            # Prepare attributes
            attributes = row.drop('geometry').to_dict()
            
            # --- Process Points (Nodes) ---
            if isinstance(geom, Point):
                node_key = (geom.x, geom.y)
                if G.has_node(node_key):
                    G.nodes[node_key].update(attributes)
                else:
                    G.add_node(node_key, **attributes)

            # --- Process Lines (Edges) ---
            elif isinstance(geom, (LineString, MultiLineString)):
                geoms = [geom]
                if isinstance(geom, MultiLineString):
                    if simplify:
                        geoms = list(geom.geoms) # Explode
                    else:
                        continue # Skip complex if not simplifying

                for seg in geoms:
                    coords = list(seg.coords)
                    u = coords[0]
                    v = coords[-1]
                    
                    edge_attrs = attributes.copy()
                    
                    # Handle geom_attrs legacy behavior
                    if geom_attrs:
                        edge_attrs['geometry'] = seg
                        edge_attrs['Wkt'] = seg.wkt
                        edge_attrs['Wkb'] = seg.wkb  # Required by load_rn_shp for GDAL parsing
                        if 'Shape_Leng' not in edge_attrs:
                            edge_attrs['len'] = seg.length
                            
                    G.add_edge(u, v, **edge_attrs)
            
            # --- Handle Unknown Geometries ---
            else:
                if strict:
                    raise nx.NetworkXError(f"Geometry type {type(geom)} not supported.")
                
    return G