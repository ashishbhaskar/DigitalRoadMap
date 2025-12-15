import geopandas as gpd
import matplotlib.pyplot as plt
from pyproj import CRS

def project_to_utm(gdf):
    """
    Projects a GeoDataFrame from WGS84 to the appropriate local UTM zone.

    Args:
        gdf (geopandas.GeoDataFrame): GeoDataFrame in EPSG:4326.

    Returns:
        tuple: A tuple containing:
            - geopandas.GeoDataFrame: The projected GeoDataFrame.
            - pyproj.CRS: The CRS object of the target UTM zone.
    """
    # Get the centroid of all geometries to determine the UTM zone
    # Use unary_union for a robust centroid calculation
    try:
        centroid = gdf.unary_union.centroid
    except Exception:
        # Fallback for invalid geometries
        centroid = gdf.geometry.iloc[0].centroid
        
    lon, lat = centroid.x, centroid.y
    
    # Calculate UTM zone
    utm_zone = int((lon + 180) / 6) + 1
    utm_crs_str = f"+proj=utm +zone={utm_zone} +ellps=WGS84 +datum=WGS84 +units=m +no_defs"
    if lat < 0:
        utm_crs_str += " +south"
        
    utm_crs = CRS.from_proj4(utm_crs_str)
    
    return gdf.to_crs(utm_crs), utm_crs

def plot_results(trajectories_gdf, centerline, lanes_gdf, lane_boundaries, output_path):
    """
    Visualizes the results of the map reconstruction, ensuring all data is plotted
    on the same projected coordinate system.

    Args:
        trajectories_gdf (geopandas.GeoDataFrame): The input trajectories, already projected to UTM.
        centerline (geopandas.GeoSeries): The constructed centerline, in UTM.
        lanes_gdf (geopandas.GeoDataFrame): The points classified into lanes, in UTM.
        lane_boundaries (list): A list of LineStrings for lane boundaries, in UTM.
        output_path (str): The path to save the plot image.
    """
    fig, ax = plt.subplots(1, 1, figsize=(15, 15))
    
    # Plot original trajectories (already in UTM) lightly
    if trajectories_gdf is not None and not trajectories_gdf.empty:
        trajectories_gdf.plot(ax=ax, color='gray', linewidth=0.5, alpha=0.3, label='Trajectories')
    
    # Plot points colored by lane
    if lanes_gdf is not None and not lanes_gdf.empty:
        lanes_gdf.plot(ax=ax, column='lane', categorical=True, markersize=1, legend=True,
                       legend_kwds={'title': "Detected Lanes", 'loc': 'upper right'})

    # Plot the constructed centerline
    if centerline is not None and not centerline.empty:
        centerline.plot(ax=ax, color='red', linewidth=3, linestyle='--', label='Constructed Centerline')

    # Plot lane boundaries
    if lane_boundaries:
        # Ensure the list is not empty before creating a GeoSeries
        gpd.GeoSeries(lane_boundaries, crs=trajectories_gdf.crs).plot(ax=ax, color='blue', linewidth=1.5, linestyle='-', label='Lane Boundaries')

    ax.set_title('Lane-Level Map Reconstruction Results')
    ax.set_xlabel('Easting (meters)')
    ax.set_ylabel('Northing (meters)')
    ax.tick_params(axis='x', rotation=45)
    ax.set_aspect('equal', adjustable='box')
    
    # Create a legend with handles from the plotted elements
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc='upper left')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
