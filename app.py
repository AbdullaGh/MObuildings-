import pandas as pd
import geopandas as gpd
from shapely import geometry
import mercantile
from tqdm import tqdm
import os
import tempfile
import streamlit as st
from streamlit_folium import st_folium
import folium
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import numpy as np
from shapely.geometry import Point, LineString
import plotly.graph_objects as go
import plotly.express as px

# Streamlit page configuration
st.set_page_config(
    page_title="Building Footprints & Urban Analytics",
    page_icon="🏙️",
    layout="wide"
)

st.title("🏙️ Building Footprints & Urban Network Analysis")
st.markdown("**Powered by Microsoft Global ML Building Footprints & city2graph**")

@st.cache_data
def load_building_footprints():
    """Load building footprints from Microsoft Global ML Building Footprints dataset"""
    aoi_geom = {
        "coordinates": [
            [
                [46.69453089479774, 24.761079180729425],
                [46.70296972485434, 24.744248771915238],
                [46.721108444483434, 24.751860621787742],
                [46.71248512110208, 24.768562161141958],
                [46.69453089479774, 24.761079180729425],
            ]
        ],
        "type": "Polygon",
    }

    aoi_shape = geometry.shape(aoi_geom)
    minx, miny, maxx, maxy = aoi_shape.bounds
    output_fn = "example_building_footprints.geojson"

    # Check if file already exists
    if os.path.exists(output_fn):
        st.info("Loading cached building footprints...")
        combined_gdf = gpd.read_file(output_fn)
        return combined_gdf, aoi_shape

    quad_keys = set()
    for tile in list(mercantile.tiles(minx, miny, maxx, maxy, zooms=9)):
        quad_keys.add(mercantile.quadkey(tile))
    quad_keys = list(quad_keys)
    st.info(f"The input area spans {len(quad_keys)} tiles")

    df = pd.read_csv(
        "https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv", dtype=str
    )
    idx = 0
    combined_gdf = gpd.GeoDataFrame()

    progress_bar = st.progress(0)
    with tempfile.TemporaryDirectory() as tmpdir:
        # Download the GeoJSON files for each tile that intersects the input geometry
        tmp_fns = []
        for i, quad_key in enumerate(quad_keys):
            progress_bar.progress((i + 1) / len(quad_keys))
            rows = df[df["QuadKey"] == quad_key]
            if rows.shape[0] == 1:
                url = rows.iloc[0]["Url"]
                df2 = pd.read_json(url, lines=True)
                df2["geometry"] = df2["geometry"].apply(geometry.shape)
                gdf = gpd.GeoDataFrame(df2, crs=4326)
                fn = os.path.join(tmpdir, f"{quad_key}.geojson")
                tmp_fns.append(fn)
                if not os.path.exists(fn):
                    gdf.to_file(fn, driver="GeoJSON")
            elif rows.shape[0] > 1:
                raise ValueError(f"Multiple rows found for QuadKey: {quad_key}")
            else:
                raise ValueError(f"QuadKey not found in dataset: {quad_key}")

        # Merge the GeoJSON files into a single file
        for fn in tmp_fns:
            gdf = gpd.read_file(fn)
            gdf = gdf[gdf.geometry.within(aoi_shape)]
            gdf['id'] = range(idx, idx + len(gdf))
            idx += len(gdf)
            combined_gdf = pd.concat([combined_gdf, gdf], ignore_index=True)

    combined_gdf = combined_gdf.to_crs('EPSG:4326')
    combined_gdf.to_file(output_fn, driver='GeoJSON')
    progress_bar.empty()

    return combined_gdf, aoi_shape

def create_proximity_graph(buildings_gdf, distance_threshold=50):
    """Create a proximity graph where buildings within distance_threshold are connected"""
    st.info(f"Creating proximity graph with {distance_threshold}m threshold...")

    # Calculate centroids for each building
    buildings_gdf = buildings_gdf.copy()

    # Convert to UTM for accurate distance calculations
    # For Riyadh (around 46.7°E, 24.7°N), use UTM zone 38N
    buildings_projected = buildings_gdf.to_crs('EPSG:32638')  # UTM Zone 38N
    buildings_projected['centroid'] = buildings_projected.geometry.centroid

    # Store original lat/lon centroids for visualization
    buildings_gdf['centroid'] = buildings_gdf.geometry.centroid

    # Create graph
    G = nx.Graph()

    # Add nodes (buildings) with lat/lon positions for visualization
    for idx, row in buildings_gdf.iterrows():
        centroid = row['centroid']
        G.add_node(idx, pos=(centroid.x, centroid.y), geometry=row.geometry)

    # Add edges based on proximity using projected coordinates for accurate distances
    centroids_projected = buildings_projected['centroid'].values
    for i in range(len(centroids_projected)):
        for j in range(i + 1, len(centroids_projected)):
            dist = centroids_projected[i].distance(centroids_projected[j])  # Distance in meters
            if dist < distance_threshold:
                G.add_edge(i, j, weight=dist)

    return G, buildings_gdf

def calculate_graph_metrics(G):
    """Calculate various network metrics"""
    metrics = {}

    if len(G.nodes()) > 0:
        metrics['num_buildings'] = len(G.nodes())
        metrics['num_connections'] = len(G.edges())
        metrics['avg_degree'] = sum(dict(G.degree()).values()) / len(G.nodes()) if len(G.nodes()) > 0 else 0

        # Calculate centrality measures for connected components
        if nx.is_connected(G):
            metrics['diameter'] = nx.diameter(G)
            metrics['avg_clustering'] = nx.average_clustering(G)
        else:
            # For disconnected graphs, calculate for largest component
            largest_cc = max(nx.connected_components(G), key=len)
            subgraph = G.subgraph(largest_cc)
            if len(subgraph.nodes()) > 1:
                metrics['diameter'] = nx.diameter(subgraph)
                metrics['avg_clustering'] = nx.average_clustering(subgraph)
            else:
                metrics['diameter'] = 0
                metrics['avg_clustering'] = 0

        # Degree centrality
        degree_cent = nx.degree_centrality(G)
        metrics['max_degree_centrality'] = max(degree_cent.values()) if degree_cent else 0

        # Number of connected components
        metrics['num_components'] = nx.number_connected_components(G)

    return metrics

def create_folium_map(buildings_gdf):
    """Create interactive Folium map with building footprints"""
    center = buildings_gdf.geometry.union_all().centroid

    m = folium.Map(location=[center.y, center.x], zoom_start=14, tiles=None)
    folium.TileLayer(
        tiles='https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}',
        attr='Google',
        name='Google Earth Satellite',
        overlay=False,
        control=True,
        show=True,
    ).add_to(m)

    folium.GeoJson(
        buildings_gdf,
        name="Buildings",
        style_function=lambda feature: {
            'color': 'red',
            'weight': 2,
            'fillOpacity': 0.3,
            'opacity': 0.7
        },
        tooltip=folium.GeoJsonTooltip(fields=['id'], aliases=['Building ID:'])
    ).add_to(m)

    folium.LayerControl().add_to(m)
    return m

def create_network_visualization(G, buildings_gdf):
    """Create NetworkX graph visualization"""
    fig, ax = plt.subplots(figsize=(12, 10))

    # Get positions
    pos = nx.get_node_attributes(G, 'pos')

    # Draw the graph
    nx.draw_networkx_nodes(G, pos, node_size=20, node_color='red', alpha=0.6, ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.3, width=0.5, edge_color='blue', ax=ax)

    ax.set_title("Building Proximity Network\n(Buildings within 50m are connected)", fontsize=14, fontweight='bold')
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, alpha=0.3)

    return fig

def create_degree_distribution(G):
    """Create degree distribution plot"""
    degrees = [G.degree(n) for n in G.nodes()]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(degrees, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    ax.set_xlabel('Degree (Number of Connections)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Building Connectivity Distribution', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    return fig

def create_centrality_heatmap(G, buildings_gdf):
    """Create heatmap showing building centrality"""
    degree_cent = nx.degree_centrality(G)

    # Add centrality to buildings dataframe
    buildings_gdf = buildings_gdf.copy()
    buildings_gdf['centrality'] = buildings_gdf.index.map(degree_cent)

    # Create interactive plot with plotly
    centroids = buildings_gdf.geometry.centroid

    fig = go.Figure(data=go.Scattermapbox(
        lat=[c.y for c in centroids],
        lon=[c.x for c in centroids],
        mode='markers',
        marker=dict(
            size=8,
            color=buildings_gdf['centrality'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Centrality")
        ),
        text=[f"Building {i}<br>Centrality: {c:.3f}" for i, c in zip(buildings_gdf.index, buildings_gdf['centrality'])],
        hoverinfo='text'
    ))

    center = buildings_gdf.geometry.union_all().centroid
    fig.update_layout(
        mapbox_style="open-street-map",
        mapbox=dict(
            center=dict(lat=center.y, lon=center.x),
            zoom=13
        ),
        title="Building Centrality Heatmap",
        height=600
    )

    return fig

# Main application
st.sidebar.header("Settings")
distance_threshold = st.sidebar.slider("Proximity Distance (meters)", 20, 200, 50, 10)

# Load data
with st.spinner("Loading building footprints..."):
    combined_gdf, aoi_shape = load_building_footprints()

st.success(f"✅ Loaded {len(combined_gdf)} buildings")

# Create tabs for different visualizations
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📍 Building Map",
    "🕸️ Network Graph",
    "📊 Network Metrics",
    "🎯 Centrality Analysis",
    "📈 Degree Distribution"
])

with tab1:
    st.subheader("Building Footprints Map")
    st.markdown("Interactive map showing building footprints with Google Earth satellite imagery")
    m = create_folium_map(combined_gdf)
    st_folium(m, width=1200, height=600)

with tab2:
    st.subheader("Building Proximity Network")
    st.markdown(f"Graph showing connectivity between buildings within {distance_threshold}m")

    with st.spinner("Creating proximity graph..."):
        G, buildings_with_centroids = create_proximity_graph(combined_gdf, distance_threshold)

    st.info(f"Graph created with {len(G.nodes())} nodes and {len(G.edges())} edges")

    fig = create_network_visualization(G, buildings_with_centroids)
    st.pyplot(fig)

with tab3:
    st.subheader("Network Metrics Dashboard")

    if 'G' not in locals():
        with st.spinner("Creating proximity graph..."):
            G, buildings_with_centroids = create_proximity_graph(combined_gdf, distance_threshold)

    metrics = calculate_graph_metrics(G)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Buildings", metrics.get('num_buildings', 0))
        st.metric("Total Connections", metrics.get('num_connections', 0))

    with col2:
        st.metric("Average Degree", f"{metrics.get('avg_degree', 0):.2f}")
        st.metric("Network Diameter", metrics.get('diameter', 0))

    with col3:
        st.metric("Clustering Coefficient", f"{metrics.get('avg_clustering', 0):.3f}")
        st.metric("Connected Components", metrics.get('num_components', 0))

    st.markdown("---")
    st.markdown("""
    **Metric Explanations:**
    - **Average Degree**: Average number of connections per building
    - **Network Diameter**: Maximum shortest path between any two buildings
    - **Clustering Coefficient**: How interconnected building neighborhoods are
    - **Connected Components**: Number of separate building clusters
    """)

with tab4:
    st.subheader("Centrality Analysis")
    st.markdown("Buildings with higher centrality are more connected within the network")

    if 'G' not in locals():
        with st.spinner("Creating proximity graph..."):
            G, buildings_with_centroids = create_proximity_graph(combined_gdf, distance_threshold)

    fig = create_centrality_heatmap(G, combined_gdf)
    st.plotly_chart(fig, width='stretch')

with tab5:
    st.subheader("Degree Distribution")
    st.markdown("Distribution of building connectivity across the network")

    if 'G' not in locals():
        with st.spinner("Creating proximity graph..."):
            G, buildings_with_centroids = create_proximity_graph(combined_gdf, distance_threshold)

    fig = create_degree_distribution(G)
    st.pyplot(fig)

# Footer
st.markdown("---")
st.markdown("**Data Source:** Microsoft Global ML Building Footprints")
st.markdown("**Analytics Framework:** Inspired by city2graph for urban network analysis")
