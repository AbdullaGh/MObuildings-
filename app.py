import pandas as pd
import geopandas as gpd
from shapely import geometry
import mercantile
from tqdm import tqdm
import os
import tempfile
import streamlit as st
from streamlit_folium import st_folium

aoi_geom = {
    "coordinates": [
        [
            [46.69453089479774,
              24.761079180729425],
            [46.70296972485434,
              24.744248771915238],
            [46.721108444483434,
              24.751860621787742],
            [46.71248512110208,
              24.768562161141958],
            [46.69453089479774,
              24.761079180729425],
        ]
    ],
    "type": "Polygon",
}

aoi_shape = geometry.shape(aoi_geom)
minx, miny, maxx, maxy = aoi_shape.bounds
output_fn = "example_building_footprints.geojson"
quad_keys = set()
for tile in list(mercantile.tiles(minx, miny, maxx, maxy, zooms=9)):
    quad_keys.add(mercantile.quadkey(tile))
quad_keys = list(quad_keys)
print(f"The input area spans {len(quad_keys)} tiles: {quad_keys}")
df = pd.read_csv(
    "https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv", dtype=str
)
idx = 0
combined_gdf = gpd.GeoDataFrame()
with tempfile.TemporaryDirectory() as tmpdir:
    # Download the GeoJSON files for each tile that intersects the input geometry
    tmp_fns = []
    for quad_key in tqdm(quad_keys):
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
        gdf = gpd.read_file(fn)  # Read each file into a GeoDataFrame
        gdf = gdf[gdf.geometry.within(aoi_shape)]  # Filter geometries within the AOI
        gdf['id'] = range(idx, idx + len(gdf))  # Update 'id' based on idx
        idx += len(gdf)
        combined_gdf = pd.concat([combined_gdf,gdf],ignore_index=True)

combined_gdf = combined_gdf.to_crs('EPSG:4326')
combined_gdf.to_file(output_fn, driver='GeoJSON')

try:
    combined_gdf = gpd.read_file("example_building_footprints.geojson")
except FileNotFoundError:
    print("Error: example_building_footprints.geojson not found. Please run the building footprint extraction code first.")
    exit()
center = combined_gdf.geometry.unary_union.centroid

m = folium.Map(location=[center.y, center.x], zoom_start=12, tiles=None)
folium.TileLayer(
    tiles='https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}',
    attr='Google',
    name='Google Earth',  # Give it a name for the LayerControl
    overlay=False, # It's a base layer
    control=True, # Show in LayerControl
    show=True, # Display by default
).add_to(m)

folium.GeoJson(
    combined_gdf,
    name="buildings",
    style_function=lambda feature: {
        'color': 'red',       # Set line color to red
        'weight': 2,          # Line thickness (adjust as needed)
        'fillOpacity': 0.3,   # Fill opacity (adjust as needed)
        'opacity': 0.7        # Line opacity (70%)
    }
).add_to(m)

folium.LayerControl().add_to(m)

m.save("building_footprints_map_google_earth.html")

st_folium(m, width=700, height=500)

print("Map displayed using Streamlit.  HTML version saved to building_footprints_map_google_earth.html")
