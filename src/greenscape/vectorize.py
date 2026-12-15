from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape
import yaml


def load_class_names(taxonomy_path: str | Path = "configs/taxonomy.yaml") -> dict[int, str]:
    with open(taxonomy_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return {
        int(k): v["name"]
        for k, v in cfg.get("classes", {}).items()
        if int(k) != 0  # exclude background_other from foreground polygons
    }


def mask_to_polygons(
    pred_mask: np.ndarray,
    transform: rasterio.Affine,
    crs: rasterio.crs.CRS | None,
    class_names: dict[int, str],
    min_area_m2: float = 1.0,
    simplify_tolerance_m: float = 0.2,
) -> gpd.GeoDataFrame:
    """Convert a raster classification mask into clean vector polygons."""
    records = []
    mask_bool = pred_mask > 0

    for geom, val in shapes(pred_mask, mask=mask_bool, transform=transform):
        class_id = int(val)
        if class_id not in class_names:
            continue

        poly = shape(geom)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue

        records.append(
            {
                "class_id": class_id,
                "class_name": class_names[class_id],
                "geometry": poly,
            }
        )

    if not records:
        return gpd.GeoDataFrame(columns=["class_id", "class_name", "geometry"], crs=crs)

    gdf = gpd.GeoDataFrame(records, crs=crs)

    if gdf.crs and not gdf.crs.is_projected:
        utm_crs = gdf.estimate_utm_crs()
        gdf_proj = gdf.to_crs(utm_crs)
        if simplify_tolerance_m > 0:
            gdf_proj["geometry"] = gdf_proj["geometry"].simplify(
                tolerance=simplify_tolerance_m, preserve_topology=True
            )
            gdf_proj = gdf_proj[gdf_proj.geometry.is_valid & ~gdf_proj.geometry.is_empty]
        gdf_proj["area_m2"] = gdf_proj.geometry.area
        gdf_proj = gdf_proj[gdf_proj["area_m2"] >= min_area_m2]
        gdf = gdf_proj.to_crs(crs)
    else:
        gdf["area_m2"] = gdf.geometry.area
        if simplify_tolerance_m > 0:
            gdf["geometry"] = gdf["geometry"].simplify(
                tolerance=simplify_tolerance_m, preserve_topology=True
            )
        gdf = gdf[gdf["area_m2"] >= min_area_m2]

    return gdf.reset_index(drop=True)


def save_polygons(gdf: gpd.GeoDataFrame, out_path: str | Path) -> Path:
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out_file)
    return out_file
