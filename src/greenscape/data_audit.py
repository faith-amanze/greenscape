from pathlib import Path
import rasterio


def audit_geotiffs(folder: str | Path) -> None:
    folder_path = Path(folder)
    tif_files = sorted(
        list(folder_path.glob("*.tif")) + list(folder_path.glob("*.tiff"))
    )

    if not tif_files:
        print(f"No GeoTIFF files found in: {folder_path}")
        return

    for tif in tif_files:
        with rasterio.open(tif) as src:
            print(f"File:       {tif.name}")
            print(f"  Size (W,H): {src.width} x {src.height}")
            print(f"  Bands:      {src.count} (dtype={src.dtypes})")
            print(f"  CRS:        {src.crs}")
            print(f"  Resolution: {src.res}")
            print(f"  NoData:     {src.nodata}")
            print(f"  Bounds:     {src.bounds}")


if __name__ == "__main__":
    audit_geotiffs("data/raw")
