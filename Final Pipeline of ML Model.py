import geopandas as gpd
from shapely.geometry import LineString, Polygon, MultiLineString, Point
from shapely.ops import linemerge, nearest_points
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, acf, pacf  
import pandas as pd
from pathlib import Path
import os, shutil
import warnings, os
from concurrent.futures import ProcessPoolExecutor, as_completed

#----------------------------------- Helper: CRS check ---------------------------------
def check_crs_defined(gdf, filename=None):
    """
    Ensure the GeoDataFrame has a CRS defined.
    If not, stop execution.
    """
    if gdf.crs is None:
        raise ValueError(f"❌ Input file {filename if filename else ''} has no CRS defined. Please assign a CRS before proceeding.")
    return gdf.crs


# ------------------------- Step 1: Extract longest polygon/line feature -------------------------
def extract_mainstream(input_file):
    river_gdf = gpd.read_file(input_file)
    check_crs_defined(river_gdf, input_file)  # Stop if no CRS
    river_gdf = river_gdf[river_gdf.is_valid]
    river_gdf['length'] = river_gdf.geometry.length
    main_geom = river_gdf.loc[river_gdf['length'].idxmax(), 'geometry']

    if isinstance(main_geom, Polygon):
        boundary = main_geom.boundary
    elif main_geom.geom_type == "MultiPolygon":
        largest_poly = max(main_geom.geoms, key=lambda p: p.length)
        boundary = largest_poly.boundary
    elif main_geom.geom_type in ["LineString", "MultiLineString"]:
        boundary = main_geom
    else:
        raise ValueError(f"Unsupported geometry type: {main_geom.geom_type}")

    if boundary.geom_type == "MultiLineString":
        return max(boundary.geoms, key=lambda line: line.length)
    elif boundary.geom_type == "LinearRing":
        return LineString(boundary)
    else:
        return boundary
    


    # --- NEW HELPERS ---
def _rightmost_x(geom):
    """Return the maximum X (easting) of a LineString/MultiLineString."""
    if isinstance(geom, LineString):
        return max(c[0] for c in geom.coords)
    elif isinstance(geom, MultiLineString):
        return max(c[0] for g in geom.geoms for c in g.coords)
    else:
        raise ValueError(f"Expected LineString/MultiLineString, got {geom.geom_type}")

def classify_banks_from_line_features(gdf, map_right_is_left=True):
    """
    If the input already has line features for banks, pick the two longest lines and label:
      - If map_right_is_left=True: the visually right-most line (higher max X) becomes LEFT (L).
      - The other becomes RIGHT (R).
    Returns (left_line, right_line) or None if not enough line features.
    """
    lines = []
    for geom in gdf.geometry:
        if isinstance(geom, LineString):
            lines.append(geom)
        elif isinstance(geom, MultiLineString):
            lines.extend(list(geom.geoms))

    if len(lines) < 2:
        return None

    # Take two longest as banks
    lines_sorted = sorted(lines, key=lambda g: g.length, reverse=True)[:2]
    a, b = lines_sorted[0], lines_sorted[1]

    ax, bx = _rightmost_x(a), _rightmost_x(b)
    # the right-most (higher X) is "map-right"
    if map_right_is_left:
        left_line, right_line = (a, b) if ax >= bx else (b, a)
    else:
        left_line, right_line = (b, a) if ax >= bx else (a, b)

    return left_line, right_line



# ------------------------- Step 2: Split river boundary into left/right banks -------------------------
# ------------------------- Step 2: Split river boundary into left/right banks -------------------------
def split_river_banks(boundary):
    """
    Split a single boundary (LineString/MultiLineString) into two banks by traversing
    from top (max Y) to bottom (min Y). After geometric split, enforce the convention:
    the visually right bank on the map (higher max X) is labeled as LEFT (L).
    Returns (left_bank, right_bank) as LineStrings.
    """
    if boundary.geom_type == "MultiLineString":
        merged = linemerge(boundary)
        ring_line = max(merged.geoms, key=lambda line: line.length) if merged.geom_type != "LineString" else merged
        ring_coords = list(ring_line.coords)
    elif boundary.geom_type == "LineString":
        ring_coords = list(boundary.coords)
    else:
        raise ValueError(f"Unsupported geometry type for splitting banks: {boundary.geom_type}")

    top_idx = max(range(len(ring_coords)), key=lambda i: ring_coords[i][1])
    bot_idx = min(range(len(ring_coords)), key=lambda i: ring_coords[i][1])

    left_bank_coords, right_bank_coords = [], []
    n = len(ring_coords)

    i = top_idx
    while i != bot_idx:
        left_bank_coords.append(ring_coords[i])
        i = (i + 1) % n
    left_bank_coords.append(ring_coords[bot_idx])

    i = bot_idx
    while i != top_idx:
        right_bank_coords.append(ring_coords[i])
        i = (i + 1) % n
    right_bank_coords.append(ring_coords[top_idx])

    left_bank = LineString(left_bank_coords)
    right_bank = LineString(right_bank_coords)

    # Enforce convention: map-right (higher max X) must be labeled as LEFT
    if _rightmost_x(left_bank) < _rightmost_x(right_bank):
        left_bank, right_bank = right_bank, left_bank

    return left_bank, right_bank



# ------------------------- Step 3: Create transects -------------------------
def create_transects(line1, line2, spacing=1000, crs=None, line2_resolution=None):
    if isinstance(line1, MultiLineString):
        line1 = LineString([pt for geom in line1 for pt in geom.coords])
    if isinstance(line2, MultiLineString):
        line2 = LineString([pt for geom in line2 for pt in geom.coords])

    if line2_resolution is None:
        line2_resolution = spacing / 5  # sample 5x finer than spacing

    num_line2_pts = int(line2.length // line2_resolution) + 1
    line2_points = [line2.interpolate(i * line2_resolution) for i in range(num_line2_pts)]

    num_transects = int(line1.length // spacing) + 1
    transects = []
    last_used_idx = -1

    for i in range(num_transects):
        distance = i * spacing
        if distance > line1.length:
            break
        pt_on_line1 = line1.interpolate(distance)

        search_pts = line2_points[last_used_idx + 1:]
        if not search_pts:
            break

        distances = [pt_on_line1.distance(p) for p in search_pts]
        min_rel_idx = np.argmin(distances)
        min_idx = last_used_idx + 1 + min_rel_idx

        if min_idx >= len(line2_points):
            break

        closest_pt = line2_points[min_idx]
        transects.append(LineString([pt_on_line1, closest_pt]))
        last_used_idx = min_idx

    return gpd.GeoDataFrame(geometry=transects, crs=crs)


# ------------------------- Step 4: Process entire folder -------------------------
# ------------------------- Step 4: Process entire folder -------------------------
def process_river_folder(input_folder, spacing=1000, start_year=None, end_year=None):
    """
    Processes river shapefiles in a folder:
    - Checks CRS consistency for existing L/R shapefiles
    - If a file already contains two (Multi)LineString banks, classify them directly:
        map-right is labeled as LEFT (L), the other as RIGHT (R)
    - Otherwise, extract mainstream and split into L/R (with the same labeling convention)
    - Creates transects if not available
    - (Optional) start_year and end_year are for logging/validation only

    Returns:
        input_folder (str)
    """
    import re

    input_folder = os.path.abspath(input_folder)
    shapefiles = [f for f in os.listdir(input_folder) if f.endswith(".shp")]
    print(f"\n📁 Scanning input folder: {input_folder}")

    # ---- Step 1: Check CRS for existing L/R shapefiles ----
    for file in shapefiles:
        if file.endswith("L.shp") or file.endswith("R.shp"):
            full_path = os.path.join(input_folder, file)
            gdf = gpd.read_file(full_path)
            check_crs_defined(gdf, file)
            print(f"✅ CRS OK for {file}")

    # ---- Step 2: Process and split river shapefiles ----
    for file in shapefiles:
        if file.endswith(".shp") and not (
            file.endswith("L.shp") or file.endswith("R.shp")
            or file in ["LEFT.shp", "RIGHT.shp", "transects.shp"]
        ):
            year = os.path.splitext(file)[0]
            input_file = os.path.join(input_folder, file)
            try:
                river_gdf = gpd.read_file(input_file)
                check_crs_defined(river_gdf, input_file)

                # If the input already contains at least two line features, classify directly
                geom_types = set(river_gdf.geometry.geom_type.unique())
                line_like = all(t in {"LineString", "MultiLineString"} for t in geom_types)
                used_direct_lines = False

                if line_like and len(river_gdf) >= 2:
                    classified = classify_banks_from_line_features(
                        river_gdf,
                        map_right_is_left=True  # "what is right to me is actually LEFT"
                    )
                    if classified is not None:
                        left_bank, right_bank = classified
                        used_direct_lines = True

                if not used_direct_lines:
                    # Fallback: extract longest mainstream/boundary and split
                    boundary = extract_mainstream(input_file)
                    left_bank, right_bank = split_river_banks(boundary)

                # ✅ Maintain original CRS and write
                L_file = os.path.join(input_folder, f"{year}L.shp")
                R_file = os.path.join(input_folder, f"{year}R.shp")
                L_gdf = gpd.GeoDataFrame(geometry=[left_bank],  crs=river_gdf.crs)
                R_gdf = gpd.GeoDataFrame(geometry=[right_bank], crs=river_gdf.crs)

                check_crs_defined(L_gdf, L_file)
                check_crs_defined(R_gdf, R_file)

                L_gdf.to_file(L_file)
                R_gdf.to_file(R_file)
                print(f"✅ Created: {year}L.shp & {year}R.shp")
            except Exception as e:
                print(f"⚠️ Skipping {file} due to processing error: {e}")

    # ---- Step 3: Create transects if not present ----
    transects_file = os.path.join(input_folder, "transects.shp")
    if os.path.exists(transects_file):
        print(f"⚠️ Found existing transects.shp — skipping transect generation.")
    else:
        left_shp = os.path.join(input_folder, "LEFT.shp")
        right_shp = os.path.join(input_folder, "RIGHT.shp")
        if os.path.exists(left_shp) and os.path.exists(right_shp):
            line1_gdf = gpd.read_file(left_shp)
            line2_gdf = gpd.read_file(right_shp)

            check_crs_defined(line1_gdf, left_shp)
            check_crs_defined(line2_gdf, right_shp)

            if line1_gdf.crs != line2_gdf.crs:
                line2_gdf = line2_gdf.to_crs(line1_gdf.crs)

            line1 = line1_gdf.geometry.iloc[0]
            line2 = line2_gdf.geometry.iloc[0]

            transects_gdf = create_transects(line1, line2, spacing=spacing, crs=line1_gdf.crs)
            transects_gdf.to_file(transects_file)
            print(f"✅ Transects generated and saved: {transects_file}")

    # ---- Step 4: Identify available years ----
    all_years = []
    for shp in shapefiles:
        if re.search(r"\d{4}", shp) and not any(x in shp for x in ["LEFT", "RIGHT", "transects"]):
            digits = re.findall(r"\d{4}", shp)
            if digits:
                all_years.append(int(digits[0]))

    if all_years:
        all_years = sorted(set(all_years))
        print(f"\n📆 Available shapefile years: {all_years}")

        if start_year or end_year:
            if start_year is None:
                start_year = all_years[0]
            if end_year is None:
                end_year = all_years[-1]
            if not (all_years[0] <= start_year <= end_year <= all_years[-1]):
                print(f"⚠️ Invalid window {start_year}-{end_year}. Ignoring window limits.")
            else:
                window_years = [y for y in all_years if start_year <= y <= end_year]
                print(f"🪟 Analysis window: {start_year}–{end_year} ({len(window_years)} years)")
    else:
        print("⚠️ No valid year-based shapefiles found.")

    return input_folder



#-------------------shapefile processing done---------------------------------------------------------------------------------
#------------------shift calculation started----------------------------------------------------------------------------------
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points
from numpy.polynomial import Polynomial
from sklearn.metrics import mean_squared_error
from pathlib import Path
import matplotlib.pyplot as plt


import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points
from numpy.polynomial import Polynomial
from sklearn.metrics import mean_squared_error
from pathlib import Path
import os

import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points
from numpy.polynomial import Polynomial
from sklearn.metrics import mean_squared_error
from pathlib import Path
import os


def calculate_shift_filled(folder_path, reference_year="1991", side="L", max_order=4):
    """
    Calculates signed shift distances along transects for multiple banklines,
    fills missing years using adaptive polynomial interpolation (auto-selecting polynomial order),
    and returns both interpolated results and a DataFrame of orders used for each interpolated year.

    Returns:
        compiled_df: DataFrame with transect_id and shift_{year} columns (filled).
        orders_df: DataFrame with transect_id and order_{year} columns (NaN for original years,
                   integer order for years that were filled).
    """
    TARGET_CRS = "EPSG:32644"

    # ------------------------
    # CRS Conversion
    # ------------------------
    def convert_to_utm(gdf):
        if gdf.crs is None:
            raise ValueError("CRS not defined for GeoDataFrame")
        return gdf.to_crs(TARGET_CRS)

    # ------------------------
    # Signed Shift Calculation
    # ------------------------
    def signed_shift_distance(transect: LineString, ref_point: Point, comp_point: Point):
        t0 = np.array(transect.coords[0])
        t1 = np.array(transect.coords[-1])
        transect_vec = t1 - t0
        shift_vec = np.array([comp_point.x - ref_point.x, comp_point.y - ref_point.y])
        dot_val = np.dot(shift_vec, transect_vec)
        sign = np.sign(dot_val) if dot_val != 0 else 1
        return sign * ref_point.distance(comp_point)

    # ------------------------
    # Calculate Shifts per Transect
    # ------------------------
    def calculate_shift_along_transects(transects_gdf, ref_line, comp_line):
        shift_data = []
        for transect in transects_gdf.geometry:
            if not isinstance(transect, LineString):
                continue

            intersection_ref = ref_line.intersection(transect)
            intersection_comp = comp_line.intersection(transect)

            if intersection_ref.is_empty:
                intersection_ref = nearest_points(transect, ref_line)[1]
            if intersection_comp.is_empty:
                intersection_comp = nearest_points(transect, comp_line)[1]

            start_point = Point(transect.coords[0])
            if intersection_ref.geom_type == 'MultiPoint':
                intersection_ref = nearest_points(start_point, intersection_ref)[1]
            if intersection_comp.geom_type == 'MultiPoint':
                intersection_comp = nearest_points(start_point, intersection_comp)[1]

            shift_distance = signed_shift_distance(transect, intersection_ref, intersection_comp)
            shift_data.append(shift_distance)
        return shift_data

    # ------------------------
    # Load Transects
    # ------------------------
    transects_path = Path(folder_path) / "transects.shp"
    if not transects_path.exists():
        raise FileNotFoundError(f"transects.shp not found in {folder_path}")

    print(f"Loading transects from {transects_path}")
    transects_gdf = convert_to_utm(gpd.read_file(transects_path))
    compiled_df = pd.DataFrame({'transect_id': range(1, len(transects_gdf) + 1)})

    # ------------------------
    # Banklines (filter by side)
    # ------------------------
    bankline_files = sorted([f for f in Path(folder_path).glob(f"*{side}.shp") if f.stem[:-1].isdigit()])
    if not bankline_files:
        raise ValueError(f"No {side} bankline shapefiles found in {folder_path}")

    years_present = sorted([int(f.stem[:-1]) for f in bankline_files])
    min_year, max_year = years_present[0], years_present[-1]

    # ------------------------
    # Reference line
    # ------------------------
    ref_file = Path(folder_path) / f"{reference_year}{side}.shp"
    if not ref_file.exists():
        raise FileNotFoundError(f"Reference file {ref_file} not found.")
    print(f"Using reference line: {ref_file}")
    ref_gdf = convert_to_utm(gpd.read_file(ref_file))
    ref_line = ref_gdf.geometry.unary_union if len(ref_gdf) > 1 else ref_gdf.geometry.iloc[0]

    # ------------------------
    # Shifts for each year
    # ------------------------
    for file_path in bankline_files:
        year = int(file_path.stem[:-1])
        if year == int(reference_year):
            continue

        print(f"Calculating shifts for year: {year}")
        comp_gdf = convert_to_utm(gpd.read_file(file_path))
        comp_line = comp_gdf.geometry.unary_union if len(comp_gdf) > 1 else comp_gdf.geometry.iloc[0]

        compiled_df[f'shift_{year}'] = calculate_shift_along_transects(transects_gdf, ref_line, comp_line)
        print(f"✅ Shifts calculated for year {year}")

    # ------------------------
    # Fill missing years using adaptive polynomial interpolation
    # ------------------------
    def auto_poly_fill(y_series, years, max_order=None, left_ctx=3, right_ctx=3):
        """
        Interpolate missing values for a single transect using best-fit polynomial.

        Automatically prevents unrealistic extrapolations:
        If an interpolated value exceeds the maximum observed (non-NaN) shift magnitude
        for that transect, it is replaced by that maximum observed value.

        Returns:
            y_filled: array of filled values (same length as y_series)
            orders: array of same length where orders[j] == polynomial order used for that year if filled,
                    NaN if year was originally present or not filled.
        """
        import numpy as np
        from numpy.polynomial import Polynomial
        from sklearn.metrics import mean_squared_error

        y = y_series.copy().astype(float)
        n = len(y)
        orders = np.full(n, np.nan)

        # Determine realistic physical limits from existing data
        valid_values = y[~np.isnan(y)]
        if len(valid_values) > 0:
            min_shift, max_shift = np.nanmin(valid_values), np.nanmax(valid_values)
        else:
            # If all values are missing, we can’t constrain it
            min_shift, max_shift = -np.inf, np.inf

        i = 0
        while i < n:
            if not np.isnan(y[i]):
                i += 1
                continue

            # found start of gap
            gap_start = i
            while i < n and np.isnan(y[i]):
                i += 1
            gap_end = i  # first index after gap (could be n)

            left_idx = gap_start - 1
            right_idx = gap_end

            # collect context indices
            left_context = list(range(max(0, left_idx - left_ctx + 1), left_idx + 1)) if left_idx >= 0 else []
            right_context = list(range(right_idx, min(n, right_idx + right_ctx))) if right_idx < n else []
            context_idxs = [idx for idx in (left_context + right_context)
                            if 0 <= idx < n and not np.isnan(y[idx])]

            if len(context_idxs) < 2:
                continue  # not enough data

            x_known = np.array([years[idx] for idx in context_idxs])
            y_known = np.array([y[idx] for idx in context_idxs])

            # choose best polynomial order
            best_order, best_mse, best_model = 1, np.inf, None
            max_try = min(max_order, len(x_known) - 1)
            for order in range(1, max_try + 1):
                try:
                    p = Polynomial.fit(x_known, y_known, deg=order)
                    mse = mean_squared_error(y_known, p(x_known))
                    if mse < best_mse:
                        best_mse, best_order, best_model = mse, order, p
                except Exception:
                    continue

            # fill gap if model found
            if best_model is not None:
                for j in range(gap_start, gap_end):
                    val = best_model(years[j])

                    # --- Clamp to observed range ---
                    if val > max_shift:
                        val = max_shift
                    elif val < min_shift:
                        val = min_shift

                    y[j] = val
                    orders[j] = best_order

        return y, orders


    all_years = list(range(min_year, max_year + 1))
    year_array = np.array(all_years)

    # ensure shift columns exist for all years
    for year in all_years:
        col = f'shift_{year}'
        if col not in compiled_df.columns:
            compiled_df[col] = np.nan

    cols_sorted = ['transect_id'] + [f'shift_{y}' for y in all_years]
    compiled_df = compiled_df[cols_sorted]

    shifts_only = compiled_df.iloc[:, 1:]
    filled_values = []
    orders_rows = []

    print("🔄 Performing adaptive polynomial interpolation for each transect...")
    for idx, row in shifts_only.iterrows():
        filled_row, orders_row = auto_poly_fill(row.values, year_array, max_order=max_order)
        filled_values.append(filled_row)
        orders_rows.append(orders_row)

    compiled_df.iloc[:, 1:] = np.array(filled_values)

    # build orders DataFrame
    orders_df = pd.DataFrame(orders_rows, columns=[f'order_{y}' for y in all_years])
    orders_df.insert(0, 'transect_id', compiled_df['transect_id'])

    # optional: also store a summary best order per transect (max order used)
    compiled_df['best_poly_order'] = orders_df.drop(columns='transect_id').max(axis=1).values

    print("✅ Adaptive polynomial interpolation completed.")
    print("✅ All shifts interpolated and DataFrame ready.")

    return compiled_df, orders_df



#--------------------------Shift csv file created---------------------------------------------------------------------------



def plot_shift_vs_year(
    compiled_df,
    output_folder,
    reference_year="1991",
    start_year=None,
    end_year=None,
    outlier_threshold=5000
):
    """
    Enhanced version:
    - Plots and computes only between start_year and end_year.
    - Combines avg positive & negative shift into one plot.
    - Adds relative shift (to reference year) plot.
    - Skips outliers beyond ±5 km.
    - Maintains consistent TransectID alignment across all plots.
    """

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import os

    # ---- Normalize Transect column ----
    if "Transect ID" in compiled_df.columns:
        compiled_df = compiled_df.rename(columns={"Transect ID": "TransectID"})
    elif "transect_id" in compiled_df.columns:
        compiled_df = compiled_df.rename(columns={"transect_id": "TransectID"})

    # ---- Extract year columns ----
    shift_cols = [c for c in compiled_df.columns if c.startswith("shift_")]
    years = sorted([int(c.replace("shift_", "")) for c in shift_cols])

    # ---- Apply start and end year filter ----
    if start_year is not None:
        years = [y for y in years if y >= int(start_year)]
    if end_year is not None:
        years = [y for y in years if y <= int(end_year)]

    # ---- Ensure reference year is within bounds ----
    reference_year = int(reference_year)
    if reference_year not in years:
        raise ValueError(
            f"Reference year {reference_year} not within selected range ({start_year}–{end_year})."
        )

    ref_col = f"shift_{reference_year}"
    if ref_col not in compiled_df.columns:
        raise ValueError(f"Reference year column '{ref_col}' not found in DataFrame.")

    # ---- Remove outliers ----
    for col in [f"shift_{y}" for y in years]:
        compiled_df.loc[compiled_df[col].abs() > outlier_threshold, col] = np.nan

    # =======================================================
    # 1️⃣ Relative Shift vs Reference Year
    # =======================================================
    rel_to_ref_records = []
    for y in years:
        if y == reference_year:
            continue
        diff = compiled_df[f"shift_{y}"] - compiled_df[ref_col]
        for tid, val in zip(compiled_df["TransectID"], diff):
            if pd.notna(val) and abs(val) <= outlier_threshold:
                rel_to_ref_records.append({
                    "TransectID": tid,
                    "Year": y,
                    "RelShiftToRef": val
                })

    rel_to_ref_df = pd.DataFrame(rel_to_ref_records)
    rel_ref_csv = os.path.join(output_folder, "relative_to_reference.csv")
    rel_to_ref_df.to_csv(rel_ref_csv, index=False)
    print(f"📄 Relative-to-reference shifts saved at: {rel_ref_csv}")

# ---- Plot: Relative Shift to Reference Year ----
    plt.figure(figsize=(12, 6))
    cmap = plt.get_cmap("viridis", len(years))
    for i, (year, group) in enumerate(rel_to_ref_df.groupby("Year")):
        plt.scatter(group["TransectID"], group["RelShiftToRef"],  # Changed to scatter
                    label=f"{year}-{reference_year}", color=cmap(i))
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.xlabel("Transect ID")
    plt.ylabel(f"Shift relative to {reference_year} (m)")
    plt.title(f"Relative Shift vs TransectID (Reference: {reference_year})")
    plt.legend(title="Year Comparison", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    save_path_rel = os.path.join(output_folder, "rel_to_reference_shift.png")
    plt.savefig(save_path_rel, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"📊 Relative Shift to Reference saved at: {save_path_rel}")

    # =======================================================
    # 2️⃣ Year-to-Year Relative Shifts (ΔShift)
    # =======================================================
    rel_shift_records = []
    for y1, y2 in zip(years[:-1], years[1:]):
        diff = compiled_df[f"shift_{y2}"] - compiled_df[f"shift_{y1}"]
        for tid, val in zip(compiled_df["TransectID"], diff):
            if pd.notna(val) and abs(val) <= outlier_threshold:
                rel_shift_records.append({
                    "TransectID": tid,
                    "Year": f"{y2}-{y1}",
                    "RelShift": val
                })
    rel_shift_df = pd.DataFrame(rel_shift_records)
    rel_shift_csv = os.path.join(output_folder, "relative_shifts.csv")
    rel_shift_df.to_csv(rel_shift_csv, index=False)
    print(f"📄 Year-to-year relative shifts saved at: {rel_shift_csv}")

    # ---- Plot: Relative Shift (ΔShift) vs TransectID ----
    plt.figure(figsize=(12, 6))
    for year, group in rel_shift_df.groupby("Year"):
        plt.scatter(group["TransectID"], group["RelShift"], label=year)  # Changed to scatter
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.xlabel("Transect ID")
    plt.ylabel("Relative Shift Δ (m)")
    plt.title(f"Year-to-Year Relative Shift ({start_year}–{end_year})")
    plt.legend(title="Year Difference", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    save_path1 = os.path.join(output_folder, "rel_shift_vs_transect.png")
    plt.savefig(save_path1, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"📊 Year-to-Year Relative Shift saved at: {save_path1}")
    # =======================================================
    # 3️⃣ Combined Avg Shifts (Overall Average)
    # =======================================================
    avg_shifts = rel_shift_df.groupby("TransectID")["RelShift"].mean().reset_index()
    avg_shifts.columns = ["TransectID", "avg_shift"]

    plt.figure(figsize=(12, 6))
    plt.scatter(avg_shifts["TransectID"], avg_shifts["avg_shift"], color="blue", label="Avg Shift")
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.xlabel("Transect ID")
    plt.ylabel("Average Shift (m)")
    plt.title(f"Average Shift ({start_year}–{end_year})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    save_path_comb = os.path.join(output_folder, "avg_shift.png")
    plt.savefig(save_path_comb, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"📊 Average Shift saved at: {save_path_comb}")

    # ✅ Return same as original
    return {
        "rel_to_ref_df": rel_to_ref_df,
        "rel_shift_df": rel_shift_df,
        "avg_shifts": avg_shifts
    }




#-------------------------Arima based ML model started ------------------------------------------------------------------------ 

import os
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, pacf
import geopandas as gpd
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points
import matplotlib.pyplot as plt

# -------------------------
# ARIMA Parameter Estimation
# -------------------------
import os
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, pacf
from sklearn.metrics import mean_squared_error


# -------------------------
# Estimate ARIMA parameters
# -------------------------
def estimate_arima_params(df_shift, min_obs=9):
    """
    Estimate ARIMA(p,d,q) parameters for each transect.
    Returns a DataFrame with columns: transect_id, p, d, q
    """
    def get_ci_height(n_obs, z_score=1.96):
        return z_score / np.sqrt(n_obs)

    def find_cutoff(series, kind="acf"):
        s = series.dropna()
        n_obs = len(s)
        if n_obs < 10:
            return 1
        nlags = min(15, max(2, n_obs // 2))
        ci = get_ci_height(n_obs)
        vals = acf(s, nlags=nlags) if kind == "acf" else pacf(s, nlags=nlags, method="ywm")
        return next((i for i in range(1, len(vals)) if abs(vals[i]) < ci), 1)

    melt_df = df_shift.melt(id_vars="transect_id", var_name="year", value_name="shift")
    melt_df["year"] = melt_df["year"].apply(lambda x: int(str(x).split("_")[-1]))
    melt_df = melt_df.dropna(subset=["shift"])
    melt_df["date"] = pd.to_datetime(melt_df["year"], format="%Y")
    pivot_df = melt_df.pivot(index="date", columns="transect_id", values="shift").asfreq("YS")

    pqd_list = []
    for tid in pivot_df.columns:
        series = pivot_df[tid].dropna()
        if len(series) < min_obs:
            pqd_list.append((tid, np.nan, 1, np.nan))  # default d=1
            continue
        try:
            p = find_cutoff(series, "pacf")
            q = find_cutoff(series, "acf")
            d = 1  # fixed
            pqd_list.append((tid, p, d, q))
        except Exception:
            pqd_list.append((tid, np.nan, 1, np.nan))

    pqd_df = pd.DataFrame(pqd_list, columns=["transect_id", "p", "d", "q"])
    return pqd_df


# -------------------------
# Single-transect forecast
# -------------------------
def process_transect_safe_from_csv(transect_id, pivot_df, steps, n_years, pqd_df):
    """
    Fit ARIMA models on a single transect time-series using p,d,q from CSV.
    Produce up to three forecast variants: M1 full, M2 recent window, M3 rolling windows.
    Enforces that forecasts do not exceed the max observed shift for the transect.
    """

    def fit_and_forecast(series, p, d, q, steps_local, max_shift):
        if len(series.dropna()) < 2:
            raise ValueError("Not enough observations to fit ARIMA")

        model = ARIMA(series, order=(p, d, q)).fit()
        forecast = model.forecast(steps=steps_local).values

        # 🔹 NEW: enforce max shift constraint
        forecast = np.clip(forecast, a_min=None, a_max=max_shift)
        return forecast

    # Get p,d,q from CSV
    row = pqd_df.loc[pqd_df['transect_id'] == transect_id]
    if row.empty or row[['p', 'd', 'q']].isnull().any().any():
        return transect_id, None, None, None

    p_full, d_full, q_full = int(row['p'].values[0]), int(row['d'].values[0]), int(row['q'].values[0])
    series_full = pivot_df[transect_id].dropna()
    n = len(series_full)
    if n < 2:
        return transect_id, None, None, None

    # 🔹 NEW: Determine maximum observed shift
    max_shift = np.nanmax(series_full.values)

    m1 = m2 = m3 = None

    # --- M1: full series ---
    try:
        m1 = fit_and_forecast(series_full, p_full, d_full, q_full, steps, max_shift)
    except Exception:
        pass

    # --- M2: last n_years window ---
    if n_years and isinstance(n_years, int) and n_years >= 2 and n >= n_years:
        sub = series_full.iloc[-n_years:]
        try:
            m2 = fit_and_forecast(sub, p_full, d_full, q_full, steps, max_shift)
        except Exception:
            pass

    # --- M3: rolling windows ---
    fc_list = []
    k = 1
    while True:
        L = n // k
        if L < 2:
            break
        subL = series_full.iloc[-L:]
        try:
            m_temp = fit_and_forecast(subL, p_full, d_full, q_full, steps, max_shift)
            fc_list.append(m_temp)
        except Exception:
            pass
        k += 1
    if fc_list:
        m3 = np.mean(np.vstack(fc_list), axis=0)

    return transect_id, m1, m2, m3


# -------------------------
# Parallel forecasting with start_year & end_year
# -------------------------
def predict_shifts_parallel_safe(df_shift, steps=2, n_years=None, output_folder=None,
                                 min_obs=9, max_workers=None, start_year=None, end_year=None):
    """
    Run ARIMA forecasts in parallel using estimated p,d,q for each transect.
    Only considers data between start_year and end_year (inclusive).
    Clamps predictions to each transect's observed max shift.
    Returns dict of DataFrames: M1, M2, M3
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    # --- Filter df_shift for start_year and end_year ---
    def extract_year(col):
        return int(str(col).split("_")[-1])
    
    year_cols = [c for c in df_shift.columns if c.startswith("shift_")]
    if start_year is not None:
        year_cols = [c for c in year_cols if extract_year(c) >= start_year]
    if end_year is not None:
        year_cols = [c for c in year_cols if extract_year(c) <= end_year]
    
    filtered_cols = ["transect_id"] + year_cols
    df_shift_filtered = df_shift[filtered_cols].copy()
    
    # --- Pivot table ---
    melt_df = df_shift_filtered.melt(id_vars="transect_id", var_name="year", value_name="shift")
    melt_df["year"] = melt_df["year"].apply(lambda x: int(str(x).split("_")[-1]))
    melt_df = melt_df.dropna(subset=["shift"])
    melt_df["date"] = pd.to_datetime(melt_df["year"], format="%Y")
    pivot_df = melt_df.pivot(index="date", columns="transect_id", values="shift").asfreq("YS")

    last_year = pivot_df.index[-1].year
    forecast_years = [last_year + i + 1 for i in range(steps)]

    # --- Estimate ARIMA parameters ---
    pqd_df = estimate_arima_params(df_shift_filtered, min_obs=min_obs)

    # --- Parallel forecasts ---
    res_M1, res_M2, res_M3 = {}, {}, {}
    with ProcessPoolExecutor(max_workers=max_workers) as exe:
        futures = {
            exe.submit(process_transect_safe_from_csv, tid, pivot_df, steps, n_years, pqd_df): tid
            for tid in pivot_df.columns
        }
        for fut in as_completed(futures):
            tid, m1, m2, m3 = fut.result()
            if m1 is not None: res_M1[tid] = m1
            if m2 is not None: res_M2[tid] = m2
            if m3 is not None: res_M3[tid] = m3

    # --- Convert results to DataFrame ---
    def dict_to_df(res):
        if not res:
            return pd.DataFrame()
        out = pd.DataFrame.from_dict(
            res, orient="index",
            columns=[f"predicted_shift_{y}" for y in forecast_years]
        ).reset_index().rename(columns={"index": "transect_id"})
        out["transect_id"] = out["transect_id"].astype(int)
        return out

    df_m1, df_m2, df_m3 = map(dict_to_df, (res_M1, res_M2, res_M3))

    # --- Save CSV if folder provided ---
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)
        if not df_m1.empty: df_m1.to_csv(os.path.join(output_folder, "predicted_shift_M1.csv"), index=False)
        if not df_m2.empty: df_m2.to_csv(os.path.join(output_folder, "predicted_shift_M2.csv"), index=False)
        if not df_m3.empty: df_m3.to_csv(os.path.join(output_folder, "predicted_shift_M3.csv"), index=False)

    return {"M1": df_m1, "M2": df_m2, "M3": df_m3}

# -------------------------
# Form Map for Predicted Banklines
# Form Map for Predicted Banklines
import os
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import Point, LineString
from shapely.ops import nearest_points
import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points
import os

    
def form_map(
    df_preds_dict,
    transects_gdf,
    baseline_gdf,
    compiled_df,
    output_folder,
    side,
    outlier_threshold=5000,
):
    """
    Build predicted bankline shapefiles and Pred vs Actual comparisons,
    adding error metrics: Harmonic Mean Relative Error, Median Abs Error, SMAPE.
    """

    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import geopandas as gpd
    from shapely.geometry import LineString, Point
    from shapely.ops import nearest_points

    os.makedirs(output_folder, exist_ok=True)

    # -------------------------------
    # Normalize IDs / columns
    # -------------------------------
    if "Transect ID" in transects_gdf.columns and "transect_id" not in transects_gdf.columns:
        transects_gdf = transects_gdf.rename(columns={"Transect ID": "transect_id"})
    if "TransectID" in compiled_df.columns and "transect_id" not in compiled_df.columns:
        compiled_df = compiled_df.rename(columns={"TransectID": "transect_id"})

    if "transect_id" not in transects_gdf.columns:
        transects_gdf = transects_gdf.copy()
        transects_gdf["transect_id"] = range(1, len(transects_gdf) + 1)

    # Match CRS
    if baseline_gdf.crs != transects_gdf.crs:
        baseline_gdf = baseline_gdf.to_crs(transects_gdf.crs)

    transects_gdf = transects_gdf.sort_values("transect_id").reset_index(drop=True)
    baseline_union = baseline_gdf.geometry.unary_union

    # -------------------------------
    # Extract available actual and predicted years
    # -------------------------------
    shift_cols = [c for c in compiled_df.columns if c.startswith("shift_")]
    actual_years = sorted(int(c.split("_")[-1]) for c in shift_cols) if shift_cols else []

    pred_years_all = sorted({
        int(c.split("_")[-1])
        for df in df_preds_dict.values()
        if df is not None and not df.empty
        for c in df.columns
        if c.startswith("predicted_shift_")
    })

    years_to_check = sorted(set(actual_years).intersection(pred_years_all))
    print(f"🔎 Years with both predictions and actuals: {years_to_check}")

    if not years_to_check:
        print("⚠ No overlapping years between predictions and actuals.")
        return

    # -------------------------------
    # Helper functions
    # -------------------------------
    def intersection_point_on_transect(tran, baseline):
        inter = tran.intersection(baseline)
        if inter.is_empty:
            inter_on_tran, _ = nearest_points(tran, baseline)
            return inter_on_tran
        if isinstance(inter, Point):
            return inter
        pts = [g for g in getattr(inter, "geoms", []) if isinstance(g, Point)]
        if pts:
            start_pt = Point(list(tran.coords)[0])
            return min(pts, key=lambda p: p.distance(start_pt))
        inter_on_tran, _ = nearest_points(tran, baseline)
        return inter_on_tran

    def build_predicted_line(df_pred, year):
        col = f"predicted_shift_{year}"
        if col not in df_pred.columns:
            return None, None
        pts, used_tids = [], []
        for _, row in transects_gdf.iterrows():
            tid = int(row["transect_id"])
            tran = row.geometry
            cell = df_pred.loc[df_pred["transect_id"] == tid, col]
            if cell.empty or pd.isna(cell.iloc[0]):
                continue
            shift_val = float(cell.iloc[0])
            if abs(shift_val) > outlier_threshold:
                continue
            inter = intersection_point_on_transect(tran, baseline_union)
            s0 = tran.project(inter)
            target_s = max(0.0, min(tran.length, s0 + shift_val))
            pts.append(tran.interpolate(target_s))
            used_tids.append(tid)
        if len(pts) < 2:
            return None, None
        return LineString(pts), used_tids

    def harmonic_mean_positive(arr):
        arr = np.asarray([x for x in arr if np.isfinite(x) and x > 0])
        if arr.size == 0:
            return np.nan
        return arr.size / np.sum(1.0 / arr)

    def smape(y_true, y_pred):
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
        mask = denom != 0
        return np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100 if np.any(mask) else np.nan

    # -------------------------------
    # Metric summary table
    # -------------------------------
    metrics_list = []

    # -------------------------------
    # Iterate through models
    # -------------------------------
    for model_tag, df_pred in df_preds_dict.items():
        if df_pred is None or df_pred.empty:
            print(f"⚠ {model_tag} empty, skipping.")
            continue

        df_pred = df_pred.copy()
        df_pred["transect_id"] = df_pred["transect_id"].astype(int)

        # ---------------------------------------------------
        # ✅ NEW: Create shapefiles & plots for predicted banklines
        # ---------------------------------------------------
        pred_cols = [c for c in df_pred.columns if c.startswith("predicted_shift_")]
        for col in pred_cols:
            year = int(col.split("_")[-1])
            predicted_points = []

            for _, row in transects_gdf.iterrows():
                tid = int(row["transect_id"])
                tran = row.geometry

                inter = tran.intersection(baseline_union)
                if inter.is_empty:
                    inter_on_tran, _ = nearest_points(tran, baseline_union)
                    inter = inter_on_tran

                if inter.geom_type in ('MultiPoint', 'GeometryCollection'):
                    pts = [g for g in getattr(inter, 'geoms', []) if isinstance(g, Point)]
                    if not pts:
                        inter_on_tran, _ = nearest_points(tran, baseline_union)
                        inter = inter_on_tran
                    else:
                        start_pt = Point(list(tran.coords)[0])
                        inter = min(pts, key=lambda p: p.distance(start_pt))

                if not isinstance(inter, Point):
                    inter_on_tran, _ = nearest_points(tran, baseline_union)
                    inter = inter_on_tran

                cell = df_pred.loc[df_pred["transect_id"] == tid, col]
                if cell.empty or pd.isna(cell.iloc[0]):
                    continue
                shift_val = float(cell.iloc[0])

                s0 = tran.project(inter)
                target_s = max(0.0, min(tran.length, s0 + shift_val))
                predicted_point = tran.interpolate(target_s)
                predicted_points.append(predicted_point)

            if not predicted_points:
                print(f"⚠️ No predicted points for {year}{side} in {model_tag}; skipping shapefile.")
                continue

            line = LineString(predicted_points)
            gdf_out = gpd.GeoDataFrame({'year': [year], 'side': [side], 'model': [model_tag]},
                                       geometry=[line], crs=transects_gdf.crs)

            shp_name = f"predicted_bankline_{year}{side}_{model_tag}.shp"
            out_path = os.path.join(output_folder, shp_name)
            gdf_out.to_file(out_path)
            print(f"✅ Saved {out_path}")

            # Save plot PNG for this model-year
            fig, ax = plt.subplots(figsize=(8, 6))
            baseline_gdf.plot(ax=ax, linewidth=0.8, label=f"Baseline {side}")
            transects_gdf.plot(ax=ax, linewidth=0.6, alpha=0.6, label="Transects")
            gdf_out.plot(ax=ax, linewidth=1, color="red", label=f"Predicted {year}{side} ({model_tag})")
            plt.legend()
            plt.title(f"Predicted Bankline {year}{side} ({model_tag})")
            plt.xlabel("Easting")
            plt.ylabel("Northing")
            plt.grid(True, linestyle="--", alpha=0.4)
            png_path = os.path.join(output_folder, f"predicted_bankline_{year}{side}_{model_tag}.png")
            plt.savefig(png_path, dpi=300)
            plt.close()
            print(f"✅ Plot saved: {png_path}")

                        # --- NEW: Predicted vs Actual vs Baseline plot (add-only) ---
            actual_shp = os.path.join(output_folder, f"{year}{side}.shp")
            if os.path.exists(actual_shp):
                actual_gdf = gpd.read_file(actual_shp)
                # Match CRS with transects/baseline for plotting
                if actual_gdf.crs != transects_gdf.crs:
                    actual_gdf = actual_gdf.to_crs(transects_gdf.crs)

                fig, ax = plt.subplots(figsize=(8, 6))
                # Baseline + transects for context
               # baseline_gdf.plot(ax=ax, linewidth=1.2, color="black", label=f"Baseline {side}")
                transects_gdf.plot(ax=ax, linewidth=0.6, alpha=0.3, label="Transects")
                # Actual for that year
                actual_gdf.plot(ax=ax, linewidth=1,color="black", label=f"Actual {year}{side}")
                # Predicted line we just built (gdf_out)
                gdf_out.plot(ax=ax, linewidth=1,color="red", label=f"Predicted {year}{side} ({model_tag})")

                plt.legend()
                plt.title(f"Predicted vs Actual Bankline {year}{side} ({model_tag})")
                plt.xlabel("Easting")
                plt.ylabel("Northing")
                plt.grid(True, linestyle="--", alpha=0.4)
                png_path2 = os.path.join(
                    output_folder,
                    f"predicted_vs_actual_bankline_{model_tag}_{year}{side}.png"
                )
                plt.savefig(png_path2, dpi=300)
                plt.close()
                print(f"✅ Predicted vs Actual plot saved: {png_path2}")
            else:
                print(f"⚠️ Actual bankline shapefile not found: {actual_shp}")


        # ---------------------------------------------------
        # Continue with metric computation (unchanged)
        # ---------------------------------------------------
        for year in years_to_check:
            actual_col = f"shift_{year}"
            pred_col = f"predicted_shift_{year}"
            if actual_col not in compiled_df.columns or pred_col not in df_pred.columns:
                continue

            j = pd.merge(
                df_pred[["transect_id", pred_col]],
                compiled_df[["transect_id", actual_col]],
                on="transect_id",
                how="inner",
            ).dropna()

            j = j[
                (j[pred_col].abs() <= outlier_threshold)
                & (j[actual_col].abs() <= outlier_threshold)
            ]
            if j.empty:
                continue

            # --- Calculate Metrics ---
            rel_err = [abs(r[pred_col] - r[actual_col]) / abs(r[actual_col])
                       for _, r in j.iterrows() if abs(r[actual_col]) > 0]
            hm_err = harmonic_mean_positive(rel_err)
            medae = np.median(np.abs(j[pred_col] - j[actual_col]))
            smape_val = smape(j[actual_col], j[pred_col])

            metrics_list.append({
                "Model": model_tag,
                "Year": year,
                "Side": side,
                "HM_RelError": hm_err,
                "MedAE": medae,
                "SMAPE(%)": smape_val,
                "N": len(j)
            })

            # --- Plot Pred vs Actual ---
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(j["transect_id"], j[actual_col], marker="o", label=f"Actual {year}")
            ax.plot(j["transect_id"], j[pred_col], marker="o", label=f"Predicted {year} ({model_tag})")
            ax.axhline(0, linewidth=1, linestyle="--", color="black")
            ax.set_xlabel("Transect ID")
            ax.set_ylabel("Shift (m)")
            ttl = (
                f"{model_tag} {year}{side} | "
                f"HM={hm_err:.4f}, MedAE={medae:.2f}, SMAPE={smape_val:.2f}%"
            )
            ax.set_title(ttl)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend()
            plt.tight_layout()

            out_png = os.path.join(output_folder, f"pred_vs_actual_shift_{model_tag}_{year}{side}.png")
            plt.savefig(out_png, dpi=300)
            plt.close()
            print(f"✅ Saved plot with metrics: {out_png}")

    # -------------------------------
    # Save metrics CSV
    # -------------------------------
    if metrics_list:
        metrics_df = pd.DataFrame(metrics_list)
        csv_path = os.path.join(output_folder, f"metrics_summary_{side}.csv")
        metrics_df.to_csv(csv_path, index=False)
        print(f"✅ Metrics summary saved to {csv_path}")
    else:
        print("⚠ No valid predictions/actuals to compute metrics.")




def main():
    import os, shutil, geopandas as gpd
    from multiprocessing import set_start_method
    try:
        set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    input_folder   = r"C:\Users\dewan\OneDrive\Desktop\Input_Data_Saparated\Input_Data_Saparated"
    output_folder  = r"C:\Users\dewan\OneDrive\Desktop\4_NNN"
    spacing        = 500
    reference_year = 1991
    side           = "R"
    forecast_steps = 2
    n_years_value  = 10
    startYear      = 1991
    endYear        = 2019

    os.makedirs(output_folder, exist_ok=True)

    print("\n🔹 Step 1: Processing river folder…")
    folder = process_river_folder(input_folder, spacing=spacing, start_year=startYear, end_year=endYear)

    for shp in os.listdir(folder):
        if shp.lower().endswith(".shp") and (shp.endswith("L.shp") or shp.endswith("R.shp") or shp == "transects.shp"):
            base = os.path.splitext(shp)[0]
            for ext in [".shp", ".shx", ".dbf", ".prj", ".cpg"]:
                src = os.path.join(folder, base + ext)
                dst = os.path.join(output_folder, base + ext)
                if os.path.exists(src):
                    shutil.copy2(src, dst)

    print("\n🔹 Step 2: Calculating shifts with adaptive polynomial interpolation…")

    compiled_df, orders_df = calculate_shift_filled(
        folder_path=output_folder,
        reference_year=str(reference_year),
        side=side,
        max_order=5
    )

    # Save interpolated shifts
    shift_csv = os.path.join(output_folder, f"shifts_{side}.csv")
    compiled_df.to_csv(shift_csv, index=False)
    print(f"✅ Interpolated shift data saved to: {shift_csv}")

    # Save per-year polynomial orders (NaN where no interpolation was done)
    order_csv = os.path.join(output_folder, f"poly_order_{side}.csv")
    orders_df.to_csv(order_csv, index=False)
    print(f"✅ Polynomial order per-year data saved to: {order_csv}")

    plot_shift_vs_year(compiled_df, output_folder, start_year=startYear, end_year=endYear)

    print("\n🔹 Step 3: ARIMA forecasts…")
    preds = predict_shifts_parallel_safe(
        compiled_df,
        steps=forecast_steps,
        n_years=n_years_value,
        output_folder=output_folder,
        start_year=startYear,
        end_year=endYear
    )

    print("\n🔹 Step 4: Generating predicted banklines and comparison plots…")
    transects_gdf = gpd.read_file(os.path.join(output_folder, "transects.shp"))
    baseline_gdf  = gpd.read_file(os.path.join(output_folder, f"{reference_year}{side}.shp"))

    form_map(
        df_preds_dict=preds,
        transects_gdf=transects_gdf,
        baseline_gdf=baseline_gdf,
        compiled_df=compiled_df,
        output_folder=output_folder,
        side=side,
        outlier_threshold=5000
    )

    print("\n✅ All steps completed successfully.")


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()


