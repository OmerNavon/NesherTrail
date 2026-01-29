# -*- coding: utf-8 -*-
"""
Appendix: Script used to calculate an “optimal” hiking trail using GIS least-cost path analysis.

What this script does (research-level explanation)
- It finds one recommended trail line between a start point (StartingPoint) and an end point (EinHanan).
- The recommendation is based on a cost model: every raster cell gets a “difficulty cost”.
- The algorithm then chooses the path with the lowest total accumulated cost.

Main planning ideas translated into GIS rules
1) Stay inside the study area:
   - All calculations are masked to the polygon AreaToAnalyse.
   - This means the algorithm cannot “travel” outside the research boundary.

2) Avoid steep slopes (comfort):
   - Slope is derived from the DEM.
   - Steeper slopes get much higher cost (strong penalties).

3) Prefer being near the creek / stream corridor:
   - Cells close to streams get slightly lower cost (an attraction effect).

4) Never cross streams:
   - Streams are converted to a raster barrier (using a small buffer around them).
   - The least-cost algorithm is not allowed to pass through barrier cells.

5) Make the trail look natural:
   - The cost surface is smoothed so the solution is not an unrealistically “sharp” or overly straight line.

Outputs saved to the workspace
- OptimalTrail: the resulting 2D polyline
- OptimalTrail3D: the same line with elevation (Z) taken from the DEM
- TrailProfilePoints: points sampled along the line (distance + elevation)
- TrailProfilePoints.csv: exported table for plotting an elevation profile

Assumptions
- Spatial Analyst and 3D Analyst extensions are available.
"""

import os
import sys
import logging
import traceback
import arcpy
from arcpy.sa import (
    Fill,
    FlowDirection,
    FlowAccumulation,
    Slope,
    Con,
    IsNull,
    FocalStatistics,
    NbrCircle,
    Power,
    EucDistance,
    DistanceAccumulation,
    OptimalPathAsLine,
    ExtractValuesToPoints,
)

# ============================================================
# Logging
# (This prints progress messages so we can follow the workflow.)
# ============================================================

logs = logging.getLogger("optimal_trail")
logs.setLevel(logging.INFO)
if not logs.handlers:
    h = logging.StreamHandler(stream=sys.stdout)
    h.setLevel(logging.INFO)
    h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logs.addHandler(h)


def _gp_msg(level: str, text: str) -> None:
    """Also write messages into ArcGIS Pro geoprocessing pane (if running inside Pro)."""
    try:
        if level == "info":
            arcpy.AddMessage(text)
        elif level == "warning":
            arcpy.AddWarning(text)
        else:
            arcpy.AddError(text)
    except Exception:
        pass


def info(text: str) -> None:
    logs.info(text)
    _gp_msg("info", text)


def warn(text: str) -> None:
    logs.warning(text)
    _gp_msg("warning", text)


def fail(text: str) -> None:
    logs.error(text)
    _gp_msg("error", text)
    raise RuntimeError(text)


# ============================================================
# Parameters (the “research knobs”)
# These define the behavior of the cost model.
# ============================================================

# Study area boundary (polygon). The trail is forced to stay inside it.
AREA_POLY_NAME = "AreaToAnalyse"

# If an existing stream layer is available, we use it.
# If not, the script derives streams from the DEM (hydrology steps).
STREAMS_NAME = "Streams"
USE_EXISTING_STREAMS_IF_FOUND = True

# Comfort thresholds for slope (percent rise).
# These values control when slope starts to become “uncomfortable”.
GENTLE_SLOPE_PCT = 6.0
MAX_COMFORT_SLOPE_PCT = 12.0
HARD_SLOPE_PCT = 20.0

# How strongly steep slopes are penalized.
SLOPE_MID_POWER = 2.0
SLOPE_HIGH_POWER = 3.0
MID_PENALTY = 10.0
HIGH_PENALTY = 2000.0
VERY_HIGH_PENALTY = 200000.0

# Stream derivation settings (only used if no Streams layer exists).
STREAM_THRESHOLD_CELLS = 2500
STREAM_THRESHOLD_ITERS = 10
STREAM_START_FRACTION_OF_MAX = 0.01
STREAM_MIN_THRESHOLD = 1

# Stream “barrier” and “attraction” distances (meters).
# - Barrier: the trail is not allowed to enter this buffered band around streams.
# - Attraction: within this distance, cost is slightly reduced to prefer being near the corridor.
STREAM_BARRIER_BUFFER_M = 8.0
STREAM_ATTRACT_DISTANCE_M = 120.0
STREAM_ATTRACT_MIN_FACTOR = 0.70

# Smoothing parameters:
# These reduce sharp cost changes and encourage a more natural line.
SLOPE_SMOOTH_RADIUS_CELLS = 2
COST_SMOOTH_RADIUS_CELLS = 2
COST_SMOOTH_WEIGHT = 0.35

# Elevation profile sampling interval (meters).
PROFILE_SAMPLE_INTERVAL_M = 10.0

# Input dataset names expected in the ArcGIS project / workspace.
DEM_NAME = "DEM"
START_NAME = "StartingPoint"
END_NAME = "EinHanan"

# Output dataset names.
OUT_TRAIL_FC = "OptimalTrail"
OUT_TRAIL_3D_FC = "OptimalTrail3D"
OUT_PROFILE_POINTS_FC = "TrailProfilePoints"

# Prefix for temporary outputs created by the script.
TMP_PREFIX = "tmp_OT_"


# ============================================================
# Helper functions
# (Technical utilities: find layers, delete temp data, export tables, etc.)
# ============================================================

def safe_delete(path: str) -> None:
    """Delete a dataset if it exists. Used to avoid conflicts between runs."""
    try:
        if path and arcpy.Exists(path):
            arcpy.management.Delete(path)
    except Exception:
        pass


def ensure_dir(path: str) -> None:
    """Create a folder if needed (used for temporary raster files)."""
    os.makedirs(path, exist_ok=True)


def get_workspace() -> str:
    """
    Decide where to save outputs:
    - If env.workspace is set, use it.
    - Otherwise use the project's default geodatabase.
    - If running standalone, use scratchGDB.
    """
    ws = arcpy.env.workspace
    if ws:
        return ws
    try:
        aprx = arcpy.mp.ArcGISProject("CURRENT")
        if aprx and aprx.defaultGeodatabase:
            return aprx.defaultGeodatabase
    except Exception:
        pass
    return arcpy.env.scratchGDB


def resolve_dataset_by_name(name: str) -> str:
    """
    Find a dataset by name:
    - If it already exists as a path, return it.
    - Otherwise check workspace/name.
    - Otherwise search ArcGIS Pro layers by layer name.
    """
    if not name:
        return ""
    if arcpy.Exists(name):
        return name
    ws = arcpy.env.workspace
    if ws:
        p = os.path.join(ws, name)
        if arcpy.Exists(p):
            return p
    try:
        aprx = arcpy.mp.ArcGISProject("CURRENT")
        for m in aprx.listMaps():
            for lyr in m.listLayers():
                if lyr.name == name and (lyr.isRasterLayer or lyr.isFeatureLayer):
                    return lyr.dataSource
    except Exception:
        pass
    return ""


def raster_prop(ras: str, prop: str) -> float:
    """Read a raster property (e.g., MAXIMUM)."""
    val = arcpy.management.GetRasterProperties(ras, prop).getOutput(0)
    try:
        return float(val)
    except Exception:
        return 0.0


def calculate_stats(ras_path: str) -> None:
    """
    Calculate raster statistics.
    This helps some ArcGIS tools behave consistently (especially after raster creation).
    """
    try:
        if ras_path and arcpy.Exists(ras_path):
            arcpy.management.CalculateStatistics(ras_path)
    except Exception as ex:
        warn(f"CalculateStatistics failed for {ras_path}: {ex}")


def export_profile_csv(profile_points_fc: str, workspace: str, out_name: str = "TrailProfilePoints.csv") -> str:
    """
    Export the profile points table as CSV.
    Researchers can use this for plotting the elevation profile.
    """
    out_folder = os.path.dirname(workspace) if workspace.lower().endswith(".gdb") else workspace
    csv_path = os.path.join(out_folder, out_name)
    try:
        if os.path.exists(csv_path):
            os.remove(csv_path)
    except Exception:
        pass
    arcpy.conversion.TableToTable(profile_points_fc, out_folder, out_name)
    return csv_path


def single_point_geometry(point_fc: str) -> "arcpy.PointGeometry":
    """Read the geometry of the first point in a point layer (used for start/end)."""
    desc = arcpy.Describe(point_fc)
    if desc.shapeType.lower() != "point":
        fail(f"{point_fc} is not a point feature layer.")
    cnt = int(arcpy.management.GetCount(point_fc).getOutput(0))
    if cnt < 1:
        fail(f"{point_fc} contains no points.")
    with arcpy.da.SearchCursor(point_fc, ["SHAPE@"]) as cur:
        for (geom,) in cur:
            return geom
    fail(f"Failed to read geometry from {point_fc}.")


def ensure_trail_direction_start_to_end(trail_fc: str, start_pt_fc: str) -> None:
    """
    Ensure the output line is oriented from Start → End.
    This matters because later we sample profile points and want distance (chainage) to start at the start point.
    """
    start_geom = single_point_geometry(start_pt_fc)
    start_pt = start_geom.firstPoint
    oid_field = arcpy.Describe(trail_fc).OIDFieldName

    with arcpy.da.UpdateCursor(trail_fc, [oid_field, "SHAPE@"]) as ucur:
        for oid, shape in ucur:
            if shape is None:
                continue
            first = shape.firstPoint
            last = shape.lastPoint
            d_first = arcpy.PointGeometry(first, shape.spatialReference).distanceTo(
                arcpy.PointGeometry(start_pt, shape.spatialReference)
            )
            d_last = arcpy.PointGeometry(last, shape.spatialReference).distanceTo(
                arcpy.PointGeometry(start_pt, shape.spatialReference)
            )
            if d_last < d_first:
                ucur.updateRow([oid, shape.reverseOrientation()])


def delete_previous_tmp(prefix: str, ws_gdb: str, scratch_gdb: str, tmp_raster_dir: str) -> None:
    """
    Remove temporary datasets from previous runs.
    This keeps the workspace clean and prevents confusion with older temp outputs.
    """
    def _cleanup_gdb(gdb_path: str) -> None:
        if not gdb_path or not arcpy.Exists(gdb_path):
            return
        old_ws = arcpy.env.workspace
        try:
            arcpy.env.workspace = gdb_path
            for fc in arcpy.ListFeatureClasses(f"{prefix}*") or []:
                safe_delete(os.path.join(gdb_path, fc))
            for tb in arcpy.ListTables(f"{prefix}*") or []:
                safe_delete(os.path.join(gdb_path, tb))
            for ras in arcpy.ListRasters(f"{prefix}*") or []:
                safe_delete(os.path.join(gdb_path, ras))
        finally:
            arcpy.env.workspace = old_ws

    _cleanup_gdb(ws_gdb)
    _cleanup_gdb(scratch_gdb)

    if tmp_raster_dir and os.path.isdir(tmp_raster_dir):
        for fn in os.listdir(tmp_raster_dir):
            if fn.startswith(prefix):
                try:
                    os.remove(os.path.join(tmp_raster_dir, fn))
                except Exception:
                    pass


def project_streams_to_dem_sr(streams_fc: str, dem_sr: "arcpy.SpatialReference", scratch_gdb: str, out_name: str) -> str:
    """
    If the streams layer is in a different coordinate system than the DEM,
    we re-project it to match the DEM. This prevents distance errors.
    """
    try:
        s_sr = arcpy.Describe(streams_fc).spatialReference
    except Exception:
        return streams_fc

    try:
        if s_sr and dem_sr and s_sr.factoryCode and dem_sr.factoryCode and (s_sr.factoryCode == dem_sr.factoryCode):
            return streams_fc
    except Exception:
        pass

    out_fc = os.path.join(scratch_gdb, out_name)
    safe_delete(out_fc)
    info(f"Projecting streams to DEM spatial reference -> {out_fc}")
    arcpy.management.Project(streams_fc, out_fc, dem_sr)
    return out_fc


def assert_points_inside_area(area_fc: str, start_fc: str, end_fc: str) -> None:
    """
    Sanity check:
    The start and end points must be inside the study area polygon.
    Because we apply a raster mask, points outside would break the analysis.
    """
    lyr_area = "lyr_area_tmp"
    lyr_start = "lyr_start_tmp"
    lyr_end = "lyr_end_tmp"
    try:
        arcpy.management.MakeFeatureLayer(area_fc, lyr_area)
        arcpy.management.MakeFeatureLayer(start_fc, lyr_start)
        arcpy.management.MakeFeatureLayer(end_fc, lyr_end)

        arcpy.management.SelectLayerByLocation(lyr_start, "WITHIN", lyr_area, selection_type="NEW_SELECTION")
        c1 = int(arcpy.management.GetCount(lyr_start).getOutput(0))

        arcpy.management.SelectLayerByLocation(lyr_end, "WITHIN", lyr_area, selection_type="NEW_SELECTION")
        c2 = int(arcpy.management.GetCount(lyr_end).getOutput(0))

        if c1 < 1:
            fail("StartingPoint is not within AreaToAnalyse.")
        if c2 < 1:
            fail("EinHanan is not within AreaToAnalyse.")
    finally:
        for lyr in (lyr_start, lyr_end, lyr_area):
            try:
                if arcpy.Exists(lyr):
                    arcpy.management.Delete(lyr)
            except Exception:
                pass


def build_stream_raster_nonempty(flow_acc: str, dem: str, out_stream_nd_tif: str) -> int:
    """
    If streams are derived from DEM:
    - We create a stream raster by thresholding FlowAccumulation.
    - If the threshold is too high, we get no stream cells (ALLNODATA).
    - This function gradually lowers the threshold until we get a non-empty stream raster.
    """
    max_acc = raster_prop(flow_acc, "MAXIMUM")
    if max_acc <= 0:
        fail("FlowAccumulation MAXIMUM <= 0. Hydrology may have failed or DEM may be invalid.")

    thr = int(STREAM_THRESHOLD_CELLS) if STREAM_THRESHOLD_CELLS and STREAM_THRESHOLD_CELLS > 0 else int(max_acc * STREAM_START_FRACTION_OF_MAX)
    thr = max(STREAM_MIN_THRESHOLD, thr)

    info(f"Stream extraction: start threshold={thr} (max flowacc={max_acc:.2f})")

    for i in range(STREAM_THRESHOLD_ITERS):
        try:
            if os.path.exists(out_stream_nd_tif):
                os.remove(out_stream_nd_tif)
        except Exception:
            pass

        Con((arcpy.Raster(flow_acc) >= thr) & (~IsNull(arcpy.Raster(dem))), 1).save(out_stream_nd_tif)

        all_nodata = int(raster_prop(out_stream_nd_tif, "ALLNODATA"))
        info(f"  stream threshold try {i+1}/{STREAM_THRESHOLD_ITERS}: thr={thr} -> ALLNODATA={all_nodata}")

        if all_nodata == 0:
            return thr

        thr = max(STREAM_MIN_THRESHOLD, thr // 2)

    fail("Could not extract any stream cells (stream raster remained ALLNODATA).")
    return thr


# ============================================================
# Main workflow (the method, step by step)
# ============================================================

def main() -> None:
    # Extensions needed for raster cost analysis and 3D interpolation
    arcpy.CheckOutExtension("Spatial")
    arcpy.CheckOutExtension("3D")

    original_env_ws = arcpy.env.workspace
    original_env_mask = getattr(arcpy.env, "mask", None)

    try:
        # ------------------------------------------------------------
        # Step 0 — Setup
        # ------------------------------------------------------------
        ws = get_workspace()
        scratch_gdb = arcpy.env.scratchGDB

        # Temporary rasters are stored in a folder (TIF files) near the workspace
        base_folder = os.path.dirname(ws) if ws.lower().endswith(".gdb") else ws
        tmp_raster_dir = os.path.join(base_folder, "_ot_tmp_rasters")
        ensure_dir(tmp_raster_dir)

        info(f"Cleaning previous temp datasets (prefix='{TMP_PREFIX}') ...")
        delete_previous_tmp(TMP_PREFIX, ws, scratch_gdb, tmp_raster_dir)

        arcpy.env.workspace = ws
        arcpy.env.overwriteOutput = True
        arcpy.env.parallelProcessingFactor = "100%"

        # ------------------------------------------------------------
        # Step 1 — Load research inputs (DEM, start, end, study area)
        # ------------------------------------------------------------
        dem = resolve_dataset_by_name(DEM_NAME)
        start_fc = resolve_dataset_by_name(START_NAME)
        end_fc = resolve_dataset_by_name(END_NAME)
        area_fc = resolve_dataset_by_name(AREA_POLY_NAME)

        if not dem:
            fail(f"Could not find DEM raster named '{DEM_NAME}'.")
        if not start_fc:
            fail(f"Could not find start point named '{START_NAME}'.")
        if not end_fc:
            fail(f"Could not find end point named '{END_NAME}'.")
        if not area_fc:
            fail(f"Could not find area polygon named '{AREA_POLY_NAME}'.")

        if arcpy.Describe(area_fc).shapeType.lower() != "polygon":
            fail(f"{AREA_POLY_NAME} is not a polygon feature layer.")

        # Align all raster analysis to the DEM (cell size, extent, snapping)
        dem_sr = arcpy.Describe(dem).spatialReference
        arcpy.env.snapRaster = dem
        arcpy.env.cellSize = dem
        arcpy.env.extent = dem
        arcpy.env.outputCoordinateSystem = dem_sr

        # Critical research rule:
        # mask = study area polygon → all derived rasters exist only inside the study area
        arcpy.env.mask = area_fc

        # Validate that both points are inside the study area
        assert_points_inside_area(area_fc, start_fc, end_fc)

        info(f"Workspace: {ws}")
        info(f"Study area: {area_fc}")
        info(f"DEM: {dem}")
        info(f"Start: {start_fc}")
        info(f"End: {end_fc}")

        # Output paths
        out_trail = os.path.join(ws, OUT_TRAIL_FC)
        out_trail_3d = os.path.join(ws, OUT_TRAIL_3D_FC)
        out_profile_points = os.path.join(ws, OUT_PROFILE_POINTS_FC)

        safe_delete(out_trail)
        safe_delete(out_trail_3d)
        safe_delete(out_profile_points)

        # Temp file builders
        def tif(name: str) -> str:
            return os.path.join(tmp_raster_dir, f"{TMP_PREFIX}{name}.tif")

        def gdb_fc(name: str) -> str:
            return os.path.join(scratch_gdb, f"{TMP_PREFIX}{name}")

        # Temporary raster outputs used internally in the method
        fill_dem = tif("FillDEM")
        flow_dir = tif("FlowDir")
        flow_acc = tif("FlowAcc")
        stream_nd = tif("StreamND")     # derived streams raster (if needed)
        stream_dist = tif("StreamDist") # distance to streams raster
        barrier_ras = tif("StreamBarrier")
        slope_pct = tif("SlopePct")
        slope_sm = tif("SlopeSmooth")
        cost_raw = tif("CostRaw")
        cost_smooth = tif("CostSmooth")
        cost_final = tif("CostFinal")
        distacc_ras = tif("DistAccum")
        backdir_ras = tif("BackDir")

        profile_raw_pts = gdb_fc("ProfilePtsRaw")
        streams_proj_fc = gdb_fc("StreamsProj")

        # ------------------------------------------------------------
        # Step 2 — Define the stream layer (given or derived)
        # ------------------------------------------------------------
        streams_fc = ""
        if USE_EXISTING_STREAMS_IF_FOUND and STREAMS_NAME:
            streams_fc = resolve_dataset_by_name(STREAMS_NAME)
            if streams_fc:
                info(f"Using existing streams layer: {streams_fc}")
            else:
                info(f"No streams layer found by name '{STREAMS_NAME}'. Deriving streams from DEM...")

        if streams_fc:
            # If streams exist, ensure they match DEM coordinate system
            stream_source_for_distance = project_streams_to_dem_sr(
                streams_fc, dem_sr, scratch_gdb, os.path.basename(streams_proj_fc)
            )
        else:
            # If no stream layer exists, derive streams from hydrology:
            # 1) Fill sinks
            # 2) Flow direction
            # 3) Flow accumulation
            # 4) Threshold flow accumulation to define stream cells
            info("Filling sinks in DEM (hydrology preprocessing)...")
            Fill(dem).save(fill_dem)

            info("Computing flow direction...")
            FlowDirection(fill_dem, "NORMAL").save(flow_dir)

            info("Computing flow accumulation...")
            FlowAccumulation(flow_dir).save(flow_acc)

            info("Extracting a non-empty stream raster from flow accumulation...")
            chosen_thr = build_stream_raster_nonempty(flow_acc, dem, stream_nd)
            info(f"Derived stream threshold used: {chosen_thr}")

            stream_source_for_distance = stream_nd

        # ------------------------------------------------------------
        # Step 3 — Convert streams to two rasters:
        # (A) distance-to-stream for attraction
        # (B) barrier band for “no crossing”
        # ------------------------------------------------------------
        info("Computing Euclidean distance to streams (inside study area)...")
        EucDistance(stream_source_for_distance).save(stream_dist)

        info("Creating stream barrier raster (no crossing inside buffer)...")
        Con(arcpy.Raster(stream_dist) <= STREAM_BARRIER_BUFFER_M, 1).save(barrier_ras)

        # ------------------------------------------------------------
        # Step 4 — Build the cost surface (this is the core of the method)
        # ------------------------------------------------------------
        # 4.1 Slope cost: steep slopes become expensive
        info("Deriving slope from DEM (percent rise)...")
        Slope(dem, "PERCENT_RISE").save(slope_pct)

        info("Smoothing slope (to avoid noisy micro-variations)...")
        FocalStatistics(
            in_raster=slope_pct,
            neighborhood=NbrCircle(SLOPE_SMOOTH_RADIUS_CELLS, "CELL"),
            statistics_type="MEAN",
            ignore_nodata="DATA"
        ).save(slope_sm)

        info("Building slope-based cost (strong penalties for steep terrain)...")
        s = arcpy.Raster(slope_sm)

        # Piecewise cost:
        # - gentle: ~1
        # - moderate: increasing penalty
        # - steep: very large penalty (discourages strongly)
        slope_cost = Con(
            s <= GENTLE_SLOPE_PCT,
            1.0,
            Con(
                s <= MAX_COMFORT_SLOPE_PCT,
                1.0 + MID_PENALTY * Power(
                    (s - GENTLE_SLOPE_PCT) / max(1e-9, (MAX_COMFORT_SLOPE_PCT - GENTLE_SLOPE_PCT)),
                    SLOPE_MID_POWER
                ),
                Con(
                    s <= HARD_SLOPE_PCT,
                    1.0 + MID_PENALTY + HIGH_PENALTY * Power(
                        (s - MAX_COMFORT_SLOPE_PCT) / max(1e-9, (HARD_SLOPE_PCT - MAX_COMFORT_SLOPE_PCT)),
                        SLOPE_HIGH_POWER
                    ),
                    VERY_HIGH_PENALTY + (s - HARD_SLOPE_PCT) * VERY_HIGH_PENALTY
                )
            )
        )

        # 4.2 Stream attraction: slightly reduce cost near streams (but not within the barrier buffer)
        info("Applying near-stream attraction (lower cost near streams)...")
        d = arcpy.Raster(stream_dist)
        near_factor = Con(
            d <= STREAM_ATTRACT_DISTANCE_M,
            STREAM_ATTRACT_MIN_FACTOR + (d / max(1e-9, STREAM_ATTRACT_DISTANCE_M)) * (1.0 - STREAM_ATTRACT_MIN_FACTOR),
            1.0
        )

        (slope_cost * near_factor).save(cost_raw)

        # 4.3 Cost smoothing: encourages a more natural-looking line
        info("Smoothing the cost surface to encourage natural curvature...")
        FocalStatistics(
            in_raster=cost_raw,
            neighborhood=NbrCircle(COST_SMOOTH_RADIUS_CELLS, "CELL"),
            statistics_type="MEAN",
            ignore_nodata="DATA"
        ).save(cost_smooth)

        # Blend raw and smoothed costs
        ((1.0 - COST_SMOOTH_WEIGHT) * arcpy.Raster(cost_raw) + COST_SMOOTH_WEIGHT * arcpy.Raster(cost_smooth)).save(cost_final)

        # ------------------------------------------------------------
        # Step 5 — Least-cost path computation
        # ------------------------------------------------------------
        # DistanceAccumulation computes:
        # - distacc raster: total “cost distance” from the source (start)
        # - back direction raster: how to trace the best route backwards
        info("Running Distance Accumulation with cost surface + stream barrier...")
        distacc = DistanceAccumulation(
            in_source_data=start_fc,
            in_barrier_data=barrier_ras,
            in_cost_raster=cost_final,
            out_back_direction_raster=backdir_ras,
            distance_method="PLANAR"
        )
        distacc.save(distacc_ras)

        info("Calculating raster statistics (helps downstream tools)...")
        calculate_stats(distacc_ras)
        calculate_stats(backdir_ras)

        # Convert the optimal route into a polyline
        info("Extracting the best least-cost route as a line...")
        dest_oid = arcpy.Describe(end_fc).OIDFieldName
        OptimalPathAsLine(
            in_destination_data=end_fc,
            in_distance_accumulation_raster=distacc_ras,
            in_back_direction_raster=backdir_ras,
            out_polyline_features=out_trail,
            destination_field=dest_oid,
            path_type="BEST_SINGLE",
            create_network_paths="DESTINATIONS_TO_SOURCES"
        )

        # Ensure direction is Start -> End (important for profile distance)
        info("Ensuring line direction is Start -> End...")
        ensure_trail_direction_start_to_end(out_trail, start_fc)

        # ------------------------------------------------------------
        # Step 6 — Create a 3D version (for visualization / analysis)
        # ------------------------------------------------------------
        info("Creating a 3D trail (adding Z from DEM)...")
        arcpy.ddd.InterpolateShape(dem, out_trail, out_trail_3d)

        # ------------------------------------------------------------
        # Step 7 — Sample elevation profile points along the trail
        # ------------------------------------------------------------
        info("Generating regularly spaced points along the trail (for elevation profile)...")
        arcpy.management.GeneratePointsAlongLines(
            Input_Features=out_trail,
            Output_Feature_Class=profile_raw_pts,
            Point_Placement="DISTANCE",
            Distance=f"{PROFILE_SAMPLE_INTERVAL_M} Meters",
            Include_End_Points="END_POINTS",
            Add_Chainage_Fields="ADD_CHAINAGE",
            Distance_Method="PLANAR"
        )

        info("Extracting elevation values from DEM to profile points...")
        ExtractValuesToPoints(profile_raw_pts, dem, out_profile_points, "INTERPOLATE", "VALUE_ONLY")

        # Add easy-to-read fields for analysis
        info("Adding distance and elevation fields (DIST_M, ELEV_M)...")
        existing = {f.name.upper() for f in arcpy.ListFields(out_profile_points)}
        if "DIST_M" not in existing:
            arcpy.management.AddField(out_profile_points, "DIST_M", "DOUBLE")
        if "ELEV_M" not in existing:
            arcpy.management.AddField(out_profile_points, "ELEV_M", "DOUBLE")

        arcpy.management.CalculateField(out_profile_points, "DIST_M", "!ORIG_LEN!", "PYTHON3")
        arcpy.management.CalculateField(out_profile_points, "ELEV_M", "!RASTERVALU!", "PYTHON3")

        csv_path = export_profile_csv(out_profile_points, ws, "TrailProfilePoints.csv")
        info(f"Profile CSV exported: {csv_path}")

        info("Finished successfully.")
        info(f"Output trail: {out_trail}")
        info(f"Output 3D trail: {out_trail_3d}")
        info(f"Output profile points: {out_profile_points}")

    except Exception as ex:
        tb = traceback.format_exc()
        fail(f"Script failed: {ex}\n\n{tb}")

    finally:
        # Restore environment and check in extensions
        try:
            arcpy.env.workspace = original_env_ws
        except Exception:
            pass
        try:
            arcpy.env.mask = original_env_mask
        except Exception:
            pass
        try:
            arcpy.CheckInExtension("Spatial")
        except Exception:
            pass
        try:
            arcpy.CheckInExtension("3D")
        except Exception:
            pass


if __name__ == "__main__":
    main()
