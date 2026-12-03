"""Fixed signed slit readout sheets and independent pump absorption evidence.

Two cassettes observe the same specimen pair with the object planes A/B swapped
on the slit image.  Pure first-order emission lamps and physical half-wavelength
higher-order lamps, recorded independently per cassette, supply the four response
bases of every native cell.  A readout sheet is one fixed set of signed sampling
weights over native rows/columns whose combined response is one for the plane-A
emission basis and zero for the other three bases.  Once adopted, weights cannot
be silently changed: a masked weight cell makes the sheet undeliverable, and a new
scheme must be saved as a separate sheet.
"""

from dataclasses import dataclass
from io import StringIO

import numpy as np

from .contracts import (Band, Error, boolean, integer, mapping, numbers,
                        optional, report_number, scalar, sequence, text, token)
from .detector import fit_calibration, correct
from .pump_monitor import absorption_report

COMPONENT_ORDER = ("plane_a_first_order_emission", "plane_b_first_order_emission",
                   "plane_a_higher_order", "plane_b_higher_order")
TARGET_VECTOR = np.array([1.0, 0.0, 0.0, 0.0])
EMISSION_LOWER_BOUND = 0.45
PRECISION_HALF_WIDTH = 0.00035
SIGNIFICANCE_FACTOR = 2.0
EMISSION_REFERENCE_FRACTION = 0.52
EFFICIENCY_FLOOR = 0.65


@dataclass(frozen=True)
class LampBasis:
    component: str
    frame: object
    reference_intensity: float
    radiance: np.ndarray
    valid: np.ndarray


def _band_columns(native, band):
    if native.info.axis_nm is None:
        raise Error("The slit readout needs the recorded native wavelength axis.")
    axis = np.asarray(native.info.axis_nm, dtype=float)
    columns = np.flatnonzero((axis >= band.start) & (axis <= band.stop))
    if columns.size < 4:
        raise Error("The requested slit band covers fewer than four native columns.")
    return columns


def _lamp(native, calibration, body, component, band_columns):
    row = mapping(body, "Pure lamp assignment")
    role = "emission standard" if component.endswith("emission") else "order standard"
    frame = native.frame(token(row.get("source"), "Lamp original"), roles=(role, "line calibration"))
    intensity = scalar(row.get("reference_intensity"), "Certified lamp reference intensity", 1e-8, 1e6)
    corrected = correct(frame, calibration, row.get("correction"))
    radiance = corrected.values[:, band_columns]
    valid = corrected.valid[:, band_columns]
    if not valid.any() or not np.isfinite(radiance[valid]).all():
        raise Error(f"Lamp original {frame.key} has no qualified native cells in the slit band.")
    return LampBasis(component, frame, intensity, radiance / intensity, valid)


def _cassette_bases(native, calibration, entry, band_columns):
    body = mapping(entry, "Cassette readout setup")
    filter_id = token(body.get("filter"), "Cassette filter identity")
    lamp_map = mapping(body.get("lamps"), "Cassette pure lamp assignments")
    bases = []
    for component in COMPONENT_ORDER:
        lamp = _lamp(native, calibration, lamp_map.get(component), component, band_columns)
        if lamp.frame.info.filter_id != filter_id:
            raise Error(f"Lamp {lamp.frame.key} was not recorded with cassette filter {filter_id}.")
        bases.append(lamp)
    seen = [lamp.frame.source_sha for lamp in bases]
    if len(set(seen)) != len(seen):
        raise Error("Each response basis needs its own independent lamp original.")
    return filter_id, bases


def _frame_cells(native, calibration, frame_id, band_columns):
    frame = native.frame(token(frame_id, "Readout specimen original"),
                         roles=("sample", "holdout"))
    corrected = correct(frame, calibration)
    radiance = corrected.values[:, band_columns]
    valid = corrected.valid[:, band_columns]
    return frame, corrected, radiance, valid


def _noise_floor(calibration, frame, band_columns):
    """Per-column read noise: propagated shot/dark noise with an empirical quantization floor."""
    bias, _, _ = calibration.dark.for_frame(frame, calibration.clip_dark_extrapolation)
    source = frame.codes.astype(np.float64) - bias
    factor = (frame.info.monitor_power or 1.0) * frame.info.exposure_s
    shot_variance = np.maximum(source, 0.0) + np.nan_to_num(calibration.dark.noise ** 2, nan=0.0)
    spread = np.sqrt(shot_variance) / (calibration.slope * factor)
    radiance = np.divide(source, calibration.slope * factor,
                         out=np.full(source.shape, np.nan), where=frame.observed)
    total = np.sqrt(spread ** 2 + (radiance * calibration.noise) ** 2)
    # Synthetic/integer originals can have zero analytic residual; retain the measured
    # capped-dark scatter in radiance units as an irreducible quantization floor.
    empirical = np.divide(frame.codes.astype(np.float64) - bias, calibration.slope * factor,
                          out=np.full(source.shape, np.nan), where=frame.observed)
    pooled = empirical[frame.observed & calibration.qualified & np.isfinite(empirical)]
    global_floor = float(np.nanstd(pooled)) if pooled.size else 1e-9
    if not np.isfinite(global_floor) or global_floor <= 0:
        global_floor = 1e-9
    floor = np.array([np.nanstd(empirical[frame.observed[:, col], col])
                      for col in band_columns])
    floor = np.where(np.isfinite(floor) & (floor > 0), floor, global_floor)
    values = total[:, band_columns]
    valid = (frame.observed & calibration.qualified
             & np.isfinite(total))[:, band_columns]
    per_column = np.array([max(np.median(values[valid[:, j], j]) if valid[:, j].any() else 0.0,
                               floor[j]) for j in range(band_columns.size)])
    if not np.isfinite(per_column).all() or (per_column <= 0).any():
        raise Error("The capped dark original cannot establish a positive native read-noise floor.")
    return per_column


def _solve_sheet(design, sigma):
    """Minimum-variance exact-constraint signed sheet for the plane-A unit vector."""
    if not np.isfinite(sigma).all() or (sigma <= 0).any():
        raise Error("The native read-noise estimate contains invalid cells.")
    scaled = design / sigma[:, None]
    gram = scaled.T @ scaled
    if np.linalg.matrix_rank(gram) != design.shape[1]:
        raise Error("The two-cassette lamp responses do not resolve all four physical components.")
    coefficients = np.linalg.solve(gram, TARGET_VECTOR)
    return (design / sigma[:, None] ** 2) @ coefficients, gram


def _common_residual_sigma(design, sigma, observed):
    """Robust common per-cell level estimated from the four-component fit residual."""
    beta, *_ = np.linalg.lstsq(design / sigma[:, None], observed / sigma, rcond=None)
    residual = observed - design @ beta
    centered = residual - np.median(residual)
    return float(1.4826 * np.median(np.abs(centered))), beta, residual


def _field_vector(native, calibration, frame_ids_by_cassette, cassette_names, band_columns, cell_map):
    local_index = {int(global_col): j for j, global_col in enumerate(band_columns)}
    pieces, observed_cells = [], []
    refs = []
    for cassette, frame_id in zip(cassette_names, frame_ids_by_cassette):
        frame, _, radiance, valid = _frame_cells(native, calibration, frame_id, band_columns)
        refs.append(frame.ref())
        rows = np.array([row for _, row, _ in cell_map[cassette]])
        local_cols = np.array([local_index[col] for _, _, col in cell_map[cassette]])
        pieces.append(radiance[rows, local_cols])
        observed_cells.append(valid[rows, local_cols])
    return np.concatenate(pieces), np.concatenate(observed_cells), refs


def _build_sheet(native, calibration, cfg, band_columns, restrict_to_narrow):
    setups = [mapping(entry, "Cassette readout setup") for entry in
              sequence(cfg.get("cassettes"), "Cassette readout setups", 2, 2)]
    cassette_names = []
    design_blocks, sigma_blocks, cell_blocks = [], [], []
    lamp_evidence = []
    dark_frame = calibration.dark.sources[0]
    column_sigma = _noise_floor(calibration, dark_frame, band_columns)
    for entry in setups:
        filter_id, bases = _cassette_bases(native, calibration, entry, band_columns)
        cassette_names.append(filter_id)
        support = np.all(np.stack([lamp.valid for lamp in bases], axis=0), axis=0)
        if restrict_to_narrow:
            if not entry.get("narrow_mask_frame"):
                raise Error("A narrow-mask compatible sheet needs each cassette's narrow masked return original.")
            mask_id = token(entry.get("narrow_mask_frame"), "Narrow-mask return original")
            mask_frame = native.frame(mask_id, roles=("sample", "holdout"))
            mask_corrected = correct(mask_frame, calibration)
            support = support & mask_corrected.valid[:, band_columns]
        index = np.argwhere(support)
        response = np.stack([lamp.radiance for lamp in bases], axis=-1)
        design_blocks.append(response[support])
        sigma_blocks.append(np.array([column_sigma[j] for _, j in index]))
        cell_blocks.append([(filter_id, int(row), int(band_columns[j])) for row, j in index])
        for lamp in bases:
            lamp_evidence.append({"component": lamp.component, "original": lamp.frame.ref(),
                                  "certified_reference_intensity": lamp.reference_intensity,
                                  "filter": filter_id})
    if cassette_names[0] == cassette_names[1] or len(set(cassette_names)) != 2:
        raise Error("The fixed readout needs two independently named cassettes.")
    design = np.vstack(design_blocks)
    sigma = np.concatenate(sigma_blocks)
    weights, gram = _solve_sheet(design, sigma)
    cells = sum(cell_blocks, [])
    cell_map = {name: block for name, block in zip(cassette_names, cell_blocks)}
    if cfg.get("maximum_weight_cells") is not None:
        keep_count = integer(cfg["maximum_weight_cells"], "Maximum weight cells",
                             design.shape[1], design.shape[0])
        response_norm = np.linalg.norm(design, axis=1)
        keep = np.isin(np.arange(design.shape[0]),
                       np.argsort(-response_norm)[:keep_count])
        design, sigma, cells = design[keep], sigma[keep], [
            cell for cell, chosen in zip(cells, keep) if chosen]
        weights, gram = _solve_sheet(design, sigma)
        kept = set(cells)
        cell_map = {name: [cell for cell in block if cell in kept]
                    for name, block in cell_map.items()}
    response = design.T @ weights
    if np.max(np.abs(response - TARGET_VECTOR)) > 1e-9:
        raise Error("The signed sheet cannot meet its exact unit-response constraints.")
    return {"names": cassette_names, "design": design, "sigma": sigma, "weights": weights,
            "cells": cells, "cell_map": cell_map, "gram": gram, "lamp_evidence": lamp_evidence,
            "column_sigma": column_sigma, "narrow": restrict_to_narrow}


def _readout_error(sheet, observed, observed_valid, residual_sigma):
    weights = sheet["weights"]
    if not observed_valid.all():
        blocked = [cell for cell, ok in zip(sheet["cells"], observed_valid) if not ok]
        return None, blocked
    cap_variance = np.sum(weights ** 2 * sheet["sigma"] ** 2)
    residual_variance = residual_sigma ** 2 * np.sum(weights ** 2)
    return {"cap_noise_standard_error": float(np.sqrt(cap_variance)),
            "common_residual_sigma_per_cell": float(residual_sigma),
            "residual_standard_error": float(np.sqrt(residual_variance)),
            "two_sigma_half_width": float(SIGNIFICANCE_FACTOR * np.sqrt(residual_variance))}, []


def _qualification(value, half_width):
    lower = value - half_width
    emission_label = lower >= EMISSION_LOWER_BOUND
    precision_pass = half_width <= PRECISION_HALF_WIDTH
    return {"certified_lower_bound": EMISSION_LOWER_BOUND,
            "precision_half_width_limit": PRECISION_HALF_WIDTH,
            "two_sigma_lower_bound": report_number(lower),
            "emission_label_allowed": bool(emission_label),
            "precision_course_pass": bool(precision_pass)}


def _critical_cells(sheet, blocked_rows=tuple(range(29, 38))):
    """Rank leverage and the effect of the physical slit screen blocking rows 29-37."""
    design, sigma, weights = sheet["design"], sheet["sigma"], sheet["weights"]
    cells = sheet["cells"]
    critical_rows, critical_columns = {}, {}
    for row in sorted({cell[1] for cell in cells}):
        keep = np.array([cell[1] != row for cell in cells])
        if keep.sum() <= design.shape[1] or np.linalg.matrix_rank(design[keep] / sigma[keep][:, None]) < design.shape[1]:
            affected = [i for i, cell in enumerate(cells) if cell[1] == row and abs(weights[i]) > 0.0]
            critical_rows[row] = len(affected)
    for col in sorted({cell[2] for cell in cells}):
        keep = np.array([cell[2] != col for cell in cells])
        if keep.sum() <= design.shape[1] or np.linalg.matrix_rank(design[keep] / sigma[keep][:, None]) < design.shape[1]:
            affected = [i for i, cell in enumerate(cells) if cell[2] == col and abs(weights[i]) > 0.0]
            critical_columns[col] = len(affected)
    screen_keep = np.array([cell[1] not in blocked_rows for cell in cells])
    blocked_weight_count = int((~screen_keep & (np.abs(weights) > 0.0)).sum())
    if screen_keep.sum() > design.shape[1]:
        residual_rank = int(np.linalg.matrix_rank(design[screen_keep] / sigma[screen_keep][:, None]))
    else:
        residual_rank = 0
    broken_response = (design.T @ np.where(screen_keep, weights, 0.0)).tolist()
    weight_order = np.argsort(-np.abs(weights))[:12]
    return {
        "physical_screen_blocked_rows": list(blocked_rows),
        "screen_blocked_weight_cells": blocked_weight_count,
        "residual_design_rank_after_screen": residual_rank,
        "response_if_weights_zeroed_on_blocked_cells": numbers(broken_response, 8),
        "rank_losing_native_rows": [{"native_row": row, "weight_cells_lost": count}
                                    for row, count in sorted(critical_rows.items())],
        "rank_losing_native_columns": [{"native_column": col, "weight_cells_lost": count}
                                       for col, count in sorted(critical_columns.items())],
        "highest_leverage_cells": [{"cassette": cells[i][0], "native_row": cells[i][1],
                                    "native_column": cells[i][2],
                                    "signed_weight": report_number(weights[i], 10)}
                                   for i in weight_order],
    }


def slit_sheet_report(native, raw=None):
    cfg = optional(raw, "Fixed slit readout")
    band = Band.read(cfg.get("band_nm"), "Slit readout band", low=250.0, high=1200.0)
    band_columns = _band_columns(native, band)
    calibration = fit_calibration(native, cfg.get("calibration", cfg))
    restrict = boolean(cfg.get("narrow_compatible_sheet", False), "Narrow-compatible sheet")
    sheet = _build_sheet(native, calibration, cfg, band_columns, restrict)
    target_frames = [token(value, "Target specimen original") for value in
                     sequence(cfg.get("target_frames"), "Paired target originals", 2, 2)]
    observed, observed_valid, target_refs = _field_vector(
        native, calibration, target_frames, sheet["names"], band_columns, sheet["cell_map"])
    residual_sigma, components, residual = _common_residual_sigma(
        sheet["design"], sheet["sigma"], observed)
    error, blocked = _readout_error(sheet, observed, observed_valid, residual_sigma)
    if error is None:
        raise Error("The adopted sheet needs weight cells that the target pair does not observe.")
    value = float(sheet["weights"] @ observed)
    qualification = _qualification(value, error["two_sigma_half_width"])

    field_reads = []
    for entry in sequence(cfg.get("return_frames") or [], "Independent return field pairs", 0, 12):
        body = mapping(entry, "Independent return field pair")
        label = text(body.get("label"), "Return pair label", 120)
        pair = [token(value, "Return original") for value in
                sequence(body.get("frames"), "Return pair frames", 2, 2)]
        y, valid, refs = _field_vector(native, calibration, pair, sheet["names"],
                                       band_columns, sheet["cell_map"])
        read_value = float(sheet["weights"] @ y) if valid.all() else None
        blocked_cells = [cell for cell, ok in zip(sheet["cells"], valid) if not ok]
        field_reads.append({"label": label, "originals": refs,
                            "readout_deliverable": bool(valid.all()),
                            "plane_a_emission_readout": report_number(read_value),
                            "blocked_weight_cells": blocked_cells[:60],
                            "blocked_weight_cell_count": len(blocked_cells)})

    # Independent component estimates quantify B and the higher-order leakage separately.
    # The capped-dark floor is only a lower bound; the residual common level carries the
    # actual per-cell noise, so component intervals use the measured residual sigma.
    residual_weighted = sheet["design"] / residual_sigma
    covariance = np.linalg.inv(residual_weighted.T @ residual_weighted)
    component_cards = [{"component": name, "estimate": report_number(amount),
                        "standard_error": report_number(float(np.sqrt(covariance[i, i])))}
                       for i, (name, amount) in enumerate(zip(COMPONENT_ORDER, components))]
    summary = {
        "schema": "emission-atlas-slit-sheet/1",
        "slit_band_nm": band.public(),
        "native_band_columns": [int(band_columns[0]), int(band_columns[-1])],
        "cassettes": sheet["names"],
        "narrow_compatible_sheet": sheet["narrow"],
        "lamp_basis_originals": sheet["lamp_evidence"],
        "target_originals": target_refs,
        "weight_cell_count": int((np.abs(sheet["weights"]) > 0.0).sum()),
        "signed_sheet_response": numbers(sheet["design"].T @ sheet["weights"], 10),
        "weighted_design_rank": int(np.linalg.matrix_rank(sheet["gram"])),
        "plane_a_emission_readout": report_number(value),
        "component_estimates": component_cards,
        "readout_uncertainty": error,
        **qualification,
        "independent_return_readouts": field_reads,
        "blocked_cell_deliverability": _critical_cells(sheet),
        "absorption_evidence": _absorption_section(native, cfg, value, qualification["emission_label_allowed"]),
    }
    rows = np.array([row for _, row, _ in sheet["cells"]], dtype=np.int16)
    cols = np.array([col for _, _, col in sheet["cells"]], dtype=np.int16)
    cassette_index = np.array([sheet["names"].index(cassette) for cassette, _, _ in sheet["cells"]],
                              dtype=np.int16)
    arrays = {
        "signed_weight_values": sheet["weights"].astype(np.float64),
        "weight_native_rows": rows,
        "weight_native_columns": cols,
        "weight_cassette_index": cassette_index,
        "lamp_design_matrix": sheet["design"].astype(np.float64),
        "target_observed_radiance": observed.astype(np.float64),
        "four_component_fit_residual": residual.astype(np.float64),
        "per_column_read_noise": sheet["column_sigma"].astype(np.float64),
    }
    return summary, arrays


def _absorption_section(native, cfg, plane_a_readout, emission_label_allowed):
    raw = cfg.get("pump_returns")
    if raw is None:
        return {"absorption_checked": False, "reason": "No independent pump return files were supplied."}
    files = sequence(raw, "Independent pump return files", 1, 12)
    reports = []
    for item in files:
        body = mapping(item, "Independent pump return file")
        text_body = body.get("csv_text")
        if text_body is not None:
            source_label = text(body.get("label", "pump-return"), "Pump return label", 120)
            reports.append(absorption_report(StringIO(text_body), source_label,
                                             native.archive_sha, plane_a_readout))
    # A return is confirmable only when the emission label already holds and every
    # supplied assay with the three original heads passes its own efficiency floor.
    # Assays missing required heads mark the whole return as awaiting evidence.
    qualified = [report for report in reports if report["assay_qualifies"]]
    has_missing_path = any(not report["assay_qualifies"] for report in reports)
    if not emission_label_allowed:
        overall = "returned for rework"
    elif not qualified:
        overall = "awaiting evidence"
    elif all(report["efficiency_qualified"] for report in qualified) and not has_missing_path:
        overall = "confirmed"
    else:
        overall = "returned for rework"
    return {"absorption_checked": bool(reports), "reference_emission_fraction": EMISSION_REFERENCE_FRACTION,
            "efficiency_floor": EFFICIENCY_FLOOR, "pump_assays": reports,
            "return_decision": overall}
