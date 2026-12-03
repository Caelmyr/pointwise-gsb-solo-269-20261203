"""Independent three-head pump photon codes and net absorption / efficiency checks."""

import csv

from .contracts import Error, report_number

PULSE_SPAN_S = 0.02
MINIMUM_PULSES = 3
PUMP_HEADS = ("before", "through", "back")
EMISSION_REFERENCE_FRACTION = 0.52
EFFICIENCY_FLOOR = 0.65


def _read_rows(handle):
    text = handle.read()
    if not text.strip():
        raise Error("An independent pump return file is empty.")
    reader = csv.DictReader(text.splitlines())
    required = {"native_optics_sha256", "clear_frame", "sorted_frame", "specimen_lane", "assay_id",
                "pulse_id", "observed_head", "clock_s", "raw_adc", "dark_adc",
                "photons_per_code", "supported"}
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        raise Error("The pump return file is missing its required original-code columns.")
    return list(reader)


def _pulse_photon(rec):
    try:
        raw = int(rec["raw_adc"])
        dark = int(rec["dark_adc"])
        scale = float(rec["photons_per_code"])
    except (TypeError, ValueError) as exc:
        raise Error("A pump return code or photon scale is not numeric.") from exc
    return (raw - dark) * scale


def _clock(rec):
    try:
        return float(rec["clock_s"])
    except (TypeError, ValueError) as exc:
        raise Error("A pump return clock reading is not numeric.") from exc


def absorption_report(handle, source_label, expected_optics_sha, plane_a_readout):
    rows = _read_rows(handle)
    identity_keys = ("native_optics_sha256", "clear_frame", "sorted_frame", "specimen_lane", "assay_id")
    first = rows[0]
    for row in rows[1:]:
        if any(row[key] != first[key] for key in identity_keys):
            raise Error("The pump return file mixes different optical bags, frames or assay groups.")
    optics_sha = first["native_optics_sha256"]
    clear_frame = first["clear_frame"]
    sorted_frame = first["sorted_frame"]
    lane = first["specimen_lane"]
    assay = first["assay_id"]
    identity = {"label": source_label, "assay_id": assay, "specimen_lane": lane,
                "native_optics_sha256": optics_sha, "clear_frame_id": clear_frame,
                "sorted_frame_id": sorted_frame,
                "optics_sha_matches_current_bag": bool(optics_sha == expected_optics_sha)}
    pulses = {}
    for row in rows:
        bucket = pulses.setdefault(row["pulse_id"], {})
        if row["observed_head"] in bucket:
            raise Error(f"Pulse {row['pulse_id']} lists head {row['observed_head']} more than once.")
        bucket[row["observed_head"]] = row

    pulse_cards, totals = [], {"before": 0.0, "through": 0.0, "back": 0.0}
    rejected = []
    for pulse_id, heads in sorted(pulses.items()):
        missing = [head for head in PUMP_HEADS if head not in heads]
        unsupported = [head for head in PUMP_HEADS if head in heads and heads[head]["supported"] != "1"]
        clocks = [_clock(heads[head]) for head in PUMP_HEADS if head in heads]
        span = (max(clocks) - min(clocks)) if len(clocks) == 3 else None
        if missing or unsupported:
            rejected.append({"pulse_id": pulse_id, "missing_heads": missing,
                             "unsupported_heads": unsupported, "included": False})
            continue
        if span is None or span > PULSE_SPAN_S:
            rejected.append({"pulse_id": pulse_id, "missing_heads": [], "unsupported_heads": [],
                             "clock_span_s": report_number(span), "included": False})
            continue
        photons = {head: _pulse_photon(heads[head]) for head in PUMP_HEADS}
        net = ((photons["before"] - photons["through"] - photons["back"]) / photons["before"]
               if photons["before"] > 0 else None)
        if net is None or net <= 0:
            rejected.append({"pulse_id": pulse_id, "missing_heads": [], "unsupported_heads": [],
                             "positive_net_absorption": False, "included": False})
            continue
        for head in PUMP_HEADS:
            totals[head] += photons[head]
        pulse_cards.append({"pulse_id": pulse_id, "clock_span_s": report_number(span),
                            "incident_photons": report_number(photons["before"], 9),
                            "transmitted_photons": report_number(photons["through"], 9),
                            "returned_photons": report_number(photons["back"], 9),
                            "net_absorption_fraction": report_number(net, 9)})

    complete = len(pulse_cards) >= MINIMUM_PULSES
    net_absorption = None
    efficiency = None
    if complete and totals["before"] > 0:
        net_absorption = ((totals["before"] - totals["through"] - totals["back"]) / totals["before"])
        if net_absorption > 0:
            emission_share = plane_a_readout * EMISSION_REFERENCE_FRACTION
            efficiency = emission_share / net_absorption
    qualified = bool(complete and net_absorption is not None and efficiency is not None
                     and identity["optics_sha_matches_current_bag"])
    return {**identity,
            "recorded_pulse_count": len(pulses), "complete_pulse_count": len(pulse_cards),
            "minimum_complete_pulses": MINIMUM_PULSES, "pulse_time_span_limit_s": PULSE_SPAN_S,
            "aggregate_incident_photons": report_number(totals["before"], 9),
            "aggregate_transmitted_photons": report_number(totals["through"], 9),
            "aggregate_returned_photons": report_number(totals["back"], 9),
            "net_absorption_fraction": report_number(net_absorption, 9),
            "reference_emission_fraction": EMISSION_REFERENCE_FRACTION,
            "reference_emission_share": report_number(
                plane_a_readout * EMISSION_REFERENCE_FRACTION if net_absorption is not None else None, 9),
            "measured_conversion_efficiency": report_number(efficiency, 9),
            "efficiency_floor": EFFICIENCY_FLOOR,
            "efficiency_qualified": bool(efficiency is not None and efficiency >= EFFICIENCY_FLOOR),
            "assay_qualifies": qualified,
            "included_pulses": pulse_cards, "excluded_pulses": rejected}
