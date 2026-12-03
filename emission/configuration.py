"""Validate measurement controls, and suggest recorded physical references for entry forms."""

from dataclasses import dataclass

import numpy as np

from .contracts import (Band, Error, boolean, choice, mapping, numeric_option, optional,
                        report_number, scalar, sequence, text, token, unique)
from .eem import optical_aperture
from .flow import operation


COMMON=frozenset({"calibration","dispersion","window","background_window","minimum_row_support",
                  "minimum_band_coverage","row_reducer","subtract_measured_background","dark_model",
                  "dark_exposures","flat_exposures","flat_levels","minimum_gain","clip_adc_above",
                  "flat_relative_spread_limit","minimum_flats_covering","require_dark_time_coverage",
                  "require_pump_monitor","clip_negative","line_marks","dispersion_degree","minimum_line_row_support",
                  "maximum_held_error_nm","maximum_extrapolated_detector_fraction","require_passing_held_lines"})
OPERATION_CONTROLS={
    "native":frozenset({"capture","x","y","radius"}),
    "detector":frozenset({"capture","references","held_error_bound","radiometric_audit"}),
    "dispersion":frozenset({"slit_audit"}),
    "spectrum":frozenset({"exposures","band_nm","peak_analysis"}),
    "matrix":frozenset({"exposures","band_nm","at_cell_nm","excitation_group_width_nm","single_photometric_path",
                        "repeat_weighting","minimum_repeats","repeat_audit"}),
    "pump":frozenset({"capture","blank","band_nm","reference_excitation_tolerance_nm","blank_scaling","blank_multiplier",
                      "blank_multiplier_sigma","elastic_anchor_band_nm","maximum_anchor_from_pump_nm","minimum_blank_reference",
                      "elastic_guard_nm","maximum_scatter_extension_nm","scatter_blank_fraction",
                      "maximum_residual_elastic_radiance"}),
    "orders":frozenset({"band_nm","setups","maximum_reference_registration_nm","maximum_common_sample_pump_delta_nm",
                        "absolute_sensor_mixture_tolerance","maximum_direct_emission","maximum_higher_order_light","rank_relative_floor","shape_analysis"}),
    "slit_readout":frozenset({"band_nm","cassettes","target_frames","return_frames","narrow_compatible_sheet",
                              "maximum_weight_cells","pump_returns"}),
    "transport":frozenset({"capture","band_nm","transmission","donor_band_nm","path_observations","minimum_empty_throughput",
                           "passive_transmission_tolerance","require_passive_transmission","collection_optical_depth_fraction",
                           "excitation_optical_depth_fraction","minimum_valid_sample_transmission","pump_transmission_half_width_nm",
                           "fit_absolute_tolerance","maximum_direct_emission","maximum_donor_conversion","minimum_relative_rank"}),
    "mixture":frozenset({"exposures","held","references","band_nm","excitation_group_width_nm","single_photometric_path",
                         "repeat_weighting","minimum_repeats","maximum_excitation_match_nm","require_identical_collection_geometry",
                         "absolute_source_pattern_tolerance","minimum_native_intensity_sigma","minimum_source_rank_fraction",
                         "source_fit_regularization","minimum_held_agreement_fraction"}),
    "visit":frozenset({"initial","repeat","bands_nm","comparison_mode","maximum_repeat_excitation_shift_nm","review_label",
                       "minimum_shared_wavelength_fraction","maximum_absolute_band_delta","maximum_relative_band_delta",
                       "minimum_reference_band_radiance_for_ratio","maximum_local_rmse","minimum_measured_signal_to_noise",
                       "threshold_rule","maximum_standardized_band_delta","require_independent_wavelength_lines","display_axis"}),
}
DETECTOR_KEYS=frozenset({"dark_model","dark_exposures","flat_exposures","flat_levels","minimum_gain","clip_adc_above",
                          "flat_relative_spread_limit","minimum_flats_covering","require_dark_time_coverage","require_pump_monitor",
                          "clip_negative"})
DISPERSION_KEYS=frozenset({"line_marks","dispersion_degree","minimum_line_row_support","maximum_held_error_nm",
                            "maximum_extrapolated_detector_fraction","require_passing_held_lines","require_pump_monitor","clip_negative"})
ROW_SETTINGS=frozenset({"window","background_window","minimum_row_support","minimum_band_coverage","row_reducer",
                          "subtract_measured_background","require_pump_monitor","clip_negative"})


def unknown(raw,allowed,where):
    extra=set(raw)-allowed
    if extra:
        raise Error(f"{where} has unrecognized settings: {', '.join(sorted(extra))}.",field=where)


def _range_cards(box,wavelength):
    if wavelength is None:
        return {"native_window":box.public(),"recorded_physical_span_nm":None}
    wave=wavelength[box.x0:box.x1]
    return {"native_window":box.public(),"recorded_physical_span_nm":[wave[0],wave[-1]]}


def _capture_metadata(frame):
    info=frame.info
    return {"id":frame.key,"title":info.title,"role":info.role,"excitation_nm":info.excitation_nm,
            "camera_tick":info.camera_tick,"laser_monitored":info.monitor_power is not None,
            "specimen_plane":info.stage,"collection":info.optical_path,"filter":info.filter_id,
            "has_separate_native_support":frame.support_sha is not None,
            "source_sha256":frame.source_sha,"detector_exposure_s":info.exposure_s}


def _role_rows(frames):
    result={}
    for shot in frames:
        result.setdefault(shot.info.role,[]).append(_capture_metadata(shot))
    return result


def _acquisition_setup_groups(frames):
    groups={}
    for shot in frames:
        if shot.info.role not in ("sample","holdout","blank","emission standard","order standard","line calibration"):
            continue
        path=optical_aperture(shot)
        row=groups.setdefault(path,{})
        wavelength=shot.info.excitation_nm
        row.setdefault(wavelength,[]).append(shot)
    summaries=[]
    for (path,physical_filter,stage),wavelengths in sorted(groups.items()):
        rows=[]
        for wavelength,shows in sorted(wavelengths.items(),key=lambda part:(part[0] is None,part[0] or 0)):
            rows.append({"observed_pump_nm":wavelength,"fit_candidates":[shot.key for shot in shows if shot.info.role=="sample"],
                         "held_candidates":[shot.key for shot in shows if shot.info.role=="holdout"],
                         "empty_holder":[shot.key for shot in shows if shot.info.role=="blank"],
                         "standards":[shot.key for shot in shows if shot.info.role in ("emission standard","order standard","line calibration")]})
        summaries.append({"optical_path":path,"filter":physical_filter,"stage":stage,"pump_rows":rows})
    return summaries


def _matched_blanks(candidates,maximum_gap):
    samples=[shot for shot in candidates if shot.info.role in ("sample","holdout") and shot.info.excitation_nm is not None]
    unused=[shot for shot in candidates if shot.info.role=="blank" and shot.info.excitation_nm is not None]
    results={}
    for specimen in samples:
        src_time=specimen.info.camera_tick
        match=[]
        for blank in unused:
            delta=abs(blank.info.excitation_nm-specimen.info.excitation_nm)
            if delta>maximum_gap or optical_aperture(specimen)!=optical_aperture(blank):
                continue
            if blank.source_sha==specimen.source_sha or (src_time is not None and blank.info.camera_tick==src_time):
                continue
            match.append({"id":blank.key,"actual_pump_gap_nm":report_number(delta),
                          "independent_camera_tick":blank.info.camera_tick})
        results[specimen.key]=sorted(match,key=lambda row:(row["actual_pump_gap_nm"],row["id"]))
    return results


def _candidate_hints(native,ids,query):
    selected=ids.get("capture")
    if selected:
        current=native.frame(token(selected,"Selected original exposure"))
    else:
        current=None
    maximum_gap=numeric_option(query,"reference_excitation_tolerance_nm",.35,.001,40.)
    return {"by_role":_role_rows(native.frames.values()),"recorded_hardware_groups":_acquisition_setup_groups(native.frames.values()),
            "automatic_blank_match_tolerance_nm":maximum_gap,"matching_original_blanks":_matched_blanks(native.frames.values(),maximum_gap),
            "chosen_original":_capture_metadata(current) if current else None,
            "original_detector_window":_range_cards(native.info.defaults,native.info.axis_nm)}


def _suggest_window(native):
    return {"window":native.info.defaults.public(),"minimum_row_support":.68,"minimum_band_coverage":.86,"row_reducer":"mean"}


def _candidate_focus(native,cfg):
    key=cfg.get("capture")
    if key is not None:
        return native.frame(token(key,"Selected exposure"))
    sample=next(iter(native.with_role("sample")),None)
    return sample or next(iter(native.frames.values()))


def _same_group(native,focus,roles=("sample",)):
    identity=optical_aperture(focus)
    return [view for view in native.frames.values() if view.info.role in roles and optical_aperture(view)==identity
            and view.info.excitation_nm is not None]


def _suggest_band(native):
    if native.info.axis_nm is None:
        return None
    window=native.info.defaults
    rest=np.array(native.info.axis_nm[window.x0:window.x1])
    if len(rest)<5:
        return None
    return numbers_dataset(np.quantile(rest,[.39,.59]))


def numbers_dataset(wavelengths):
    return [report_number(number,5) for number in wavelengths]


def _visit_repeat(native,focus):
    available=[]
    for frame in _same_group(native,focus,("holdout","sample")):
        if frame.key==focus.key or frame.source_sha==focus.source_sha:
            continue
        focus_time=focus.info.camera_tick
        if focus_time is not None and focus_time==frame.info.camera_tick:
            continue
        if focus.info.excitation_nm is None or frame.info.excitation_nm is None:
            continue
        difference=abs(focus.info.excitation_nm-frame.info.excitation_nm)
        if difference<=.6:
            available.append((difference,frame.info.role!="holdout",frame.key))
    return min(available)[-1] if available else None


def _optional_row_pair(native,focus):
    groups=_same_group(native,focus,("sample","holdout"))
    live=[frame for frame in groups if frame.info.role=="sample"]
    held=[frame for frame in groups if frame.info.role=="holdout"]
    return live,held


def _slit_readout_defaults(native):
    sample_filters={frame.info.filter_id for frame in native.frames.values()
                    if frame.info.role=="sample"}
    filters=sorted(f for f in sample_filters if any(
        frame.info.filter_id==f and frame.info.role in ("emission standard","order standard")
        for frame in native.frames.values()))
    lamp_roles={"plane_a_first_order_emission":("emission standard","direct-lane-a"),
                "plane_b_first_order_emission":("emission standard","direct-lane-b"),
                "plane_a_higher_order":("order standard","order-lane-a"),
                "plane_b_higher_order":("order standard","order-lane-b")}
    cassettes=[]
    for physical_filter in filters:
        lamps={}
        for component,(role,suffix) in lamp_roles.items():
            match=next((frame for frame in native.frames.values()
                        if frame.info.filter_id==physical_filter and frame.info.role==role
                        and frame.key.endswith(suffix)),None)
            if match is None:
                break
            lamps[component]={"source":match.key,
                              "reference_intensity":0.74 if role=="emission standard" else 0.63}
        else:
            narrow=next((frame.key for frame in native.frames.values()
                         if frame.info.filter_id==physical_filter and frame.key.endswith("held-narrow")),None)
            cassettes.append({"filter":physical_filter,"lamps":lamps,
                              **({"narrow_mask_frame":narrow} if narrow else {})})
    if len(cassettes)!=2:
        return {"band_nm":[738.0,783.0],"cassettes":[],"target_frames":[]}
    ordered_filters=[entry["filter"] for entry in cassettes]
    def _frame(physical_filter, role, suffix=None):
        return next((frame.key for frame in native.frames.values()
                     if frame.info.role==role and frame.info.filter_id==physical_filter
                     and (suffix is None or frame.key.endswith(suffix))),None)
    target_frames=[_frame(physical_filter,"sample","target") or _frame(physical_filter,"sample")
                   for physical_filter in ordered_filters]
    if not all(target_frames):
        return {"band_nm":[738.0,783.0],"cassettes":[],"target_frames":[]}
    returns=[]
    for suffix,label in (("held-full","Full independent return"),("held-narrow","Narrow masked return")):
        pair=[_frame(physical_filter,"holdout",suffix) for physical_filter in ordered_filters]
        if all(pair):
            returns.append({"label":label,"frames":pair})
    return {"band_nm":[738.0,783.0],"cassettes":cassettes,
            "target_frames":target_frames,"return_frames":returns}


def defaults(native,key,cfg):
    operation(key)
    focus=_candidate_focus(native,cfg)
    visible={"capture":focus.key}
    if key=="native":
        w,h=native.info.width,native.info.height
        return {**visible,"x":w//2,"y":h//2,"radius":1}
    if key=="detector":
        return {**visible,"calibration":{"dark_model":"constant offset",
                                        "dark_exposures":[shot.key for shot in native.with_role("dark")],
                                        "flat_exposures":[shot.key for shot in native.with_role("flat")]}}
    if key=="dispersion":
        return {"dispersion":{"dispersion_degree":1,"maximum_held_error_nm":1.1,"minimum_line_row_support":.65}}
    parameters=_suggest_window(native)
    band=_suggest_band(native)
    live,held=_optional_row_pair(native,focus)
    if band is not None and key not in ("matrix","visit"):
        parameters["band_nm"]=band
    if key=="spectrum":
        return {**parameters, "exposures":[focus.key]}
    if key=="matrix":
        return {**parameters,"exposures":[shot.key for shot in live],"repeat_weighting":"recorded monitor exposure",
                "excitation_group_width_nm":.35,"minimum_repeats":1}
    if key=="pump":
        blank_by_specimen=_matched_blanks(native.frames.values(),.35)
        matching=blank_by_specimen.get(focus.key,[])
        if len(matching)==1:
            parameters["blank"]=matching[0]["id"]
        return {**parameters,**visible,"elastic_guard_nm":7.,"blank_scaling":"measured pump and time"}
    if key=="orders":
        return {**parameters,"absolute_sensor_mixture_tolerance":.012,"maximum_common_sample_pump_delta_nm":.5,
                "setups":[]}
    if key=="slit_readout":
        return _slit_readout_defaults(native)
    if key=="transport":
        return {**parameters,"collection_optical_depth_fraction":.5,"excitation_optical_depth_fraction":0.0}
    if key=="mixture":
        return {**parameters,"exposures":[shot.key for shot in live],"references":[],
                "maximum_excitation_match_nm":.75,"require_identical_collection_geometry":True}
    if key=="visit":
        first={"capture":focus.key,**parameters}
        second={**parameters}
        follow=_visit_repeat(native,focus)
        if follow:
            second["capture"]=follow
        default={"initial":first,"repeat":second,"comparison_mode":"repeat at same setup",
                 "threshold_rule":"absolute and relative","minimum_shared_wavelength_fraction":.90}
        if band:
            default["bands_nm"]=[band]
        return default
    raise Error("The requested defaults could not be prepared.",status=404)


def _nested_kind(raw,parent):
    cal=raw.get("calibration")
    if cal is not None:
        unknown(mapping(cal,f"{parent} detector calibration"),DETECTOR_KEYS,"detector calibration")
    axis=raw.get("dispersion")
    if axis is not None:
        validated=mapping(axis,f"{parent} wavelength marks")
        unknown(validated,DISPERSION_KEYS,"wavelength scale")
        if "line_marks" in validated:
            for mark in sequence(validated["line_marks"],"Native wavelength marks",2,40):
                unknown(mapping(mark,"Line mark"),{"source","window","wavelength_nm","use","order"},"line mark")


def _audit_scopes(cfg):
    for key in ("radiometric_audit","peak_analysis","slit_audit","repeat_audit","shape_analysis","display_axis"):
        if cfg.get(key) is not None:
            mapping(cfg[key],key.replace("_"," "))


def _slit_sheet_scope(cfg):
    if "cassettes" not in cfg:
        return
    for entry in sequence(cfg["cassettes"],"Cassette readout setups",2,2):
        body=mapping(entry,"Cassette readout setup")
        unknown(body,{"filter","lamps","narrow_mask_frame"},"slit readout cassette")
        lamps=mapping(body.get("lamps"),"Cassette pure lamp assignments")
        unknown(lamps,{"plane_a_first_order_emission","plane_b_first_order_emission",
                       "plane_a_higher_order","plane_b_higher_order"},"slit readout lamps")
        for lamp in lamps.values():
            unknown(mapping(lamp,"Slit lamp assignment"),{"source","reference_intensity","correction"},"slit lamp assignment")
    if "return_frames" in cfg and cfg["return_frames"]:
        for entry in sequence(cfg["return_frames"],"Independent return field pairs",1,12):
            body=mapping(entry,"Independent return field pair")
            unknown(body,{"label","frames"},"slit return pair")
            sequence(body.get("frames"),"Return pair frames",2,2)
    if "pump_returns" in cfg:
        for entry in sequence(cfg["pump_returns"],"Independent pump return files",1,12):
            body=mapping(entry,"Independent pump return file")
            unknown(body,{"label","csv_text"},"pump return file")


def clean_recipe(key,raw):
    method=operation(key)
    cfg=mapping(raw,"Measurement controls")
    unknown(cfg,COMMON|OPERATION_CONTROLS[method.key],method.title)
    _nested_kind(cfg,method.title)
    _audit_scopes(cfg)
    if key=="slit_readout":
        _slit_sheet_scope(cfg)
    if key=="visit":
        for name in ("initial","repeat"):
            side=mapping(cfg.get(name),f"{name.capitalize()} measurement")
            unknown(side,ROW_SETTINGS|{"capture","calibration","dispersion"},f"{name} measurement")
            _nested_kind(side,name)
    return cfg


def guidance(native,key,query=None):
    cfg=optional(query,"Original selection hints")
    if "capture" in cfg and cfg["capture"] is not None:
        choice_=token(cfg["capture"],"Original selection")
    else:
        choice_=None
    hints=_candidate_hints(native,{"capture":choice_},cfg)
    assumptions=[]
    if not native.with_role("dark"):
        assumptions.append("An independent capped exposure is needed before radius or wavelength correction.")
    if not native.with_role("flat"):
        assumptions.append("Provide a separately observed flat reference for detector response.")
    if native.info.flat_scale is None:
        assumptions.append("Supply independent certified flat energy for each selected reference.")
    if native.info.axis_nm is None:
        assumptions.append("Supply a wavelength fit from original lamp exposure markings.")
    if not any(view.info.monitor_power is not None for view in native.with_role("sample")):
        assumptions.append("If no monitored pump reading is available, inspect original camera values first.")
    output={"selected_operation":operation(key).description(),"suggested_settings":defaults(native,key,cfg),
            "known_original_constraints":assumptions,"reference_material":hints}
    return output
