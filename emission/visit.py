"""Cross-visit spectral verification from independently archived camera originals."""

from dataclasses import dataclass

import numpy as np

from .contracts import (Band, Error, boolean, choice, mapping, numbers, numeric_option, optional,
                        report_number, scalar, sequence, text, token)
from .detector import fit_calibration
from .dispersion import fit_axis
from .spectra import ExtractSettings, conservative_projection, extract, integrate, require_independent


@dataclass
class NativeOverlap:
    lower: np.ndarray
    upper: np.ndarray
    first_col: np.ndarray
    last_col: np.ndarray
    first_lost_nm: float
    last_lost_nm: float

    @property
    def width(self):
        return self.upper-self.lower

    def public(self):
        return {"paired_physical_wavelength_intersections":len(self.lower),
                "measured_first_only_nm":report_number(self.first_lost_nm),
                "measured_second_only_nm":report_number(self.last_lost_nm),
                "paired_wavelength_nm":report_number(self.width.sum())}


def compare_native_intervals(first,second,band):
    first_edges=first.edges
    second_edges=second.edges
    pos_a=pos_b=0
    seen=[]
    while pos_a<len(first.valid) and pos_b<len(second.valid):
        left=max(first_edges[pos_a],second_edges[pos_b],band.start)
        right=min(first_edges[pos_a+1],second_edges[pos_b+1],band.stop)
        if left<right and first.valid[pos_a] and second.valid[pos_b]:
            seen.append((left,right,pos_a,pos_b))
        stop_a=first_edges[pos_a+1]
        stop_b=second_edges[pos_b+1]
        if stop_a<=stop_b:
            pos_a+=1
        if stop_b<=stop_a:
            pos_b+=1
    transcribed=np.array(seen,dtype=float).reshape(-1,4)
    lo,hi,ca,cb=transcribed.T
    paired=(hi-lo).sum()
    left_only=integrate(first,band).covered_nm-paired
    right_only=integrate(second,band).covered_nm-paired
    return NativeOverlap(lo,hi,ca.astype(int),cb.astype(int),max(0.,left_only),max(0.,right_only))


def _measured_uncertainty(profiles,indices,weights):
    rows=np.bincount(indices,weights=weights,minlength=len(profiles.uncertainty))
    used=rows>0
    return float(np.linalg.norm(rows[used]*profiles.uncertainty[used]))


def _qualifying_pair(a,b,mode,limit):
    require_independent(a,b,"Initial and repeat material image")
    categorical={}
    for title,field in (("original_collection_path","optical_path"),("physical_filter","filter_id"),("measured_stage","stage")):
        one=getattr(a.info,field)
        two=getattr(b.info,field)
        categorical[title]={"initial":one,"repeat":two,"same":one==two}
    have_pump=a.info.excitation_nm is not None and b.info.excitation_nm is not None
    shift=abs(a.info.excitation_nm-b.info.excitation_nm) if have_pump else None
    off=shift is None or shift>limit
    if mode=="repeat at same setup":
        if not all(one["same"] for one in categorical.values()) or off:
            raise Error("A repeat acquisition needs matching physical path, filter, stage and recorded excitation.")
    elif mode=="compare optical paths" and off:
        raise Error("An optical path comparison needs the same measured excitation setting.")
    return {"comparison_mode":mode,**categorical,"original_excitation_nm":[a.info.excitation_nm,b.info.excitation_nm],
            "absolute_pump_shift_nm":shift,"same_measured_pump_setting":not off}


def _path_refs(native,cfg,model,axis):
    settings=ExtractSettings.read(native,cfg)
    frame=native.frame(token(cfg.get("capture"),"Visit specimen exposure"),roles=("sample","holdout"))
    return extract(frame,model,axis,settings,cfg)


@dataclass
class Metric:
    band: Band
    overlap: NativeOverlap
    measurements: dict
    reason: str
    choice: str
    physical: dict
    required_snr: float

    def public(self):
        return {"physical_band_nm":self.band.public(),"status":self.choice,"primary_reason":self.reason,
                "support":self.overlap.public(),"required_sample_peak_to_noise":self.required_snr,
                "reviewed_intervals":self.measurements,"physical_policy":self.physical}


def paired_metrics(first,last,band,policy):
    common=compare_native_intervals(first,last,band)
    completeness=float(common.width.sum()/band.span)
    if not len(common.width):
        return common,{"shared_wavelength_fraction":0.,"band_radiance_first":None,
                       "band_radiance_repeat":None,"observed_mean_difference":None,
                       "observed_ratio_repeat_to_first":None,"noise_first_integral":None,"noise_repeat_integral":None}
    first_v=first.intensity[common.first_col]
    last_v=last.intensity[common.last_col]
    actual_noise_1=_measured_uncertainty(first,common.first_col,common.width)
    actual_noise_2=_measured_uncertainty(last,common.last_col,common.width)
    unit_mass1=float(np.dot(first_v,common.width))
    unit_mass2=float(np.dot(last_v,common.width))
    m1=unit_mass1/common.width.sum()
    m2=unit_mass2/common.width.sum()
    combined=np.hypot(actual_noise_1,actual_noise_2)
    absdelta=unit_mass2-unit_mass1
    floor=policy["relative_source_floor"]
    ratio=unit_mass2/unit_mass1 if unit_mass1>floor else None
    shape=np.sqrt(np.average((last_v-first_v)**2,weights=common.width))
    snr1=unit_mass1/actual_noise_1 if actual_noise_1 else None
    snr2=unit_mass2/actual_noise_2 if actual_noise_2 else None
    return common,{"shared_wavelength_fraction":completeness,"band_radiance_first":unit_mass1,"band_radiance_repeat":unit_mass2,
                   "mean_radiance_first_per_nm":m1,"mean_radiance_repeat_per_nm":m2,
                   "observed_integral_difference":absdelta,"observed_mean_difference":m2-m1,
                   "observed_ratio_repeat_to_first":ratio,"noise_first_integral":actual_noise_1,
                   "noise_repeat_integral":actual_noise_2,"uncertainty_combined_integral":float(combined),
                   "local_wavelength_matched_rmse":float(shape),"visit_snr_first":snr1,"visit_snr_repeat":snr2,
                   "observed_delta_z_score":float(absdelta/combined) if combined else None}


def _gate_info(cfg):
    first={"required_shared_band_fraction":numeric_option(cfg,"minimum_shared_wavelength_fraction",.9,.05,1.),
           "maximum_band_integral_difference":numeric_option(cfg,"maximum_absolute_band_delta",.06,.000001,100000.),
           "maximum_repeat_ratio_difference_from_unity":numeric_option(cfg,"maximum_relative_band_delta",.12,.000001,10.),
           "relative_source_floor":numeric_option(cfg,"minimum_reference_band_radiance_for_ratio",.001,1e-9,1000.),
           "maximum_local_matched_radiance_rmse":numeric_option(cfg,"maximum_local_rmse",.055,.000001,1e5),
           "minimum_measured_signal_to_noise":numeric_option(cfg,"minimum_measured_signal_to_noise",4.,0.,500.)}
    first["threshold_rule"]=choice(cfg.get("threshold_rule","absolute and relative"),"Release policy",
                                    ("absolute and relative","absolute only","within independent measurement uncertainty"))
    first["max_standardized_delta"]=numeric_option(cfg,"maximum_standardized_band_delta",2.5,.01,2000.)
    return first


def _pick_outcome(values,policy):
    if values["shared_wavelength_fraction"]<policy["required_shared_band_fraction"]:
        return "hold","Paired native observations do not cover the physical wavelength band."
    first_snr=values.get("visit_snr_first")
    final_snr=values.get("visit_snr_repeat")
    if first_snr is None or final_snr is None or min(first_snr,final_snr)<policy["minimum_measured_signal_to_noise"]:
        return "hold","A visit has insufficient measured photon signal for this comparison."
    if values["local_wavelength_matched_rmse"]>policy["maximum_local_matched_radiance_rmse"]:
        return "reject","The repeat spectrum disagrees over directly observed wavelength pairs."
    rule=policy["threshold_rule"]
    if rule=="within independent measurement uncertainty":
        sign=values["observed_delta_z_score"]
        if sign is None:
            return "hold","The native frames do not support an uncertainty-qualified integral comparison."
        if abs(sign)>policy["max_standardized_delta"]:
            return "reject","Integrated signal changed beyond the combined original uncertainty."
    else:
        if abs(values["observed_integral_difference"])>policy["maximum_band_integral_difference"]:
            return "reject","The integrated band exceeds the physical tolerance from the initial measurement."
        if rule=="absolute and relative":
            ratio=values["observed_ratio_repeat_to_first"]
            if ratio is None:
                return "hold","The original band is below the declared relative comparison floor."
            if abs(1-ratio)>policy["maximum_repeat_ratio_difference_from_unity"]:
                return "reject","The repeat/initial ratio lies outside the declared tolerance."
    return "accept","Both measured visits pass the common wavelength and periodic measurement checks."


def _evaluate_band(first,last,band,policy):
    common,values=paired_metrics(first,last,band,policy)
    status,reason=_pick_outcome(values,policy)
    reported={name:report_number(value) for name,value in values.items()}
    return Metric(band,common,reported,reason,status,policy,policy["minimum_measured_signal_to_noise"])


def _reconstruct(native,request,previous=None,known_axis=None):
    if previous is not None and "calibration" not in request:
        calibration=previous
    else:
        calibration=fit_calibration(native,request.get("calibration",request))
    if known_axis is not None and "dispersion" not in request:
        axis=known_axis
    else:
        axis=fit_axis(native,calibration,request.get("dispersion",request))
    return _path_refs(native,request,calibration,axis),calibration,axis


def _paired_arrays(initial,repeat,metrics):
    arrays={"initial_emission_nm":initial.wavelength,"initial_radiance":initial.intensity,
            "initial_native_supported":initial.valid,"repeat_emission_nm":repeat.wavelength,
            "repeat_radiance":repeat.intensity,"repeat_native_supported":repeat.valid}
    for j,measurement in enumerate(metrics):
        item=measurement.overlap
        name=f"band_{j+1}_"
        arrays.update({name+"native_wavelength_start":item.lower,name+"native_wavelength_stop":item.upper,
                       name+"original_initial_camera_column":initial.camera_columns[item.first_col],
                       name+"original_repeat_camera_column":repeat.camera_columns[item.last_col],
                       name+"initial_value":initial.intensity[item.first_col],name+"repeat_value":repeat.intensity[item.last_col]})
    return arrays


def _view_projection(first,last,recipe):
    cfg=optional(recipe,"Registered repeat display grid")
    proposed=sequence(cfg.get("edges_nm"),"Physical display bin edges",3,801)
    edges=np.asarray([scalar(value,"Point of paired display axis",195.,1600.) for value in proposed])
    floor=numeric_option(cfg,"minimum_bin_observed_fraction",.85,.05,1.)
    a,asig,acover,amask=conservative_projection(first,edges,floor)
    b,bsig,bcover,bmask=conservative_projection(last,edges,floor)
    valid=amask&bmask
    used_width=np.where(valid,np.diff(edges),0.)
    estimated_sigma=np.where(valid,np.hypot(asig,bsig),np.nan)
    differences=np.where(valid,b-a,np.nan)
    enough=bool(valid.any())
    statement={"first_physical_edge_nm":float(edges[0]),"last_physical_edge_nm":float(edges[-1]),
               "common_display_bins":int(valid.sum()),"registered_display_bin_count":len(a),
               "registered_display_qualified_span_nm":report_number(used_width.sum()),
               "minimum_individual_bin_support_fraction":floor,
               "projected_density_median_difference":report_number(np.median(differences[valid])) if enough else None,
               "purpose":"conservative visual comparison of individual native grids",
               "does_not_change_native_band_acceptance":True}
    return statement,{"paired_display_edges_nm":edges,"paired_display_initial_density":a,
                     "paired_display_initial_observed_fraction":acover,"paired_display_repeat_density":b,
                     "paired_display_repeat_observed_fraction":bcover,"paired_display_difference":differences,
                     "paired_display_difference_sigma":estimated_sigma,"paired_display_supported_bins":valid}


def visit_report(native,calibration,axis,raw=None,other=None):
    cfg=optional(raw,"Independent measurement repeat")
    one=mapping(cfg.get("initial"),"Initial measurement")
    two=mapping(cfg.get("repeat"),"Repeat measurement")
    initial,_,initial_axis=_reconstruct(native,one,calibration,axis)
    if other is None or other.archive_sha==native.archive_sha:
        repeat,_,repeat_axis=_reconstruct(native,two,calibration,axis)
        second_acquisition=native
    else:
        repeat,_,repeat_axis=_reconstruct(other,two)
        second_acquisition=other
    mode=choice(cfg.get("comparison_mode","repeat at same setup"),"Measurement repeat setup",
                ("repeat at same setup","compare optical paths","compare excitation settings"))
    pump_tolerance=numeric_option(cfg,"maximum_repeat_excitation_shift_nm",.6,.001,30.)
    setup=_qualifying_pair(initial.source,repeat.source,mode,pump_tolerance)
    raw_bands=sequence(cfg.get("bands_nm"),"Verified physical wavelength bands",1,12)
    bands=[Band.read(raw,low=195.,high=1600.) for raw in raw_bands]
    if len({(band.start,band.stop) for band in bands})!=len(bands):
        raise Error("A physical release wavelength band can only be verified once.")
    standards=_gate_info(cfg)
    metrics=[_evaluate_band(initial,repeat,band,standards) for band in bands]
    outcomes={case.choice for case in metrics}
    status="reject" if "reject" in outcomes else "hold" if "hold" in outcomes else "accept"
    need_held_axis=boolean(cfg.get("require_independent_wavelength_lines",False),"Require held wavelength calibration on both visits")
    both_valid=initial_axis.details["held_wavelength_validation"] and repeat_axis.details["held_wavelength_validation"]
    if need_held_axis and not both_valid and status=="accept":
        status="hold"
    compare_id=text(cfg.get("review_label","Independent wavelength verification"),"Verification record label",120)
    summary={"title":compare_id,"physical_setup":setup,"overall_status":status,
            "initial":{
                "source":initial.source.ref(),"archive_sha256":native.archive_sha,
                "physical_wavelength_check":initial_axis.details,"coverage":initial.report()},
            "repeat":{
                "source":repeat.source.ref(),"archive_sha256":second_acquisition.archive_sha,
                "physical_wavelength_check":repeat_axis.details,"coverage":repeat.report()},
            "wavelength_lines_required":need_held_axis,"independent_wavelength_lines_passed":both_valid,
            "native_band_measurements":[item.public() for item in metrics]}
    arrays=_paired_arrays(initial,repeat,metrics)
    if "display_axis" in cfg:
        union,record=_view_projection(initial,repeat,cfg["display_axis"])
        summary["registered_display_grid"]=union
        arrays.update(record)
    return summary,arrays
