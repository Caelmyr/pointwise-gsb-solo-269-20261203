"""Trace normalized disagreement in independently recorded excitation repeats."""

from dataclasses import dataclass

import numpy as np

from .contracts import Band, Error, boolean, int_option, numbers, numeric_option, optional, report_number
from .spectra import bin_weights, require_independent


@dataclass
class Atom:
    first: object
    last: object
    supported: np.ndarray
    normalized_difference: np.ndarray
    noise: np.ndarray
    absolute_error: np.ndarray
    is_outside: np.ndarray
    per_excitation: tuple
    band_centers: np.ndarray
    weighted_overlap_nm: float
    band_mean_difference: float | None
    band_mean_sigma: float | None
    same_clock_qualified: bool
    largest_run: int
    label: str

    def public(self):
        coverage=int(self.supported.sum())
        outside=self.is_outside[self.supported]
        fit=self.absolute_error[self.supported]
        normalized=self.normalized_difference[self.supported]
        return {"input_original":self.first.source.ref(),"independent_original":self.last.source.ref(),
                "repeat_group_excitation_nm":numbers(self.per_excitation),"paired_native_wavelength_bins":coverage,
                "same_condition_camera_qualified":self.same_clock_qualified,"observed_common_band_nm":report_number(self.weighted_overlap_nm),
                "weighted_band_average_delta":report_number(self.band_mean_difference),"uncertainty_of_weighted_band_average":report_number(self.band_mean_sigma),
                "out_of_tolerance_bins":int(outside.sum()),
                "outside_fraction":report_number(outside.sum()/coverage) if coverage else None,
                "maximum_absolute_cell_error":report_number(abs(fit).max()) if coverage else None,
                "maximum_standardized_cell_delta":report_number(abs(normalized).max()) if coverage else None,
                "longest_contiguous_cell_change_run":self.largest_run,"paired_status":self.label}


def _position_sequence(signs,absolute_disagreements,expected):
    seen=[]
    current=0
    begin=None
    for pos in range(len(signs)):
        if signs[pos] and expected[pos]:
            if begin is None:
                begin=pos
            current+=1
        elif current:
            seen.append((begin,pos,current))
            current=0
            begin=None
    if current:
        seen.append((begin,len(signs),current))
    if not seen:
        return []
    return sorted(seen,key=lambda item:(-item[2],-float(abs(absolute_disagreements[item[0]:item[1]]).sum()),item[0]))


def _pair(native_a,native_b,band,settings):
    require_independent(native_a.source,native_b.source,"Normalized excitation repeat")
    native_a.assert_compatible(native_b)
    available=native_a.valid&native_b.valid
    delta=native_b.intensity-native_a.intensity
    sigma=np.hypot(native_b.uncertainty,native_a.uncertainty)
    noise=np.maximum(sigma,settings["floor"])
    active=available&(bin_weights(native_a.edges,band)>0)
    known=np.isfinite(delta)&np.isfinite(sigma)
    active &= known
    outside=active&(abs(delta)>np.maximum(settings["tolerance"],noise*settings["z_limit"]))
    run=_position_sequence(outside,delta,active)
    weights=bin_weights(native_a.edges,band)[active]
    coverage=float(weights.sum())
    if coverage:
        mean=float(np.dot(weights,delta[active])/coverage)
        error=float(np.linalg.norm(weights*noise[active])/coverage)
    else:
        mean=error=None
    lengths=[row[2] for row in run]
    maximum=max(lengths,default=0)
    full=int(active.sum())
    holds=native_a.source.info.camera_tick is not None and native_b.source.info.camera_tick is not None
    if coverage/band.span<settings["physical"] or (settings["clock"] and not holds):
        status="hold"
    elif full and outside.sum()/full>settings["outside_limit"] or maximum>=settings["maximum_run"]:
        status="changed"
    else:
        status="repeatable"
    return Atom(native_a,native_b,active,np.where(active,delta/noise,np.nan),np.where(active,sigma,np.nan),
                np.where(active,delta,np.nan),outside,(native_a.source.info.excitation_nm,native_b.source.info.excitation_nm),
                native_a.wavelength,coverage,mean,error,holds,maximum,status)


def _metrologic_settings(raw):
    return {
        "floor":numeric_option(raw,"minimum_sigma",.0002,1e-7,10.),
        "z_limit":numeric_option(raw,"repeated_z_limit",3.2,.01,100.),
        "tolerance":numeric_option(raw,"minimum_absolute_repeat_delta",.003,1e-6,100.),
        "outside_limit":numeric_option(raw,"maximum_outside_fraction",.15,.0001,1.),
        "maximum_run":int_option(raw,"maximum_failing_bin_run",6,1,90),
        "physical":numeric_option(raw,"minimum_repeated_wavelength_fraction",.82,.05,1.),
        "clock":boolean(raw.get("require_independent_hardware_clock",True),"Require independent camera clocks"),
    }


def _planned_pairs(originals,adjacent,limit):
    if len(originals)<2:
        return []
    recent=sorted(originals,key=lambda trace:(trace.source.info.camera_tick is None,
                                             trace.source.info.camera_tick or 0,
                                             trace.source.key))
    width=min(len(recent),limit+1)
    if adjacent:
        return list(zip(recent[:width-1],recent[1:width]))
    return [(recent[0],other) for other in recent[1:width]]


def _measure_groups(matrix,band,raw,by_source):
    opts=_metrologic_settings(raw)
    use_adjacent=boolean(raw.get("compare_consecutive_camera_ticks",True),"Compare consecutive recorded repeats")
    cap=int_option(raw,"maximum_pairs_per_excitation",4,1,16)
    maximum_pairs=int_option(raw,"maximum_total_repeat_pairs",28,1,48)
    group_records=[]
    output=[]
    counts={"repeatable":0,"changed":0,"hold":0}
    for row in matrix.rows:
        captures=row.group.sources
        if len(captures)<2:
            group_records.append({"excitation_nm":report_number(row.group.wavelength),"original_repeat_count":len(captures),
                                  "tested_pair_count":0,"result":"no repeat original for this excitation"})
            continue
        partial=[]
        possible=_planned_pairs([by_source[capture.key] for capture in captures],use_adjacent,cap)
        for first,second in possible:
            if len(output)>=maximum_pairs:
                break
            confidence=_pair(first,second,band,opts)
            partial.append(confidence)
            output.append(confidence)
            counts[confidence.label]+=1
        outcome="changed" if any(test.label=="changed" for test in partial) else (
            "hold" if any(test.label=="hold" for test in partial) or not partial else "repeatable")
        group_records.append({"excitation_nm":report_number(row.group.wavelength),"original_repeat_count":len(captures),
                              "tested_pair_count":len(partial),"result":outcome,"original_comparisons":[pair.public() for pair in partial]})
    return group_records,output,counts,opts


def _persist_arrays(outputs):
    samples=np.asarray([candidate.absolute_error for candidate in outputs])
    stds=np.asarray([candidate.normalized_difference for candidate in outputs])
    validity=np.asarray([candidate.supported for candidate in outputs])
    breaches=np.asarray([candidate.is_outside for candidate in outputs])
    return {"native_repeat_band_difference":samples,"native_repeat_band_standardized_delta":stds,
            "qualified_native_repeat_intersection":validity,"native_repeat_out_of_tolerance":breaches}


def _flagged_spans(outputs):
    all_results=[]
    for check in outputs:
        candidates=_position_sequence(check.is_outside,check.absolute_error,check.supported)
        for start,end,count in candidates:
            widths=check.band_centers[start:end]
            votes=check.absolute_error[start:end]
            all_results.append({"first_acquisition":check.first.source.key,"repeat_acquisition":check.last.source.key,
                                "span_recorded_physical_nm":[report_number(widths[0]),report_number(widths[-1])],
                                "observed_bins":count,"mean_signed_radiance_change":report_number(votes.mean()),
                                "maximum_absolute_radiance_change":report_number(abs(votes).max())})
    return sorted(all_results,key=lambda cluster:(-cluster["observed_bins"],-cluster["maximum_absolute_radiance_change"],
                                                  cluster["first_acquisition"],cluster["repeat_acquisition"]))


def matrix_repeatability(matrix,control):
    cfg=optional(control,"Matrix repeatability")
    raw_band=cfg.get("verification_band_nm")
    if raw_band is None:
        edges=matrix.wave_edges
        band=Band(float(edges[0]),float(edges[-1]))
    else:
        band=Band.read(raw_band,"Repeatability wavelength band",low=195.,high=1600.)
    by={spectral.source.key:spectral for spectral in matrix.original_profiles}
    groups,outputs,total,opts=_measure_groups(matrix,band,cfg,by)
    if not outputs:
        raise Error("Add at least one repeat original at a matching measured excitation for matrix repeatability.")
    arrays=_persist_arrays(outputs)
    flags=_flagged_spans(outputs)
    decisions={"physical_verification_band_nm":band.public(),"repeat_pair_count":len(outputs),
               "excitation_groups_with_tested_repeats":sum(item["tested_pair_count"]>0 for item in groups),
               "repeatable_pairs":total["repeatable"],"changed_pairs":total["changed"],"held_pairs":total["hold"],
               "pass_whole_sample_series":bool(total["repeatable"] and not total["changed"] and not total["hold"]),
               "physical_repeatability_settings":opts,"individual_excitation_repeatability":groups,
               "native_spectral_change_intervals":flags[:25],"total_native_spectral_change_intervals":len(flags)}
    return decisions,arrays
