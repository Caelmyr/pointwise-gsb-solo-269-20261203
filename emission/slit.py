"""Measure spectral-line registration across the height of a physically illuminated slit."""

from dataclasses import dataclass, replace

import numpy as np

from .contracts import (Error, Window, boolean, choice, int_option, mapping, numbers, numeric_option,
                        optional, report_number, sequence)
from .detector import correct
from .dispersion import line_peak, line_requests


@dataclass
class SlitMeasurement:
    mark: object
    row: int
    window: Window
    centroid: float | None
    line_width: float | None
    uncertainty: float | None
    issue: str | None

    @property
    def valid(self):
        return self.centroid is not None and self.uncertainty is not None

    def public(self):
        return {"original":self.mark.source.ref(),"known_physical_nm":self.mark.wavelength,
                "recorded_diffraction_order":self.mark.order,"mark_use":self.mark.use,
                "native_row_center":self.row,"native_window_xyxy":self.window.public(),
                "qualified":self.valid,"centroid_native_x":report_number(self.centroid),
                "equivalent_width_native_x":report_number(self.line_width),
                "centroid_sigma_native_x":report_number(self.uncertainty),"unavailable_reason":self.issue}


@dataclass
class SlitCurve:
    mark: object
    samples: list
    weights: np.ndarray
    coeff: np.ndarray
    rms: float
    degree: int
    center_row: float
    row_scale: float
    valid_rows: np.ndarray
    minimum_y: float
    maximum_y: float
    center_x: float
    maximum_shift: float

    def estimate(self,rows):
        normalized=(np.asarray(rows)-self.center_row)/self.row_scale
        return np.polynomial.polynomial.polyval(normalized,self.coeff)

    def public(self):
        return {"original":self.mark.source.ref(),"known_line_nm":self.mark.wavelength,
                "degree":self.degree,"native_center_row":report_number(self.center_row),"native_row_half_span":report_number(self.row_scale),
                "fitted_coefficients":numbers(self.coeff,10),"fitted_band_rmse_native_x":report_number(self.rms),
                "supported_fit_bands":int(self.valid_rows.sum()),"total_fit_bands":len(self.valid_rows),
                "measured_native_y_span":numbers([self.minimum_y,self.maximum_y]),
                "nominal_center_native_x":report_number(self.center_x),"maximum_predicted_native_x_shift":report_number(self.maximum_shift)}


def _slit_mark_intersections(entries):
    positions=[]
    used=set()
    for mark in entries:
        if mark.use not in ("fit","held"):
            raise Error("The slit registration marks require a fit or held designation.")
        x=(mark.window.x0+mark.window.x1-1)/2
        registered=(mark.source.source_sha,mark.apparent,mark.use)
        if registered in used:
            raise Error("A slit registration original and apparent wavelength must be included only once.")
        used.add(registered)
        positions.append(x)
    return positions


def _native_rows(height,start,stop,step,half):
    if height<3:
        raise Error("Native slit registration needs at least three detector rows.")
    included=list(range(start,stop,step))
    if len(included)<3:
        raise Error("The declared slit geometry needs at least three separately observed row bands.")
    if len(included)>100:
        raise Error("The native slit audit supports at most 100 separate row bands.")
    return [(row,max(0,row-half),min(height,row+half+1)) for row in included]


def _centroids(native,calibration,marks,opts,bounds):
    processed={}
    measures=[]
    for mark in marks:
        key=mark.source.key
        if key not in processed:
            processed[key]=correct(mark.source,calibration,opts)
        actual=[]
        for center,first,last in bounds:
            lo=max(first,mark.window.y0)
            hi=min(last,mark.window.y1)
            if not lo<=center<hi:
                continue
            tile=Window(mark.window.x0,lo,mark.window.x1,hi)
            local=replace(mark,window=tile)
            try:
                peak=line_peak(processed[key],local)
                reading=SlitMeasurement(mark,center,tile,peak.x,peak.width,peak.noise,None)
            except Error as reason:
                reading=SlitMeasurement(mark,center,tile,None,None,None,str(reason))
            actual.append(reading)
        measures.append(actual)
    return measures


def _curve_fit(mark,readings,degree,minimum):
    suitable=[sample for sample in readings if sample.valid]
    required=max(degree+2,minimum)
    if len(suitable)<required:
        return None
    rows=np.array([sample.row for sample in suitable])
    spots=np.array([sample.centroid for sample in suitable])
    sigma=np.array([sample.uncertainty for sample in suitable])
    floor=max(np.median(sigma)*.25,.025)
    weights=1/np.maximum(sigma,floor)
    center=(rows.min()+rows.max())/2
    spread=(rows.max()-rows.min())/2
    if spread<1:
        return None
    coordinate=(rows-center)/spread
    design=np.polynomial.polynomial.polyvander(coordinate,degree)
    coeff,_,rank,_=np.linalg.lstsq(design*weights[:,None],spots*weights,rcond=1e-10)
    if rank<degree+1:
        return None
    residual=spots-design@coeff
    rms=np.sqrt(np.mean(residual**2))
    factors=np.polynomial.polynomial.polyval(np.linspace(-1,1,120),coeff)
    stretch=float(np.max(abs(factors-coeff[0])))
    valid=np.array([reading.valid for reading in readings])
    return SlitCurve(mark,readings,weights,coeff,float(rms),degree,float(center),float(spread),valid,
                     float(rows.min()),float(rows.max()),float(coeff[0]),stretch)


def _qualification(curves,threshold,rms_threshold,minimum):
    passes=[curve for curve in curves if curve.maximum_shift<=threshold and curve.rms<=rms_threshold]
    maximum=max([curve.maximum_shift for curve in curves],default=None)
    widest=max([curve.rms for curve in curves],default=None)
    valid=len(passes)>=minimum and len(passes)==len(curves)
    return {"captured_fit_line_count":len(curves),"passing_fit_line_count":len(passes),"required_lines":minimum,
            "largest_observed_fit_slit_shift":report_number(maximum),"largest_fit_row_band_rmse":report_number(widest),
            "slit_geometry_fit_qualifies":valid,"native_x_peak_spread_limit":threshold,
            "native_x_line_fit_rmse_limit":rms_threshold}


def _distinct_wavelengths(curves):
    wave=np.asarray([curve.mark.apparent for curve in curves])
    if len(set(wave.tolist()))!=len(wave):
        raise Error("The same apparent wavelength has multiple fit geometries. Select one original fit curve per line.")
    return wave


def _predicted_wavelength_offset(curves,row,wavelength):
    track=np.array([curve.mark.apparent for curve in curves])
    where=(row>=np.array([curve.minimum_y for curve in curves]))&(row<=np.array([curve.maximum_y for curve in curves]))
    if int(where.sum())<2:
        return None
    track=track[where]
    if wavelength<track.min() or wavelength>track.max():
        return None
    present=[curve for i,curve in enumerate(curves) if where[i]]
    placement=np.array([curve.estimate(row)-curve.center_x for curve in present])
    return float(np.interp(wavelength,track,placement))


def _held_fit(one_line,curves,row_limit,shift_limit):
    eligible=[one for one in one_line if one.valid]
    if not eligible:
        return {"original":one_line[0].mark.source.ref() if one_line else None,"rows":[],"fit_held_geometry_qualifies":False,
                "reason":"Independent held line has no observed native rows."},np.empty((0,5))
    present=eligible[0].mark
    core=min(eligible,key=lambda item:abs(item.row-(present.window.y0+(present.window.shape[0]-1)/2)))
    offset_at_center=_predicted_wavelength_offset(curves,core.row,present.apparent)
    display=[]
    arrays=[]
    active=[]
    for read in eligible:
        learned=_predicted_wavelength_offset(curves,read.row,present.apparent)
        measured=read.centroid-core.centroid
        if learned is None or offset_at_center is None:
            calculated=None
            residual=None
            passed=None
        else:
            calculated=learned-offset_at_center
            residual=measured-calculated
            passed=abs(residual)<=row_limit and abs(measured)<=shift_limit
            active.append(passed)
        display.append({**read.public(),"measured_independent_shift_native_cols":report_number(measured),
                        "calibrated_shift_at_matched_wavelength":report_number(calculated),
                        "independent_prediction_error_native_cols":report_number(residual),"held_row_in_specification":passed})
        arrays.append([read.row,read.centroid,measured,calculated,residual])
    numbers_used=[row["independent_prediction_error_native_cols"] for row in display if row["independent_prediction_error_native_cols"] is not None]
    rms=np.sqrt(np.mean(np.array(numbers_used)**2)) if numbers_used else None
    return {"original":present.source.ref(),"observed_line_nm":present.wavelength,"rows":display,
            "qualified_held_row_count":len(active),"independent_rmse_native_columns":report_number(rms),
            "fit_held_geometry_qualifies":bool(active and all(active))},np.asarray(arrays,dtype=float)


def slit_report(native,calibration,raw=None):
    cfg=optional(raw,"Independent slit registration")
    min_cover=numeric_option(cfg,"minimum_line_row_support",.7,.05,1.)
    marks=line_requests(native,cfg.get("line_marks"),min_cover)
    _slit_mark_intersections(marks)
    degree=int_option(cfg,"row_curve_degree",2,1,3)
    height=native.info.height
    start=int_option(cfg,"row_begin",max(0,native.info.defaults.y0),0,height-1)
    stop=int_option(cfg,"row_stop",native.info.defaults.y1,start+1,height)
    spacing=int_option(cfg,"row_spacing",4,1,80)
    half=int_option(cfg,"row_half_width",1,0,12)
    if spacing<=2*half:
        raise Error("Use separable detector row bands for independent slit-registration observations.")
    min_lines=int_option(cfg,"minimum_fit_lines",2,2,25)
    coverage=int_option(cfg,"minimum_supported_rows",4,3,60)
    threshold=numeric_option(cfg,"maximum_native_x_slit_shift",.6,.001,12.)
    residual=numeric_option(cfg,"maximum_calibration_fit_residual",.18,.001,5.)
    held_limit=numeric_option(cfg,"maximum_held_error_native_columns",.23,.001,5.)
    bounds=_native_rows(height,start,stop,spacing,half)
    calculated=_centroids(native,calibration,marks,cfg,bounds)
    hit_training=set()
    curves=[]
    missed=[]
    for mark,observed in zip(marks,calculated):
        if mark.use=="held":
            continue
        hit_training.add(mark.source.source_sha)
        fit=_curve_fit(mark,observed,degree,coverage)
        if fit is None:
            missed.append({"original":mark.source.ref(),"physical_wavelength_nm":mark.wavelength,
                           "reason":"insufficient original native row bands for the declared fit",
                           "measured_rows":[read.public() for read in observed]})
        else:
            curves.append(fit)
    _distinct_wavelengths(curves)
    curves=sorted(curves,key=lambda model:model.mark.apparent)
    summary=_qualification(curves,threshold,residual,min_lines)
    arrays={}
    rows=np.arange(start,stop)
    for i,curve in enumerate(curves,1):
        real_support=(rows>=curve.minimum_y)&(rows<=curve.maximum_y)
        arrays[f"line_{i}_registered_rows"]=rows
        arrays[f"line_{i}_registered_camera_x"]=np.where(real_support,curve.estimate(rows),np.nan)
    independent=[]
    for i,(mark,observed) in enumerate(zip(marks,calculated),1):
        if mark.use!="held":
            continue
        if mark.source.source_sha in hit_training:
            raise Error("Held slit samples must come from a separately recorded lamp original.")
        report,draw=_held_fit(observed,curves,held_limit,threshold)
        independent.append(report)
        arrays[f"held_{i}_native_row_evidence"]=draw
    require=boolean(cfg.get("require_held_lamp_original",True),"Require physically independent slit verification")
    held_pass=bool(independent and all(row["fit_held_geometry_qualifies"] for row in independent))
    summary.update({"registration_qualification":bool(summary["slit_geometry_fit_qualifies"] and (held_pass or not require)),
                    "measured_slit_models":[curve.public() for curve in curves],"missing_fit_samples":missed,
                    "independent_lamp_originals_required":require,"independent_held_checks":independent,
                    "independent_lamp_passes":held_pass,"row_bounds":[start,stop],"native_row_spacing":spacing,
                    "native_half_band_height":half})
    return summary,arrays
