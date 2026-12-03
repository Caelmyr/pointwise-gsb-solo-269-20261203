"""Fit an optical dispersion relation against recorded line-lamp frames."""

from dataclasses import dataclass

import numpy as np

from .contracts import (Error, Window, boolean, choice, digest, int_option, mapping, numbers,
                        numeric_option, optional, report_number, scalar, sequence, token)
from .detector import correct


@dataclass
class Trace:
    camera_x: np.ndarray
    counts: np.ndarray
    coverage: np.ndarray
    uncertainty: np.ndarray


def trace(values, valid, sigma, window):
    support=window.region(valid)
    values=window.region(values)
    samples=support.sum(axis=0)
    present=samples>0
    sums=np.sum(np.where(support,values,0),axis=0)
    means=np.divide(sums,samples,out=np.full(sums.shape,np.nan),where=present)
    variance=np.sum(np.where(support,window.region(sigma)**2,0),axis=0)
    uncertainty=np.divide(np.sqrt(variance),samples,out=np.full(sums.shape,np.nan),where=present)
    return Trace(np.arange(window.x0,window.x1,dtype=float),means,samples/window.shape[0],uncertainty)


@dataclass
class KnownLine:
    source: object
    window: Window
    wavelength: float
    use: str
    order: int
    minimum_support: float

    @property
    def apparent(self):
        return self.wavelength*self.order


@dataclass
class Peak:
    line: KnownLine
    x: float
    width: float
    noise: float
    intensity: float
    sampled_support: float
    peak_to_noise: float

    def report(self):
        return {"source":self.line.source.ref(),"window_xyxy":self.line.window.public(),
                "role":self.line.use,"physical_line_nm":self.line.wavelength,
                "diffraction_order":self.line.order,"apparent_line_nm":self.line.apparent,
                "centroid_native_column":report_number(self.x),
                "equivalent_width_native_columns":report_number(self.width),
                "estimated_centroid_sigma_native_column":report_number(self.noise),
                "sum_line_intensity":report_number(self.intensity),
                "at_centroid_native_row_support":report_number(self.sampled_support),
                "peak_to_noise":report_number(self.peak_to_noise)}


def line_requests(native,raw,minimum_support):
    known=[]
    bases=[]
    for item in sequence(raw,"Original line calibration windows",2,40):
        mark=mapping(item,"Original line calibration mark")
        source=native.frame(token(mark.get("source"),"Line calibration original"),
                            roles=("line calibration","order standard","emission standard"))
        box=Window.read(mark.get("window"),native.info.width,native.info.height,
                        "Line observation window",min_width=7)
        use=choice(mark.get("use","fit"),"Line use",("fit","held"))
        wl=scalar(mark.get("wavelength_nm"),"Certified lamp wavelength",250,1200)
        order=int_option(mark,"order",1,1,3)
        record=KnownLine(source,box,wl,use,order,minimum_support)
        if record.apparent>1240:
            raise Error("A line is outside the spectrometer's supported apparent wavelength range.")
        known.append(record)
        bases.append((source.source_sha,*box.public()))
    if len(set(bases))!=len(bases):
        raise Error("An original line window can be listed only once.")
    return known


def line_peak(measured,mark):
    profile=trace(measured.values,measured.valid,measured.estimate_sigma,mark.window)
    qualifying=np.isfinite(profile.counts)&(profile.coverage>=mark.minimum_support)
    if qualifying.sum()<max(5,int(np.ceil(.66*qualifying.size))):
        raise Error(f"Line {mark.wavelength:g} nm has too little observed detector support.")
    edge=max(1,qualifying.size//5)
    x=profile.camera_x
    left=np.flatnonzero(qualifying[:edge])
    right=np.flatnonzero(qualifying[-edge:])+qualifying.size-edge
    if not left.size or not right.size:
        raise Error(f"Line {mark.wavelength:g} nm needs observed background at both window ends.")
    floor=np.interp(x,[x[left].mean(),x[right].mean()],
                    [np.median(profile.counts[left]),np.median(profile.counts[right])])
    corrected=np.where(qualifying,profile.counts-floor,0)
    high=corrected.max()
    site=int(corrected.argmax())
    if site==0 or site==len(x)-1 or high<=0:
        raise Error(f"Line {mark.wavelength:g} nm peaks on a window edge or has zero signal.")
    edges=np.r_[left,right]
    typical=np.nanmedian(profile.uncertainty[qualifying])
    median=np.median(corrected[edges])
    noise=max(float(typical),1.4826*np.median(abs(corrected[edges]-median)),1e-9)
    if high<4*noise:
        raise Error(f"Line {mark.wavelength:g} nm is below four estimated noise units.")
    eligible=qualifying&(corrected>=max(.12*high,2*noise))
    lo=site
    hi=site+1
    while lo>0 and eligible[lo-1]:
        lo-=1
    while hi<len(eligible) and eligible[hi]:
        hi+=1
    available=slice(lo,hi)
    if hi-lo<2 or lo==0 or hi==len(x):
        raise Error(f"Line {mark.wavelength:g} nm is unresolved at native detector scale.")
    weights=corrected[available]
    centers=x[available]
    centroid=float(np.average(centers,weights=weights))
    variance=np.average((centers-centroid)**2,weights=weights)
    estimated=np.sqrt(np.sum((centers-centroid)**2*profile.uncertainty[available]**2))/weights.sum()
    return Peak(mark,centroid,2.355*np.sqrt(variance),max(estimated,.03),
                float(weights.sum()),float(profile.coverage[site]),float(high/noise))


def _edges_from_centers(axis):
    interior=(axis[:-1]+axis[1:])/2
    outer=[axis[0]-(axis[1]-axis[0])/2,axis[-1]+(axis[-1]-axis[-2])/2]
    return np.r_[outer[0],interior,outer[1]]


@dataclass
class Dispersion:
    centers: np.ndarray
    edges: np.ndarray
    valid: np.ndarray
    uncertain_nm: np.ndarray
    method: str
    fit: tuple
    held: tuple
    details: dict

    def public(self):
        inside=self.centers[self.valid]
        spacing=np.diff(self.centers)
        return {"physical_axis_method":self.method,"calibration":self.details,
                "calibrated_detector_columns":int(self.valid.sum()),
                "uncalibrated_detector_columns":int(self.valid.size-self.valid.sum()),
                "native_axis_range_nm":numbers([self.edges[0],self.edges[-1]]),
                "qualified_wavelength_range_nm":numbers([inside[0],inside[-1]]) if inside.size else None,
                "native_bin_width_nm_5_50_95":numbers(np.quantile(spacing,[.05,.5,.95])),
                "fit_lines":list(self.fit),"held_lines":list(self.held)}

    def wavelengths(self,x):
        return np.interp(x,np.arange(self.centers.size),self.centers)

    def projection_weights(self,band):
        return np.maximum(0.,np.minimum(band.stop,self.edges[1:])-np.maximum(band.start,self.edges[:-1]))


def documented_axis(native):
    if native.info.axis_nm is None:
        raise Error("This original has no documented wavelength axis. Fit recorded spectral lines.")
    centers=np.array(native.info.axis_nm,dtype=float)
    qualified=np.ones(centers.size,bool)
    return Dispersion(centers,_edges_from_centers(centers),qualified,np.full(centers.shape,np.nan),
                      "independent native band scale",(),(),{"original_manifest_sha256":digest(native.original_manifest),
                        "held_wavelength_validation":False,"between_column_rule":"midpoints of native wavelengths"})


def fit_axis(native,calibration,raw=None):
    opts=optional(raw,"Wavelength dispersion")
    if "line_marks" not in opts:
        return documented_axis(native)
    degree=int_option(opts,"dispersion_degree",1,1,3)
    minimum=numeric_option(opts,"minimum_line_row_support",.65,.15,1.)
    tolerance=numeric_option(opts,"maximum_held_error_nm",1.1,.001,20.)
    fraction=numeric_option(opts,"maximum_extrapolated_detector_fraction",0.,0.,.5)
    strict=boolean(opts.get("require_passing_held_lines",False),"Require passing independent line checks")
    marks=line_requests(native,opts["line_marks"],minimum)
    frames={}
    peaks=[]
    for mark in marks:
        key=mark.source.key
        if key not in frames:
            frames[key]=correct(mark.source,calibration,opts)
        peaks.append(line_peak(frames[key],mark))
    training=tuple(point for point in peaks if point.line.use=="fit")
    held=tuple(point for point in peaks if point.line.use=="held")
    if len(training)<degree+1:
        raise Error(f"Degree {degree} requires at least {degree+1} fitted optical marks.")
    used_training={(point.line.source.source_sha,point.line.apparent) for point in training}
    used_held={(point.line.source.source_sha,point.line.apparent) for point in held}
    if used_training&used_held:
        raise Error("A held wavelength needs independent original light for the same apparent position.")
    x=np.asarray([point.x for point in training])
    wave=np.asarray([point.line.apparent for point in training])
    uncertainty=np.asarray([point.noise for point in training])
    if np.unique(np.round(x,2)).size<degree+1:
        raise Error("Fitted optical marks do not cover enough distinct detector columns.")
    midpoint=(x.min()+x.max())/2
    scale=(x.max()-x.min())/2
    if scale<native.info.width*.07:
        raise Error("Fitted original line marks span under 14% of the detector.")
    coordinate=(x-midpoint)/scale
    design=np.polynomial.polynomial.polyvander(coordinate,degree)
    factors=1./uncertainty
    coefficients,_,rank,_=np.linalg.lstsq(design*factors[:,None],wave*factors,rcond=None)
    if rank<degree+1:
        raise Error("The wavelength fit does not resolve all requested polynomial terms.")
    projected=design@coefficients
    fit_err=projected-wave
    rmse=float(np.sqrt(np.mean(fit_err**2)))
    grid=np.arange(native.info.width,dtype=float)
    column=(grid-midpoint)/scale
    centers=np.polynomial.polynomial.polyval(column,coefficients)
    if np.any(np.diff(centers)<=0) or centers[0]<195 or centers[-1]>1600:
        raise Error("The fit needs an increasing, physically in-range wavelength scale across the camera.")
    outside=fraction*native.info.width
    valid=(grid>=x.min()-outside)&(grid<=x.max()+outside)
    if not np.any(valid):
        raise Error("The calibrated interval has no native detector centers.")
    fit_rows=tuple({**point.report(),"fitted_nm":report_number(given),"signed_error_nm":report_number(err)}
                   for point,given,err in zip(training,projected,fit_err))
    held_rows=[]
    for point in held:
        fitted=float(np.polynomial.polynomial.polyval((point.x-midpoint)/scale,coefficients))
        where=(x.min()-outside)<=point.x<=(x.max()+outside)
        err=fitted-point.line.apparent
        held_rows.append({**point.report(),"estimated_nm":report_number(fitted),"within_fitted_range":bool(where),
                          "signed_error_nm":report_number(err),"passes":bool(where and abs(err)<=tolerance)})
    passed=bool(held_rows) and all(row["passes"] for row in held_rows)
    if strict and not passed:
        raise Error("Independent wavelength calibration failed or has no held originals.")
    estimate=np.full(grid.shape,rmse)
    if held_rows:
        standard_error=np.sqrt(np.mean([row["signed_error_nm"]**2 for row in held_rows]))
        estimate=np.maximum(estimate,standard_error)
    estimate[~valid]=np.nan
    details={"polynomial_degree":degree,"basis_x_midpoint":report_number(midpoint),
             "basis_x_scale":report_number(scale),"wavelength_coefficients_nm":numbers(coefficients,10),
             "training_span_native_columns":numbers([x.min(),x.max()]),"fitted_rmse_nm":report_number(rmse),
             "held_tolerance_nm":tolerance,"held_wavelength_validation":passed,
             "maximum_extrapolated_detector_fraction":fraction}
    return Dispersion(centers,_edges_from_centers(centers),valid,estimate,
                      "weighted fit to native lamp marks",fit_rows,tuple(held_rows),details)


def dispersion_report(native,calibration,raw):
    fit=fit_axis(native,calibration,raw)
    return fit.public(),{"wavelength_nm":fit.centers,"band_edges_nm":fit.edges,
                         "calibrated_columns":fit.valid,"estimated_nm_sigma":fit.uncertain_nm}
