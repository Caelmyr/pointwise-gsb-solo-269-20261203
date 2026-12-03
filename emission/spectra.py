"""Conservative extraction, integration, and comparison on native wavelength bins."""

from dataclasses import dataclass

import numpy as np

from .contracts import Band, Error, Window, boolean, choice, numbers, numeric_option, optional, report_number
from .detector import correct
from .dispersion import trace


@dataclass(frozen=True)
class ExtractSettings:
    window: Window
    sideband: Window | None
    min_row_support: float
    minimum_band_coverage: float
    reducer: str
    auto_background: bool

    @classmethod
    def read(cls,native,raw):
        cfg=optional(raw,"Spectral extraction")
        w,h=native.info.width,native.info.height
        sight=Window.read(cfg.get("window",native.info.defaults.public()),w,h,"Signal source window")
        background=cfg.get("background_window")
        side=None if background is None else Window.read(background,w,h,"Background window")
        if side:
            if side.x0>sight.x0 or side.x1<sight.x1:
                raise Error("The background window must span the full signal wavelength interval.")
            if side.y0<sight.y1 and side.y1>sight.y0:
                raise Error("Signal and background windows must use separate native detector rows.")
        minimum=numeric_option(cfg,"minimum_row_support",.68,.05,1.)
        band=numeric_option(cfg,"minimum_band_coverage",.86,.05,1.)
        reducer=choice(cfg.get("row_reducer","mean"),"Combine native measurements",("mean","median","sum"))
        target=boolean(cfg.get("subtract_measured_background",side is not None),"Subtract observed background trace")
        if target and side is None:
            raise Error("Select a separate observed background window for subtraction.")
        return cls(sight,side,minimum,band,reducer,target)

    def public(self):
        return {"signal_window_xyxy":self.window.public(),"row_reducer":self.reducer,
                "observed_background_subtracted":self.auto_background,"background_window_xyxy":self.sideband.public() if self.sideband else None,
                "minimum_native_row_fraction":self.min_row_support,"minimum_physical_band_coverage":self.minimum_band_coverage}


@dataclass(frozen=True)
class Spectrum:
    source: object
    wavelength: np.ndarray
    edges: np.ndarray
    intensity: np.ndarray
    uncertainty: np.ndarray
    valid: np.ndarray
    row_support: np.ndarray
    camera_columns: np.ndarray
    settings: ExtractSettings
    span_qualified: np.ndarray
    background: np.ndarray | None = None

    def assert_compatible(self,other):
        if self.wavelength.shape!=other.wavelength.shape or not np.allclose(self.edges,other.edges,atol=1e-8,rtol=0):
            raise Error("These native spectra do not share the same measured wavelength bins.")

    def report(self):
        present=self.intensity[self.valid]
        mask=self.valid
        peak_idx=None if not mask.any() else int(np.argmax(np.where(mask,self.intensity,-np.inf)))
        max_range=None if peak_idx is None else [self.edges[np.flatnonzero(mask)[0]],self.edges[np.flatnonzero(mask)[-1]+1]]
        return {"source":self.source.ref(),"extraction":self.settings.public(),
                "qualified_native_column_count":int(mask.sum()),"native_columns_in_window":len(mask),
                "native_dropped_by_coverage_or_quality":int((self.span_qualified&~mask).sum()),
                "calibrated_geometry_columns":int(self.span_qualified.sum()),
                "negative_measured_columns":int(np.count_nonzero(present<0)),
                "peak_nm":report_number(self.wavelength[peak_idx]) if peak_idx is not None else None,
                "peak_radiance":report_number(self.intensity[peak_idx]) if peak_idx is not None else None,
                "supported_native_wavelength_bounds_nm":numbers(max_range) if max_range is not None else None,
                "typical_intensity":report_number(np.median(present)) if present.size else None}

    def arrays(self):
        return {"physical_wavelength_nm":self.wavelength,"native_band_edges_nm":self.edges,
                "radiance":self.intensity,"estimated_sigma":self.uncertainty,"qualified_native_columns":self.valid,
                "calibrated_geometry_columns":self.span_qualified,
                "native_column":self.camera_columns,"native_row_support":self.row_support}


def _reducer(values,valid,sigma,window,mode):
    profile=trace(values,valid,sigma,window)
    if mode=="mean":
        return profile
    count=window.region(valid).sum(axis=0)
    if mode=="sum":
        profile.counts*=count
        profile.uncertainty*=count
        return profile
    actual=window.region(values)
    collected=window.region(valid)
    for i in np.nonzero(count)[0]:
        samples=actual[collected[:,i],i]
        profile.counts[i]=np.median(samples)
        if len(samples)>=3:
            between=1.253*1.4826*np.median(abs(samples-profile.counts[i]))/np.sqrt(len(samples))
            profile.uncertainty[i]=max(profile.uncertainty[i],between)
    return profile


def extract(frame,calibration,axis,settings,raw=None):
    processed=correct(frame,calibration,raw)
    expected=settings.window
    measured=_reducer(processed.values,processed.valid,processed.estimate_sigma,expected,settings.reducer)
    support=measured.coverage>=settings.min_row_support
    observed_background=None
    if settings.auto_background:
        measured_background=trace(processed.values,processed.valid,processed.estimate_sigma,settings.sideband)
        offset=expected.x0-settings.sideband.x0
        indexes=slice(offset,offset+expected.shape[1])
        observed_background=measured_background.counts[indexes]
        background_sigma=measured_background.uncertainty[indexes]
        if settings.reducer=="sum":
            count=expected.region(processed.valid).sum(axis=0)
            observed_background=observed_background*count
            background_sigma=background_sigma*count
        measured.counts-=observed_background
        measured.uncertainty=np.sqrt(measured.uncertainty**2+background_sigma**2)
        support &= (measured_background.coverage[indexes]>=settings.min_row_support)
    native_slice=slice(expected.x0,expected.x1)
    geometry=axis.valid[native_slice]
    valid=support&geometry&np.isfinite(measured.counts)&np.isfinite(measured.uncertainty)
    return Spectrum(frame,axis.centers[native_slice],axis.edges[expected.x0:expected.x1+1],
                    np.where(valid,measured.counts,np.nan),np.where(valid,measured.uncertainty,np.nan),
                    valid,measured.coverage,measured.camera_x,settings,geometry,observed_background)


@dataclass(frozen=True)
class Integral:
    band: Band
    covered_nm: float
    expected_nm: float
    qualified: bool
    energy: float | None
    density: float | None
    uncertainty: float | None
    actual_columns: int
    negative_energy: float

    def public(self):
        return {"band_nm":self.band.public(),"covered_nm":report_number(self.covered_nm),
                "fraction_of_requested_band_observed":report_number(self.covered_nm/self.expected_nm),
                "passes_native_coverage":self.qualified,"observed_integrated_radiance_nm":report_number(self.energy),
                "mean_over_observed_wavelength_radiance":report_number(self.density),
                "estimated_sigma_integrated_radiance_nm":report_number(self.uncertainty),
                "real_contributing_detector_columns":self.actual_columns,
                "retained_integrated_negative_radiance":report_number(self.negative_energy)}


def bin_weights(edges,band):
    starts=np.maximum(edges[:-1],band.start)
    stops=np.minimum(edges[1:],band.stop)
    return np.maximum(stops-starts,0.)


def integrate(spectrum,band,*,common=None,minimum=None):
    surveyed=bin_weights(spectrum.edges,band)
    where=spectrum.valid&(surveyed>0)
    if common is not None:
        if common.shape!=where.shape:
            raise Error("A common native support mask must match the spectral bins.")
        where &= common
    weights=surveyed[where]
    coverage=float(weights.sum())
    bottom=spectrum.settings.minimum_band_coverage if minimum is None else minimum
    qualify=coverage/band.span>=bottom
    actual=spectrum.intensity[where]
    uncertainty=spectrum.uncertainty[where]
    negative=float(np.dot(weights,np.minimum(actual,0)))
    if not coverage:
        return Integral(band,coverage,band.span,False,None,None,None,0,negative)
    sum_seen=float(np.dot(weights,actual))
    per_nm=sum_seen/coverage
    sigma=float(np.linalg.norm(weights*uncertainty))
    return Integral(band,coverage,band.span,qualify,sum_seen,per_nm,sigma,int(where.sum()),negative)


def compatible_shape(edges):
    if len(edges)<2 or not np.isfinite(edges).all() or np.any(np.diff(edges)<=0):
        raise Error("Target wavelength edges must be finite and increase strictly.")


def conservative_projection(spectrum,target_edges,min_coverage=.85):
    """Project radiance density, separately retaining exact observed target support."""
    target_edges=np.asarray(target_edges,dtype=float)
    compatible_shape(target_edges)
    n=len(target_edges)-1
    mass=np.zeros(n)
    wavelength_seen=np.zeros(n)
    variance=np.zeros(n)
    source_index=target_index=0
    source_edges=spectrum.edges
    while target_index<n and source_index<len(spectrum.valid):
        source_stop=source_edges[source_index+1]
        target_stop=target_edges[target_index+1]
        left=max(source_edges[source_index],target_edges[target_index])
        width=min(source_stop,target_stop)-left
        if width>0 and spectrum.valid[source_index]:
            mass[target_index]+=width*spectrum.intensity[source_index]
            variance[target_index]+=(width*spectrum.uncertainty[source_index])**2
            wavelength_seen[target_index]+=width
        if source_stop<=target_stop:
            source_index+=1
        if target_stop<=source_stop:
            target_index+=1
    coverage=wavelength_seen/np.diff(target_edges)
    qualified=(coverage>=min_coverage)&(wavelength_seen>0)
    values=np.divide(mass,wavelength_seen,out=np.full(n,np.nan),where=qualified)
    sigma=np.divide(np.sqrt(variance),wavelength_seen,out=np.full(n,np.nan),where=qualified)
    return values,sigma,coverage,qualified


def report_profiles(native,frames,calibration,axis,raw=None):
    cfg=optional(raw,"Spectral extraction")
    config=ExtractSettings.read(native,cfg)
    profiles=[extract(frame,calibration,axis,config,cfg) for frame in frames]
    if not profiles:
        raise Error("Select at least one independently measured source exposure.")
    bounds=cfg.get("band_nm")
    if bounds is None:
        middle=len(profiles[0].edges)//2
        lo=max(0,middle-max(1,middle//5))
        hi=min(len(profiles[0].edges)-1,middle+max(1,middle//5))
        bounds=profiles[0].edges[[lo,hi]].tolist()
    band=Band.read(bounds,low=195.,high=1600.)
    rows=[]
    arrays={}
    common=np.logical_and.reduce([profile.valid for profile in profiles])
    for index,measured in enumerate(profiles):
        rows.append({**measured.report(),"observed_band":integrate(measured,band).public(),
                     "common_support_band":integrate(measured,band,common=common).public()})
        for field,value in measured.arrays().items():
            arrays[f"trace_{index+1}_{field}"]=value
    if len(profiles)>=2:
        baseline=profiles[0]
        contrast=[]
        for other in profiles[1:]:
            baseline.assert_compatible(other)
            use=baseline.valid&other.valid
            measured_delta=other.intensity[use]-baseline.intensity[use]
            combined=np.hypot(other.uncertainty[use],baseline.uncertainty[use])
            contrast.append({"first":baseline.source.key,"second":other.source.key,"common_columns":int(use.sum()),
                             "radiance_rmse":report_number(np.sqrt(np.mean(measured_delta**2))) if use.any() else None,
                             "typical_paired_uncertainty":report_number(np.median(combined)) if use.any() else None})
    else:
        contrast=[]
    result={"band_nm":band.public(),"spectra":rows,"paired_support_comparisons":contrast}
    if "peak_analysis" in cfg:
        from .bands import band_characterization
        observations, detail=band_characterization(profiles,cfg["peak_analysis"])
        result["physically_measured_peaks"]=observations
        arrays.update(detail)
    return result,arrays


def require_independent(first,other,field):
    if first.source_sha==other.source_sha:
        raise Error(f"{field} must have separate original image bytes.")
    tick_a=first.info.camera_tick
    tick_b=other.info.camera_tick
    if tick_a is not None and tick_b is not None and tick_a==tick_b:
        raise Error(f"{field} use the same recorded acquisition clock.")


def ratios(numerator,denominator,absolute_floor):
    numerator.assert_compatible(denominator)
    valid=numerator.valid&denominator.valid&(denominator.intensity>absolute_floor)
    out=np.full(numerator.intensity.shape,np.nan)
    value=np.divide(numerator.intensity,denominator.intensity,out=out,where=valid)
    success=valid&np.isfinite(value)
    top=np.divide(numerator.uncertainty,denominator.intensity,out=np.full(out.shape,np.nan),where=success)
    bottom=np.divide(value*denominator.uncertainty,denominator.intensity,out=np.full(out.shape,np.nan),where=success)
    return value,np.hypot(top,bottom),success


def weighted_similarity(actual,estimated,valid,minimum=3):
    if int(valid.sum())<minimum:
        return {"qualified":False,"support":int(valid.sum()),"rmse":None,"cosine":None,"bias":None,"max_abs_delta":None}
    truth=actual[valid]
    model=estimated[valid]
    residual=model-truth
    denominator=np.linalg.norm(truth)*np.linalg.norm(model)
    return {"qualified":True,"support":int(valid.sum()),"rmse":report_number(np.sqrt(np.mean(residual**2))),
            "cosine":report_number(np.dot(truth,model)/denominator) if denominator>0 else None,
            "bias":report_number(np.mean(residual)),"max_abs_delta":report_number(np.max(abs(residual)))}
