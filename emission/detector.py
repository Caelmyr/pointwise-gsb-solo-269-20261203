"""Dark current, photoresponse, physical monitor calibration and native quality."""

from dataclasses import dataclass
import warnings

import numpy as np

from .contracts import (Error, Window, boolean, choice, int_option, integer, mapping, numbers, numeric_option,
                        optional, report_number, scalar, sequence, token, unique)


def use_sources(native, cfg, key, role, minimum=1):
    values=cfg.get(key)
    if values is None:
        found=native.with_role(role)
    else:
        ids=unique([token(value,key) for value in sequence(values,key,minimum,32)],key)
        found=[native.frame(key_,roles=(role,)) for key_ in ids]
    if len(found)<minimum:
        raise Error(f"Supply at least {minimum} independently recorded {role} exposures.")
    if len({frame.source_sha for frame in found})!=len(found):
        raise Error(f"The {role} references contain repeated original bytes.")
    return tuple(found)


def _median(data, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        return np.nanmedian(data,axis=axis)


def _robust_sigma(data, axis=0):
    center=_median(data,axis=axis)
    deviation=abs(data-np.expand_dims(center,axis=axis))
    return _median(deviation,axis=axis)*1.4826


def _fit_dark_line(exposures, decoded, observations):
    track=np.asarray(exposures,dtype=float)[:,None,None]
    common=observations.astype(np.float64)
    read=np.where(observations,decoded,0)
    c=common.sum(axis=0)
    sx=(track*common).sum(axis=0)
    sy=read.sum(axis=0)
    sxx=(track**2*common).sum(axis=0)
    sxy=(track*read).sum(axis=0)
    ref=c*sxx-sx*sx
    capable=(c>=2)&(ref>1e-12)
    intercept=np.divide(sxx*sy-sx*sxy,ref,out=np.full(c.shape,np.nan),where=capable)
    slope=np.divide(c*sxy-sx*sy,ref,out=np.full(c.shape,np.nan),where=capable)
    departure=np.where(observations,decoded-(intercept+track*slope),np.nan)
    rms=_robust_sigma(departure)
    endpoint=(np.min(np.where(observations,track,np.inf),axis=0),
              np.max(np.where(observations,track,-np.inf),axis=0))
    return intercept,slope,rms,capable,endpoint


@dataclass
class Dark:
    offsets: np.ndarray
    rates: np.ndarray
    noise: np.ndarray
    supported: np.ndarray
    encoded_times: tuple
    time_low: np.ndarray
    time_high: np.ndarray
    default_time: float
    sources: tuple
    pattern: str

    def for_frame(self,camera,clip_time):
        t=camera.info.exposure_s
        expected=self.offsets+self.rates*t
        within=(t>=self.time_low-1e-9)&(t<=self.time_high+1e-9)
        if self.pattern=="constant offset":
            within=self.supported.copy()
        acceptable=self.supported&within if clip_time else self.supported
        return expected,acceptable,within

    def report(self):
        rate=self.rates[self.supported]
        offset=self.offsets[self.supported]
        noise=self.noise[self.supported]
        return {"method":self.pattern,"dark_exposure_count":len(self.sources),
                "distinct_exposure_times_s":sorted(set(self.encoded_times)),
                "reference_coverage_pixels":int(self.supported.sum()),
                "median_offset_adc":report_number(_median(offset)) if len(offset) else None,
                "median_dark_rate_adc_per_second":report_number(_median(rate)) if len(rate) else None,
                "median_dark_residual_adc":report_number(_median(noise)) if len(noise) else None,
                "independent_originals":[row.ref() for row in self.sources]}


def build_dark(native,raw):
    cfg=optional(raw,"Dark calibration")
    views=use_sources(native,cfg,"dark_exposures","dark")
    choice_=choice(cfg.get("dark_model","constant offset"),"Dark model",("constant offset","exposure fit"))
    code_threshold=numeric_option(cfg,"clip_adc_above",65522,12,65535)
    codes=np.array([frame.codes for frame in views],dtype=float)
    observed=np.array([frame.observed for frame in views])&(codes<code_threshold)
    working=np.where(observed,codes,np.nan)
    seconds=tuple(frame.info.exposure_s for frame in views)
    if choice_=="exposure fit":
        if len(set(seconds))<2:
            raise Error("A dark-current fit requires at least two distinct measured exposure times.")
        zero,rate,sigma,valid,bounds=_fit_dark_line(seconds,codes,observed)
        limits=(np.where(valid,bounds[0],np.nan),np.where(valid,bounds[1],np.nan))
    else:
        zero=_median(working,axis=0)
        valid=np.isfinite(zero)
        rate=np.where(valid,0.,np.nan)
        sigma=_robust_sigma(working)
        limits=(np.full(valid.shape,min(seconds)),np.full(valid.shape,max(seconds)))
    return Dark(zero,rate,sigma,valid,seconds,*limits,float(np.median(seconds)),views,choice_)


@dataclass
class Calibration:
    dark: Dark
    slope: np.ndarray
    noise: np.ndarray
    support_count: np.ndarray
    qualified: np.ndarray
    flats: tuple
    levels: tuple
    clip_dark_extrapolation: bool
    saturation: float
    absolute_flat: bool

    def report(self):
        selected=self.slope[self.qualified]
        quality=self.noise[self.qualified]
        return {"independent_flat_count":len(self.flats),"physical_reference_levels":list(self.levels),
                "native_responsivity_sites":int(self.qualified.sum()),
                "unsupported_native_responsivity_sites":int(self.qualified.size-self.qualified.sum()),
                "physical_intensity_calibration":self.absolute_flat,
                "gain_range_adc_per_reference":numbers(np.quantile(selected,[.02,.5,.98])) if len(selected) else None,
                "calibration_relative_noise_median":report_number(_median(quality)) if len(quality) else None,
                "dark":self.dark.report(),"references":[view.ref() for view in self.flats]}


def _flat_levels(cfg, references, known):
    declared=cfg.get("flat_levels")
    if declared is None:
        if known is None:
            raise Error("Supply independent physical flat intensity levels before radiometric correction.")
        return tuple(known*(frame.info.monitor_power or 1.)*frame.info.exposure_s for frame in references),True
    labels=mapping(declared,"Independent flat radiances")
    if set(labels)!={frame.key for frame in references}:
        raise Error("Every included flat source must have a physical level, and unused sources must be omitted.")
    return tuple(scalar(labels[frame.key],"Measured flat energy",.000001,1e10) for frame in references),True


def fit_calibration(native,raw=None):
    opts=optional(raw,"Camera calibration")
    dark=build_dark(native,opts)
    selected=use_sources(native,opts,"flat_exposures","flat")
    if set(frame.source_sha for frame in selected)&set(frame.source_sha for frame in dark.sources):
        raise Error("The same bytes cannot serve both the capped dark and live flat references.")
    levels,absolute=_flat_levels(opts,selected,native.info.flat_scale)
    clip=boolean(opts.get("require_dark_time_coverage",True),"Require covered dark exposure times")
    minimum=numeric_option(opts,"minimum_gain",4,.001,500000)
    saturation=numeric_option(opts,"clip_adc_above",65522,12,65535)
    max_noise=numeric_option(opts,"flat_relative_spread_limit",.12,.0001,2.)
    min_count=int_option(opts,"minimum_flats_covering",1,1,len(selected))
    samples=[]
    for level,frame in zip(levels,selected):
        bias,ready,_=dark.for_frame(frame,clip)
        valid=ready&frame.observed&(frame.codes<saturation)
        corrected=np.where(valid,(frame.codes-bias)/level,np.nan)
        samples.append(corrected)
    raw_gains=np.asarray(samples)
    gain=_median(raw_gains,axis=0)
    count=np.isfinite(raw_gains).sum(axis=0)
    typical_noise=_robust_sigma(raw_gains)
    relative=np.divide(typical_noise,gain,out=np.full(gain.shape,np.nan),where=gain>0)
    support=(gain>=minimum)&(count>=min_count)&(relative<=max_noise)
    return Calibration(dark,gain,relative,count,support,selected,levels,clip,saturation,absolute)


@dataclass
class Corrected:
    frame: object
    values: np.ndarray
    valid: np.ndarray
    estimate_sigma: np.ndarray
    saturation: np.ndarray
    dark_time_supported: np.ndarray
    clamps: np.ndarray
    physical_pump_monitor: bool
    scale: float

    def public(self):
        checked=self.values[self.valid]
        spread=self.estimate_sigma[self.valid]
        valid_count=int(self.valid.sum())
        return {
            "source":self.frame.ref(),"saturated_original_pixels":int(self.saturation.sum()),
            "dark_within_sampled_exposure":int(self.dark_time_supported.sum()),
            "calibrated_supported_pixels":valid_count,
            "negative_radiance_retained_sites":int(np.count_nonzero(checked<0)),
            "nominal_exposure_monitor_normalization":self.scale,
            "independent_monitor_used":self.physical_pump_monitor,
            "clamped_negative_count":int(self.clamps.sum()),
            "real_intensity_percentiles_5_50_95":numbers(np.quantile(checked,[.05,.5,.95])) if valid_count else [None,None,None],
            "median_estimated_native_sigma":report_number(_median(spread)) if valid_count else None,
        }


def correct(frame,calibration,raw=None):
    settings=optional(raw,"Acquisition correction")
    grounded=boolean(settings.get("require_pump_monitor",True),"Require independent pump monitor")
    pulse=frame.info.monitor_power
    if grounded and pulse is None:
        raise Error(f"Original {frame.key} lacks an independent measured pump reference.")
    clock=frame.info.exposure_s
    factor=(pulse or 1.)*clock
    bias,dark_valid,within=calibration.dark.for_frame(frame,calibration.clip_dark_extrapolation)
    saturation=frame.observed&(frame.codes>=calibration.saturation)
    qualified=frame.observed&~saturation&calibration.qualified&dark_valid
    from_source=frame.codes.astype(np.float64)-bias
    intensity=np.divide(from_source,calibration.slope*factor,
                        out=np.full(from_source.shape,np.nan),where=qualified)
    shot_var=np.maximum(from_source,0)+np.nan_to_num(calibration.dark.noise**2,nan=0)
    physical_sigma=np.divide(np.sqrt(shot_var),calibration.slope*factor,
                             out=np.full(intensity.shape,np.nan),where=qualified)
    spread=np.sqrt(physical_sigma**2+(intensity*calibration.noise)**2)
    clamp=boolean(settings.get("clip_negative",False),"Show only nonnegative radiance")
    changed=qualified&(intensity<0) if clamp else np.zeros(qualified.shape,bool)
    return Corrected(frame,np.where(changed,0.,intensity),qualified,spread,saturation,within,changed,pulse is not None,factor)


def detector_report(native,frame,raw):
    model=fit_calibration(native,raw)
    measured=correct(frame,model,raw)
    return {"summary":{**model.report(),**measured.public()},"detector_model":model.report()},{
        "radiance":measured.values,"valid":measured.valid,"original_adc":frame.codes,
        "saturation":measured.saturation,"dark_offset_adc":model.dark.offsets,
        "flat_responsivity_adc":model.slope,"flat_observed_count":model.support_count,
        "estimated_site_error":measured.estimate_sigma,
    }


def _known_inputs(native,values):
    requests=[mapping(row,"Independent stationary reference") for row in
              sequence(values,"Stationary irradiance originals",3,40)]
    ids=unique([token(row.get("id"),"Reference exposure ID") for row in requests],"Irradiance original IDs")
    series=[]
    for key,body in zip(ids,requests):
        detector=native.frame(key)
        role=choice(body.get("use","fit"),"Exposure evidence role",("fit","held"))
        radiance=scalar(body.get("radiance"),"Certified radiance",0,1e6)
        series.append((detector,role,radiance))
    if len({frame.source_sha for frame, _,_ in series})!=len(series):
        raise Error("Reference irradiance original files must be independent.")
    return series


def _fit_line_by_site(table,points,masks):
    design=np.asarray(points,dtype=float)[:,None,None]
    exposure=np.asarray(table,dtype=float)
    available=np.asarray(masks,bool)
    offset,slope,spread,rank,_=_fit_dark_line(points,exposure,available)
    fitted=offset+design*slope
    err=np.where(available,abs(fitted-exposure),np.nan)
    envelope=np.nanquantile(err,.90,axis=0)
    return offset,slope,spread,rank,envelope


def hold_irradiance(native,raw):
    cfg=optional(raw,"Reference irradiance check")
    series=_known_inputs(native,cfg.get("references"))
    region=Window.read(cfg.get("window"),native.info.width,native.info.height)
    model=fit_calibration(native,raw)
    relative=numeric_option(cfg,"held_error_bound",.04,.000001,10)
    fitting=[(frame,amount) for frame,role,amount in series if role=="fit"]
    held=[(frame,amount) for frame,role,amount in series if role=="held"]
    if len(set(irradiance for _,irradiance in fitting))<2 or not held:
        raise Error("Use two different fitting levels and one truly independent held illumination.")
    corrected=[correct(frame,model,raw) for frame,_ in fitting]
    values=np.array([region.region(setting.values) for setting in corrected])
    covered=np.array([region.region(setting.valid) for setting in corrected])
    x=[reference for _,reference in fitting]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        offset,slope,noise,usable,fit_error=_fit_line_by_site(values,x,covered)
    rows=[]
    latest=np.full(usable.shape,np.nan)
    for frame,amount in held:
        exposure=correct(frame,model,raw)
        comparison=usable&region.region(exposure.valid)
        predicted=offset+slope*amount
        residual=np.where(comparison,region.region(exposure.values)-predicted,np.nan)
        latest=residual
        used=residual[comparison]
        rows.append({"source":frame.ref(),"certified_level":amount,"covered_independent_sites":int(comparison.sum()),
                     "median_signed_error":report_number(np.median(used)) if len(used) else None,
                     "p95_abs_error":report_number(np.quantile(abs(used),.95)) if len(used) else None,
                     "outside_independent_bound":int(np.count_nonzero(abs(used)>relative))})
    return {"summary":{"supported_fit_sites":int(usable.sum()),"fitting_reference_count":len(fitting),
                       "independent_certified_originals":len(held),"held_error_bound":relative,
                       "sum_held_native_violations":sum(row["outside_independent_bound"] for row in rows)},
            "table":rows,"native_window":region.public()},{
                "response_slope":slope,"response_offset":offset,"source_fit_noise":noise,"supported_fit":usable,
                "fit_p90_error":fit_error,"last_held_error":latest,
            }
