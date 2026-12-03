"""Remove measured blank light and explicitly quarantine an elastic pump footprint."""

from dataclasses import dataclass, replace

import numpy as np

from .contracts import Band, Error, boolean, choice, numbers, numeric_option, optional, report_number, scalar, token
from .eem import optical_aperture
from .spectra import ExtractSettings, bin_weights, extract, integrate, require_independent


@dataclass
class BlankFit:
    target: object
    blank: object
    multiplier: float
    scale_error: float
    remainder: np.ndarray
    uncertainty: np.ndarray
    paired_support: np.ndarray
    anchors: np.ndarray
    summary: dict


def _blank_candidates(native,sample,settings):
    matched=[]
    ex=sample.info.excitation_nm
    tolerance=numeric_option(settings,"reference_excitation_tolerance_nm",.35,.001,40.)
    if ex is None:
        raise Error("The specimen needs a recorded physical pump wavelength.")
    for blank in native.with_role("blank"):
        pump=blank.info.excitation_nm
        if pump is None or abs(pump-ex)>tolerance:
            continue
        if optical_aperture(blank)!=optical_aperture(sample):
            continue
        if sample.source_sha==blank.source_sha:
            continue
        matched.append((abs(pump-ex),blank))
    return sorted(matched,key=lambda pair:(pair[0],pair[1].key))


def choose_reference(native,sample,cfg):
    if "blank" in cfg:
        blank=native.frame(token(cfg["blank"],"Empty-holder original"),roles=("blank",))
    else:
        bids=_blank_candidates(native,sample,cfg)
        if not bids:
            raise Error("Select an original empty holder in the same filter, stage and measured excitation.")
        if len(bids)>1 and np.isclose(bids[0][0],bids[1][0],atol=1e-7,rtol=0):
            raise Error("Several equally close original empty holders exist. Select the right acquisition.")
        blank=bids[0][1]
    require_independent(sample,blank,"Empty holder and sample")
    max_excitation_difference=numeric_option(cfg,"reference_excitation_tolerance_nm",.35,.001,40.)
    if blank.info.excitation_nm is None or sample.info.excitation_nm is None:
        raise Error("Both probes must have a separately recorded pump wavelength.")
    if blank.info.excitation_nm is not None and abs(blank.info.excitation_nm-sample.info.excitation_nm)>max_excitation_difference:
        raise Error("The empty holder was acquired at a different excitation setting.")
    if optical_aperture(blank)!=optical_aperture(sample):
        raise Error("The measured blank must use the specimen's stage, optical path and filter.")
    return blank


def _physical_scale(target,blank,cfg,common):
    method=choice(cfg.get("blank_scaling","measured pump and time"),"Blank intensity alignment",
                  ("measured pump and time","independent elastic anchors","fixed measured throughput"))
    value=1.
    error=0.
    anch=np.zeros(common.shape,bool)
    if method=="fixed measured throughput":
        value=numeric_option(cfg,"blank_multiplier",1.,.0001,20.)
        error=numeric_option(cfg,"blank_multiplier_sigma",0.,0.,10.)
    elif method=="independent elastic anchors":
        info=cfg.get("elastic_anchor_band_nm")
        if info is None:
            raise Error("Select the certified elastic reference band for blank alignment.")
        band=Band.read(info,low=195.,high=1600.)
        pulse=target.source.info.excitation_nm
        max_anchor_gap=numeric_option(cfg,"maximum_anchor_from_pump_nm",8.,.01,40.)
        if not band.start-max_anchor_gap<=pulse<=band.stop+max_anchor_gap:
            raise Error("Elastic reference anchors require physical overlap with the recorded pump.")
        minimum=numeric_option(cfg,"minimum_blank_reference",.003,1e-7,10.)
        anch=common&(bin_weights(blank.edges,band)>0)&(blank.intensity>minimum)&(target.intensity>0)
        if anch.sum()<3:
            raise Error("At least three positive native blank bins must support the measured elastic anchor.")
        ratios=target.intensity[anch]/blank.intensity[anch]
        value=float(np.median(ratios))
        error=float(1.4826*np.median(abs(ratios-value))/np.sqrt(len(ratios)))
        if not .015<=value<=20.:
            raise Error("The anchor requires an incompatible physical blank scale.")
    return value,error,anch,method


def blank_fit(target,blank,cfg):
    target.assert_compatible(blank)
    common=target.valid&blank.valid
    value,error,anch,method=_physical_scale(target,blank,cfg,common)
    delta=np.where(common,target.intensity-value*blank.intensity,np.nan)
    spread=np.where(common,np.sqrt(target.uncertainty**2+(value*blank.uncertainty)**2+(error*blank.intensity)**2),np.nan)
    both=int(common.sum())
    positive=(delta>0)&common
    negative=(delta<0)&common
    summary={"sample":target.source.ref(),"independent_empty_holder":blank.source.ref(),"blank_scaling":method,
             "blank_multiplier":report_number(value),"estimated_blank_multiplier_sigma":report_number(error),
             "scale_anchor_native_bin_count":int(anch.sum()),"paired_sample_and_blank_bins":both,
             "sample_bins_without_blank_data":int((target.valid&~blank.valid).sum()),
             "residual_positive_count":int(positive.sum()),"residual_negative_count":int(negative.sum()),
             "median_absolute_difference_if_measured":report_number(np.median(abs(delta[common]))) if both else None}
    return BlankFit(target,blank,value,error,delta,spread,common,anch,summary)


def _elastic_footprint(reference,measurement,cfg):
    wave=reference.wavelength
    pump=measurement.source.info.excitation_nm
    guard=numeric_option(cfg,"elastic_guard_nm",7.,.005,60.)
    limit=numeric_option(cfg,"maximum_scatter_extension_nm",25.,.1,180.)
    fraction=numeric_option(cfg,"scatter_blank_fraction",.07,.0001,1.)
    if limit<guard:
        raise Error("Maximum scatter extension must be at least the protected elastic guard width.")
    nearby=abs(wave-pump)<=guard
    expanded=abs(wave-pump)<=limit
    with_signal=reference.valid&nearby
    if not with_signal.any():
        return nearby,{"blank_pump_peak_nm":None,"additional_observed_elastic_bins":0,"elastic_pump_in_sampled_spectrum":False}
    strongest=int(np.argmax(np.where(with_signal,reference.intensity,-np.inf)))
    maximum=reference.intensity[strongest]
    footprint=nearby.copy()
    if maximum>0:
        accepted=reference.valid&expanded&(reference.intensity>maximum*fraction)
        start=strongest
        stop=strongest+1
        while start>0 and accepted[start-1]:
            start-=1
        while stop<len(wave) and accepted[stop]:
            stop+=1
        footprint[start:stop]=True
    summary={"blank_pump_peak_nm":report_number(wave[strongest]),"brightness_reference_at_pump":report_number(maximum),
             "additional_observed_elastic_bins":int((footprint&~nearby).sum()),"elastic_pump_in_sampled_spectrum":True}
    return footprint,summary


def pump_split(native,sample,calibration,axis,raw):
    cfg=optional(raw,"Measured blank and elastic separation")
    empty=choose_reference(native,sample,cfg)
    settings=ExtractSettings.read(native,cfg)
    observed=extract(sample,calibration,axis,settings,cfg)
    blank=extract(empty,calibration,axis,settings,cfg)
    model=blank_fit(observed,blank,cfg)
    quarantine,footprint=_elastic_footprint(blank,observed,cfg)
    enough=model.paired_support&~quarantine
    clean=replace(observed,intensity=np.where(enough,model.remainder,np.nan),
                  valid=enough,uncertainty=np.where(enough,model.uncertainty,np.nan))
    limit=numeric_option(cfg,"maximum_residual_elastic_radiance",.05,0.,100000.)
    measured_elastic=model.paired_support&quarantine
    elastic_values=abs(model.remainder[measured_elastic])
    peak=float(elastic_values.max()) if len(elastic_values) else None
    summary={**model.summary,**footprint,"measured_pump_nm":sample.info.excitation_nm,
             "quarantined_elastic_bins":int(quarantine.sum()),"paired_elastic_bins":int(measured_elastic.sum()),
             "measured_residual_elastic_peak":report_number(peak),"residual_elastic_limit":limit,
             "residual_elastic_passes":bool(peak<=limit) if peak is not None else None,
             "qualified_nonelastic_bins":int(enough.sum())}
    if "band_nm" in cfg:
        target=Band.read(cfg["band_nm"],low=195.,high=1600.)
        summary["native_sample_before_blank"]=integrate(observed,target).public()
        summary["matched_blank_corrected_nonelastic_band"]=integrate(clean,target).public()
    return summary,{"emission_nm":observed.wavelength,"sample_native":observed.intensity,"holder_blank":blank.intensity,
                    "blank_corrected_any_light":model.remainder,"qualified_nonelastic_radiance":clean.intensity,
                    "qualified_nonelastic_support":enough,"protected_elastic_bins":quarantine,
                    "physical_band_edges_nm":observed.edges,"paired_uncertainty":model.uncertainty,"scale_anchor_bins":model.anchors}
