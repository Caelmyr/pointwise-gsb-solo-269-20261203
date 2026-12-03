"""Peak widths, band area, and quantified missing intervals on physical wavelength bins."""

from dataclasses import dataclass

import numpy as np

from .contracts import Band, Error, boolean, numbers, numeric_option, optional, report_number, sequence
from .spectra import bin_weights, integrate


@dataclass(frozen=True)
class Interval:
    left: float
    right: float
    indices: np.ndarray

    @property
    def span(self):
        return self.right-self.left

    def public(self):
        return {"start_nm":report_number(self.left),"stop_nm":report_number(self.right),
                "width_nm":report_number(self.span),"native_bin_count":len(self.indices)}


def intervals(spectrum,band,registered):
    presented=bin_weights(spectrum.edges,band)
    within=registered&(presented>0)
    breaks=np.diff(np.r_[False,within,False].astype(int))
    for begin,end in zip(np.flatnonzero(breaks==1),np.flatnonzero(breaks==-1)):
        yield Interval(max(band.start,spectrum.edges[begin]),min(band.stop,spectrum.edges[end]),
                       np.arange(begin,end))


def _missing_intervals(spectrum,band):
    usable=list(intervals(spectrum,band,spectrum.valid))
    absent=list(intervals(spectrum,band,~spectrum.valid))
    if band.start<spectrum.edges[0]:
        absent.insert(0,Interval(band.start,min(band.stop,spectrum.edges[0]),np.empty(0,int)))
    if band.stop>spectrum.edges[-1]:
        absent.append(Interval(max(band.start,spectrum.edges[-1]),band.stop,np.empty(0,int)))
    return usable,absent


def _continuum_trace(spectrum,band,raw):
    difference=numeric_option(raw,"continuum_side_nm",8.,.0001,180.)
    clip=numeric_option(raw,"continuum_guard_nm",3.,0.,100.)
    left=Band(band.start-clip-difference,band.start-clip)
    right=Band(band.stop+clip,band.stop+clip+difference)
    values=[]
    for part in (left,right):
        measured=integrate(spectrum,part,minimum=.7)
        if not measured.qualified or measured.density is None:
            return None,None,{"continuum_available":False,"reason":"Observed native continuum does not cover both side bands.",
                              "side_windows_nm":[left.public(),right.public()]}
        values.append(measured)
    space=np.asarray([left.center,right.center])
    anchor=np.array([elt.density for elt in values])
    sigma=np.array([elt.uncertainty/elt.covered_nm for elt in values])
    xx=spectrum.wavelength
    fraction=(xx-space[0])/(space[1]-space[0])
    predicted=anchor[0]+fraction*(anchor[1]-anchor[0])
    error=np.hypot((1-fraction)*sigma[0],fraction*sigma[1])
    summary={"continuum_available":True,"continuum_from":"two physical side bands on the same original image",
             "side_windows_nm":[left.public(),right.public()],"side_observed_density":numbers(anchor),
             "side_density_sigma":numbers(sigma)}
    return predicted,error,summary


def _fit_peak_centroid(centers,chosen,members,uncertainty):
    if not members.any() or chosen[members].sum()<=0:
        return None,None
    norm=chosen[members].sum()
    x=centers[members]
    strength=chosen[members]
    peak=np.average(x,weights=strength)
    propagated=np.linalg.norm((x-peak)*uncertainty[members])/norm
    return float(peak),float(propagated)


def _crossing(wave,intensity,valid,maximum,index,step):
    half=maximum/2
    check=index+step
    while 0<=check<len(wave):
        if not valid[check]:
            return None
        movement=intensity[check]
        if movement<half:
            previous=check-step
            level=intensity[previous]-movement
            if level<=0:
                return None
            fraction=(half-movement)/level
            return float(wave[check]+fraction*(wave[previous]-wave[check]))
        check+=step
    return None


def _qualified_sides(left,right):
    if left is None or right is None:
        return False
    return left<right


def _interpolated_quantile(intervals,weights,target):
    available=np.cumsum(weights)
    if not len(available) or available[-1]<=0:
        return None
    cumulative=available[-1]*target
    row=min(int(np.searchsorted(available,cumulative)),len(available)-1)
    prior=available[row-1] if row else 0.
    if weights[row]<=0:
        return None
    portion=(cumulative-prior)/weights[row]
    from_,to=intervals[row]
    return float(from_+(to-from_)*portion)


def _quantiles(spectrum,band,intensity,qualified):
    w=bin_weights(spectrum.edges,band)
    accepted=qualified&(w>0)&(intensity>0)
    mass=w[accepted]*intensity[accepted]
    native=np.c_[np.maximum(spectrum.edges[:-1][accepted],band.start),
                 np.minimum(spectrum.edges[1:][accepted],band.stop)]
    result=[_interpolated_quantile(native,mass,p) for p in (.1,.25,.5,.75,.9)]
    return {f"measured_positive_weight_wavelength_p{p}":report_number(value) for p,value in zip((10,25,50,75,90),result)}


def _center_window(peak,valid,net,threshold):
    where=valid&(net>threshold)
    lo=peak
    hi=peak+1
    while lo>0 and where[lo-1]:
        lo-=1
    while hi<len(where) and where[hi]:
        hi+=1
    chosen=np.zeros(where.shape,bool)
    chosen[lo:hi]=True
    return chosen


def _analyze(spectrum,band,opts):
    measured=integrate(spectrum,band)
    present,absent=_missing_intervals(spectrum,band)
    spans=[part.span for part in absent]
    coverage={"raw_physical_band":measured.public(),"qualified_contiguous_intervals":[part.public() for part in present],
              "unmeasured_physical_intervals":[part.public() for part in absent],
              "largest_unobserved_span_nm":report_number(max(spans,default=0.)),
              "observed_intervals_no_interpolation":True}
    correction=boolean(opts.get("measure_local_continuum",False),"Measure external band continuum")
    if correction:
        background,background_sigma,observed=_continuum_trace(spectrum,band,opts)
    else:
        background=np.zeros(len(spectrum.wavelength))
        background_sigma=np.zeros_like(background)
        observed={"continuum_available":False,"reason":"The operator requested measured zero-background band metrics."}
    waves=spectrum.wavelength
    usable=spectrum.valid&(waves>=band.start)&(waves<=band.stop)
    extrema={}
    unavailable={}
    chosen=np.zeros_like(usable)
    residual=np.full_like(waves,np.nan)
    unknown=np.full_like(waves,np.nan)
    if usable.any() and background is not None:
        residual=spectrum.intensity-background
        unknown=np.hypot(spectrum.uncertainty,background_sigma)
        signal=np.where(usable,residual,-np.inf)
        mode=int(signal.argmax())
        amplitude=float(signal[mode])
        wave=float(waves[mode])
        native_sigma=float(unknown[mode])
        acceptable=numeric_option(opts,"minimum_peak_signal_to_noise",5.,0.,100.)
        pick=numeric_option(opts,"centroid_relative_floor",.1,.0001,.98)
        noise_floor=amplitude>=acceptable*native_sigma and amplitude>0
        if noise_floor:
            chosen=_center_window(mode,usable,residual,max(amplitude*pick,2*native_sigma))
            positive=np.maximum(residual,0)
            estimated,spread=_fit_peak_centroid(waves,positive,chosen,unknown)
            left=_crossing(waves,residual,usable,amplitude,mode,-1)
            right=_crossing(waves,residual,usable,amplitude,mode,1)
            qualifies=_qualified_sides(left,right)
            extrema={"native_peak_center_nm":report_number(wave),"native_peak_radiance":report_number(amplitude),
                     "peak_local_native_snr":report_number(amplitude/native_sigma) if native_sigma>0 else None,
                     "peak_center_native_x":int(spectrum.camera_columns[mode]),
                     "peak_centroid_nm":report_number(estimated),"peak_centroid_error_nm":report_number(spread),
                     "native_half_max_crossings_nm":numbers([left,right]),"both_half_max_sides_observed":qualifies,
                     "full_width_at_half_max_nm":report_number(right-left) if qualifies else None,
                     "centroid_contributing_bins":int(chosen.sum()),**_quantiles(spectrum,band,residual,usable)}
        else:
            unavailable={"reason":"Measured peak does not rise above the selected native noise criterion.",
                         "native_peak_signal":report_number(amplitude),"local_noise_sigma":report_number(native_sigma)}
    else:
        unavailable={"reason":"No usable native signal with the requested physical baseline is available."}
    draw={"measured_original_wavelength_nm":waves,"native_signal_after_baseline":residual,
          "native_signal_within_characterized_band":usable,"reported_centroid_native_window":chosen,
          "native_reported_uncertainty":unknown}
    return {**coverage,"continuum":observed,"qualified_peak_analysis":extrema or None,
            "unavailable_peak_reason":unavailable or None},draw


def band_characterization(profiles,raw=None):
    cfg=optional(raw,"Native peak analysis")
    limits=sequence(cfg.get("peaks_nm"),"Measured peak windows",1,7)
    bands=[Band.read(item,low=195.,high=1600.) for item in limits]
    if len({(band.start,band.stop) for band in bands})!=len(bands):
        raise Error("Enter each measured physical peak interval once.")
    records=[]
    plotted={}
    for k,reading in enumerate(profiles[:3],1):
        for i,band in enumerate(bands,1):
            info,trace=_analyze(reading,band,cfg)
            records.append({"source":reading.source.ref(),"requested_peak_band_nm":band.public(),**info})
            if k==1 or len(bands)<=3:
                prefix=f"peak_{k}_{i}_"
                plotted.update({prefix+name:values for name,values in trace.items()})
    return records,plotted
