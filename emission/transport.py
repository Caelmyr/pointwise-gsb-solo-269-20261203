"""Direct path transmission measurements and independently checked inner-filter models."""

from dataclasses import dataclass, replace

import numpy as np

from .contracts import (Band, Error, boolean, choice, mapping, numbers, numeric_option,
                        optional, report_number, scalar, sequence, text, token, unique)
from .inference import Constraints, bounded_fit, held_check, predictive_range
from .spectra import ExtractSettings, bin_weights, extract, integrate, ratios, require_independent


@dataclass
class Transmission:
    sample: object
    empty: object
    trace: object
    reference: object
    minimum_empty: float
    ratio: np.ndarray
    noise: np.ndarray
    valid: np.ndarray
    excess: np.ndarray

    def band(self,band):
        weights=bin_weights(self.trace.edges,band)
        paired=self.trace.valid&self.reference.valid&(weights>0)
        band_reference=integrate(self.reference,band,common=paired)
        band_transmission=integrate(self.trace,band,common=paired)
        observe=band_reference.energy
        transmitted=band_transmission.energy
        rough=bool(observe is not None and observe>self.minimum_empty*band.span and band_reference.qualified)
        read=transmitted/observe if rough and transmitted is not None else None
        sigma=np.hypot(band_transmission.uncertainty/observe,read*band_reference.uncertainty/observe) if read is not None else None
        if read is None or read<=0:
            rough=False
        return {**band_transmission.public(),"passes_native_coverage":rough,
                "measured_transmission":report_number(read),"transmission_sigma":report_number(sigma),
                "incident_same_support_band_radiance":report_number(observe),
                "transmitted_same_support_band_radiance":report_number(transmitted),
                "absorbance_log10":report_number(-np.log10(read)) if read and read>0 else None,
                "native_pixels_above_passive_transmission":int((self.excess&(weights>0)).sum())}

    def report(self):
        data=self.ratio[self.valid]
        return {"specimen_transmission_original":self.sample.ref(),"empty_path_original":self.empty.ref(),
                "qualified_transmission_bins":int(self.valid.sum()),"bins_exceeding_passive_unity":int(self.excess.sum()),
                "transmission_5_50_95":numbers(np.quantile(data,[.05,.5,.95])) if len(data) else None}


def measure_transmission(native,sample,empty,calibration,axis,cfg):
    require_independent(sample,empty,"Specimen and empty transmission reference")
    settings=ExtractSettings.read(native,cfg)
    sight=extract(sample,calibration,axis,settings,cfg)
    flat=extract(empty,calibration,axis,settings,cfg)
    floor=numeric_option(cfg,"minimum_empty_throughput",.008,1e-7,10.)
    passive=numeric_option(cfg,"passive_transmission_tolerance",.06,.0001,1.)
    reference,spread,paired=ratios(sight,flat,floor)
    excess=paired&(reference>1+passive)
    strict=boolean(cfg.get("require_passive_transmission",True),"Require passive measured transmission")
    valid=paired&(reference>0)&np.isfinite(spread)
    if strict:
        valid &= ~excess
    return Transmission(sample,empty,sight,flat,floor,np.where(valid,reference,np.nan),np.where(valid,spread,np.nan),valid,excess)


def _transmission_for(native,raw,calibration,axis,cfg,cache):
    if raw is None:
        raise Error("Supply original specimen and empty geometry transmission references.")
    pair=sequence(raw,"Specimen and empty transmission IDs",2)
    keys=tuple(token(item,"Transmission reference original") for item in pair)
    if keys not in cache:
        sample,empty=(native.frame(key,roles=("transmission",)) for key in keys)
        cache[keys]=measure_transmission(native,sample,empty,calibration,axis,cfg)
    return cache[keys]


def _transfer_profile(spectrum,transmission,power,minimum,window=None):
    values=transmission.ratio
    uncertainty=transmission.noise
    valid=spectrum.valid&transmission.valid&(values>=minimum)
    if window is not None:
        valid &= bin_weights(spectrum.edges,window)>0
    attenuation=np.power(values,power)
    corrected=np.divide(spectrum.intensity,attenuation,out=np.full(values.shape,np.nan),where=valid)
    data_sigma=np.divide(spectrum.uncertainty,attenuation,out=np.full(values.shape,np.nan),where=valid)
    propagation=np.divide(abs(corrected*power)*uncertainty,values,out=np.full(values.shape,np.nan),where=valid)
    return replace(spectrum,intensity=corrected,uncertainty=np.hypot(data_sigma,propagation),valid=valid)


def _path_correction(native,frame,trans,calibration,axis,cfg,band):
    style=ExtractSettings.read(native,cfg)
    spectrum=extract(frame,calibration,axis,style,cfg)
    index=numeric_option(cfg,"collection_optical_depth_fraction",.5,0.,6.)
    threshold=numeric_option(cfg,"minimum_valid_sample_transmission",.17,1e-5,.999)
    pump_value=None
    pulse=frame.info.excitation_nm
    strength=numeric_option(cfg,"excitation_optical_depth_fraction",0.,0.,6.)
    if strength>0:
        if pulse is None:
            raise Error("Excitation-path transfer needs a recorded excitation wavelength.")
        span=numeric_option(cfg,"pump_transmission_half_width_nm",3.,.01,35.)
        probe=trans.band(Band(pulse-span,pulse+span))
        pump_value=probe["measured_transmission"]
        if not probe["passes_native_coverage"] or not pump_value or pump_value<threshold:
            raise Error("The measured physical pump transmission cannot support the requested inner-filter correction.")
    modeled=_transfer_profile(spectrum,trans,index,threshold)
    if strength>0:
        power=pump_value**strength
        modeled=replace(modeled,intensity=modeled.intensity/power,uncertainty=modeled.uncertainty/power)
    common=modeled.valid
    uncorrected=integrate(spectrum,band,common=common).public()
    corrected=integrate(modeled,band).public()
    summary={"original_sample":frame.ref(),"transmission_model":trans.report(),"target_transmission":trans.band(band),
             "assumed_emission_depth_fraction":index,"assumed_excitation_depth_fraction":strength,
             "measured_excitation_transmission":report_number(pump_value),
             "minimum_qualified_transmission":threshold,"band_nm":band.public(),
             "raw_measured_same_support":uncorrected,"inner_filter_corrected":corrected,
             "unsupported_after_transmission":int((spectrum.valid&~common).sum())}
    return summary,{"wavelength_nm":modeled.wavelength,"original_radiance":spectrum.intensity,
                    "measured_transmission":trans.ratio,"transmission_sigma":trans.noise,
                    "corrected_radiance":modeled.intensity,"qualified_radiance":common,
                    "radiance_sigma":modeled.uncertainty}


@dataclass
class PathObservation:
    camera: object
    profile: object
    transmission: Transmission
    target_band: Band
    donor_band: Band
    use: str
    same_path: str
    radiant_scale: float
    donor_scale: float
    target_transmission: float
    donor_transmission: float
    raw_target: float
    raw_sigma: float
    original_donor_radiance: float
    expected_absorbed_light: float
    level: float
    model_input_data: dict

    def describe(self):
        return {"original":self.camera.ref(),"use":self.use,"collection_path":self.same_path,
                "target_band_nm":self.target_band.public(),"donor_band_nm":self.donor_band.public(),
                "measured_target_transmission":report_number(self.target_transmission),
                "measured_donor_transmission":report_number(self.donor_transmission),
                "measured_target_radiance":report_number(self.raw_target),
                "measured_unabsorbed_donor_radiance":report_number(self.original_donor_radiance),
                "estimated_donor_light_absorbed":report_number(self.expected_absorbed_light),
                "physical_emission_scale":self.radiant_scale,"collection_transfer_scale":self.donor_scale,
                "measured_donor_radiance_in_ordinary_channel":report_number(self.level),
                "physical_references":self.transmission.report(),"supported_bands":self.model_input_data}

    def model_vectors(self):
        return (self.radiant_scale*self.target_transmission,
                self.donor_scale*self.expected_absorbed_light*self.target_transmission)


def _shared_band_quantities(profile,transmitted,band):
    report=integrate(profile,band)
    alongside=transmitted.band(band)
    if not report.qualified or not alongside["passes_native_coverage"]:
        return None
    if report.energy is None or report.covered_nm<=0:
        return None
    return report,alongside


def _path_observation(native,row,target,donor,calibration,axis,cfg,references,style):
    frame=native.frame(token(row.get("source"),"Path specimen exposure"),roles=("sample","holdout"))
    spec=extract(frame,calibration,axis,style,cfg)
    trans=_transmission_for(native,row.get("transmission"),calibration,axis,cfg,references)
    path=text(row.get("path_label",frame.info.optical_path),"Assigned measured path",85)
    use=choice(row.get("use","fit"),"Path observation use",("fit","held"))
    target_ok=_shared_band_quantities(spec,trans,target)
    donor_ok=_shared_band_quantities(spec,trans,donor)
    if target_ok is None or donor_ok is None:
        return frame,{"original":frame.ref(),"use":use,"collection_path":path,
                      "included":False,"reason":"Insufficient joint emission or transmission coverage.",
                      "measured_target_signal":integrate(spec,target).public(),
                      "measured_donor_signal":integrate(spec,donor).public(),
                      "target_transmission":trans.band(target),"donor_transmission":trans.band(donor)}
    target_level,target_ratio=target_ok
    measured_donor,donor_ratio=donor_ok
    actual_target=target_level.density
    target_t=target_ratio["measured_transmission"]
    donor_t=donor_ratio["measured_transmission"]
    if min(target_t,donor_t)<=0:
        raise Error(f"{frame.key} has a nonpositive path transmission.")
    raw_donor=donor_ok[0].density
    physical_donor=max(raw_donor/donor_t,0)
    absorbed=physical_donor*max(1-donor_t,0)
    radiant_scale=scalar(row.get("direct_reference_factor",1.),"Independent source reference scale",.000001,1e6)
    donor_scale=scalar(row.get("donor_collection_factor",1.),"Measured donor coupling scale",0.,400.)
    paired={"sample_target_nm_coverage":report_number(target_level.covered_nm/target_level.expected_nm),
            "sample_donor_nm_coverage":report_number(measured_donor.covered_nm/measured_donor.expected_nm),
            "transmission_target_nm_coverage":target_ratio["fraction_of_requested_band_observed"],
            "transmission_donor_nm_coverage":donor_ratio["fraction_of_requested_band_observed"]}
    data=PathObservation(frame,spec,trans,target,donor,use,path,radiant_scale,donor_scale,target_t,donor_t,actual_target,
                         target_level.uncertainty/target_level.covered_nm,physical_donor,absorbed,raw_donor,paired)
    return data,{**data.describe(),"included":True}


def transfer_model(native,calibration,axis,cfg):
    target=Band.read(cfg.get("band_nm"),"Measured emission band",low=195.,high=1600.)
    donor=Band.read(cfg.get("donor_band_nm"),"Independent donor band",low=195.,high=1600.)
    if target.start<donor.stop and target.stop>donor.start:
        raise Error("The donor and target emission windows must be spectrally separate.")
    rows=[mapping(row,"Optical path observation") for row in sequence(cfg.get("path_observations"),"Optical path observations",2,50)]
    style=ExtractSettings.read(native,cfg)
    refs={}
    used=set()
    ticks=set()
    known=[]
    output=[]
    for item in rows:
        reading,report=_path_observation(native,item,target,donor,calibration,axis,cfg,refs,style)
        original=reading.camera if isinstance(reading,PathObservation) else reading
        if original.source_sha in used or (original.info.camera_tick is not None and original.info.camera_tick in ticks):
            raise Error("The path fit and independent check use each physical acquisition only once.")
        used.add(original.source_sha)
        if original.info.camera_tick is not None:
            ticks.add(original.info.camera_tick)
        if isinstance(reading,PathObservation):
            known.append(reading)
        output.append(report)
    fit=[entry for entry in known if entry.use=="fit"]
    held=[entry for entry in known if entry.use=="held"]
    if not fit:
        raise Error("The measured optical path fit has no native observations with enough donor, target and transmission support.")
    X=np.asarray([entry.model_vectors() for entry in fit])
    y=np.asarray([entry.raw_target for entry in fit])
    sigma=np.asarray([entry.raw_sigma for entry in fit])
    tol=numeric_option(cfg,"fit_absolute_tolerance",.012,.000001,50.)
    caps=np.array([numeric_option(cfg,"maximum_direct_emission",5.,.001,100000.),
                   numeric_option(cfg,"maximum_donor_conversion",1.,.0001,20.)])
    options=Constraints(caps,tol,0.,numeric_option(cfg,"minimum_relative_rank",.001,.000000001,.2),.00005)
    model=bounded_fit(X,y,sigma,("direct nonelastic emission","absorbed donor re-emission"),options)
    modeled_rows=[{},{}]
    if held:
        response=np.asarray([entry.model_vectors() for entry in held])
        reading=np.asarray([entry.raw_target for entry in held])
        spread=np.asarray([entry.raw_sigma for entry in held])
        preds,tolerance,passing=held_check(model,response,reading,spread,tolerance=tol)
        envelope=predictive_range(model,response,caps,tol)
        held_output=[]
        for entry,prediction,limit,ok,bounds in zip(held,preds,tolerance,passing,envelope):
            held_output.append({**entry.describe(),"source_of_held_observation":"independent acquired optical image",
                                "fit_prelight_projection":report_number(prediction),"held_error":report_number(prediction-entry.raw_target),
                                "fit_compatible_held_range":numbers(bounds),"error_tolerance":report_number(limit),
                                "selected_fit_predicts_held":bool(ok)})
        modeled_rows=[held_output,[response,preds,reading]]
    summary={"analysis":"direct emission and donor-mediated transfer","band_nm":target.public(),"donor_band_nm":donor.public(),
             "usable_training_count":len(fit),"usable_held_count":len(held),"original_path_observations":output,
             "fit":model.report(),"held_measurements":modeled_rows[0],
             "independently_checked_rank":bool(held and model.estimable and model.success and all(row["selected_fit_predicts_held"] for row in modeled_rows[0]))}
    arrays={"fit_physical_response":X,"fit_observed_radiance":y,"fit_predicted_radiance":model.prediction,
            "fit_radiance_uncertainty":sigma,"nonnegative_component_intensity":model.coefficient,
            "compatible_component_low":model.lower,"compatible_component_high":model.upper}
    if held:
        held_response,predictions,native_values=modeled_rows[1]
        arrays.update({"held_physical_response":held_response,"held_native_radiance":native_values,"held_prefit_predictions":predictions})
    return summary,arrays


def transport_report(native,calibration,axis,raw=None):
    cfg=optional(raw,"Physical optical path")
    if "path_observations" in cfg:
        return transfer_model(native,calibration,axis,cfg)
    trans=_transmission_for(native,cfg.get("transmission"),calibration,axis,cfg,{})
    band=Band.read(cfg.get("band_nm"),low=195.,high=1600.)
    if "capture" in cfg:
        sample=native.frame(token(cfg["capture"],"Specimen emission original"),roles=("sample","holdout"))
        return _path_correction(native,sample,trans,calibration,axis,cfg,band)
    return {**trans.report(),"quantified_band":trans.band(band)},{"wavelength_nm":trans.trace.wavelength,
                  "measured_transmission":trans.ratio,"measured_transmission_uncertainty":trans.noise,
                  "qualified_transmission":trans.valid}
