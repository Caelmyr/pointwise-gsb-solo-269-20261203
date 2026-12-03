"""Identify source components when diffraction orders share apparent camera bins."""

from dataclasses import dataclass

import numpy as np

from .contracts import (Band, Error, boolean, choice, int_option, mapping, numbers, numeric_option,
                        optional, report_number, scalar, sequence, text, token, unique)
from .inference import Constraints, bounded_fit, held_check, predictive_range
from .order_shapes import order_shape_report
from .spectra import ExtractSettings, extract, integrate, require_independent, weighted_similarity


@dataclass
class Standard:
    exposure: object
    spectrum: object
    known_intensity: float
    physical_band: Band
    apparent_band: Band
    order: int
    strength: float
    mode: str
    noise: float
    coverage: float

    def public(self):
        return {"original":self.exposure.ref(),"certified_source_band_nm":self.physical_band.public(),
                "apparent_native_band_nm":self.apparent_band.public(),"diffraction_order":self.order,
                "certified_reference_intensity":self.known_intensity,"modeled_component":self.mode,
                "measured_reference_response_per_unit":report_number(self.strength),
                "estimated_reference_response_sigma":report_number(self.noise),
                "physical_native_wavelength_coverage":report_number(self.coverage)}


@dataclass
class Cassette:
    key: str
    filter_name: str
    direct: Standard
    leak: Standard
    band: Band
    samples: tuple
    held: tuple
    orange: Band | None

    @property
    def response(self):
        return (self.direct.strength,self.leak.strength)

    def public(self):
        seen=self.direct.spectrum.valid&self.leak.spectrum.valid
        left=self.direct.spectrum.intensity/self.direct.known_intensity
        right=self.leak.spectrum.intensity/self.leak.known_intensity
        only=(self.direct.spectrum.edges[:-1]<self.band.stop)&(self.direct.spectrum.edges[1:]>self.band.start)
        return {"id":self.key,"declared_measured_filter":self.filter_name,"apparent_mix_band_nm":self.band.public(),
                "emission_standard":self.direct.public(),"order_standard":self.leak.public(),
                "native_shape_agreement":weighted_similarity(left,right,seen&only),
                "release_band_nm":self.orange.public() if self.orange else None,
                "fitted_acquisitions":[record.ref() for record in self.samples],
                "independent_acquisitions":[record.ref() for record in self.held]}


def _parse_source(native,row,field,roles):
    return native.frame(token(row.get(field),field),roles=roles)


def atom_band(value,field):
    return Band.read(value,field,low=195.,high=1600.)


def _reference(native,body,name,window,calibration,axis,settings,cfg,camera_filter):
    raw=mapping(body,f"{name} physical source reference")
    roles=("emission standard","line calibration") if name=="emission" else ("order standard","line calibration")
    record=_parse_source(native,raw,"source",roles)
    if camera_filter and record.info.filter_id!=camera_filter:
        raise Error(f"Original {record.key} was observed with another filter.")
    actual=Band.read(raw.get("physical_band_nm"),"Certified physical source band",low=245.,high=1200.)
    if name=="emission":
        exponent=int_option(raw,"order",1,1,1)
    else:
        exponent=int_option(raw,"order",2,2,3)
    apparent=Band(actual.start*exponent,actual.stop*exponent)
    half=numeric_option(cfg,"maximum_reference_registration_nm",2.,.005,60.)
    accept=(apparent.start<=window.stop and apparent.stop>=window.start)
    center_distance=abs(apparent.center-window.center)
    if not accept or center_distance>half:
        raise Error("The chosen original physical standard does not calibrate this detector overlap in its recorded order.")
    profile=extract(record,calibration,axis,settings,cfg)
    measured=integrate(profile,window)
    if not measured.qualified or measured.density is None or measured.density<=0:
        raise Error(f"Physical standard {record.key} lacks positive radiance on sufficient native coverage.")
    exposure=scalar(raw.get("reference_intensity"),"Certified incident intensity",1e-8,1000000.)
    return Standard(record,profile,exposure,actual,apparent,exponent,measured.energy/exposure,name,
                    measured.uncertainty/exposure,measured.covered_nm/measured.expected_nm)


def _sample_ids(native,raw,field,roles):
    if raw is None:
        return ()
    values=unique([token(value,"Material original ID") for value in sequence(raw,field,1,48)],field)
    return tuple(native.frame(key,roles=roles) for key in values)


def _cassette(native,raw,window,calibration,axis,style,cfg):
    key=token(raw.get("id"),"Order separation setup ID")
    selected=raw.get("recorded_filter")
    selected=None if selected is None else text(selected,"Recorded physical filter",85)
    # Current acquisitions carry filter metadata. Preflight legacy archives have no such column.
    if native.info.kind=="emission-atlas-native/1" and selected is None:
        raise Error("Name the physically recorded filter for this order-separation setup.")
    measured=raw.get("release_band_nm")
    release_band=atom_band(measured,"Optical release verification band") if measured is not None else None
    direct=_reference(native,raw.get("emission_standard"),"emission",window,calibration,axis,style,cfg,selected)
    leak=_reference(native,raw.get("order_standard"),"overlapped higher-order",window,calibration,axis,style,cfg,selected)
    require_independent(direct.exposure,leak.exposure,"Order and emission standards")
    fitted=_sample_ids(native,raw.get("fit"),"Fitted specimen exposures",("sample","holdout"))
    held=_sample_ids(native,raw.get("held"),"Held specimen exposures",("sample","holdout"))
    for acquired in (*fitted,*held):
        if selected and acquired.info.filter_id!=selected:
            raise Error(f"Material {acquired.key} is not an observation made with filter {selected}.")
        require_independent(direct.exposure,acquired,"Emission reference and material original")
        require_independent(leak.exposure,acquired,"Order reference and material original")
    return Cassette(key,selected or key,direct,leak,window,fitted,held,release_band)


def _system(cassettes,calibration,axis,style,cfg):
    samples=[]
    already=set()
    independent_clock=set()
    for cassette in cassettes:
        for tag,records in (("fit",cassette.samples),("held",cassette.held)):
            for frame in records:
                if frame.source_sha in already or (frame.info.camera_tick is not None and frame.info.camera_tick in independent_clock):
                    raise Error("Each material original belongs to one fit or held cassette observation.")
                already.add(frame.source_sha)
                if frame.info.camera_tick is not None:
                    independent_clock.add(frame.info.camera_tick)
                profile=extract(frame,calibration,axis,style,cfg)
                mixed=integrate(profile,cassette.band)
                orange=integrate(profile,cassette.orange) if cassette.orange else None
                samples.append((frame,cassette,tag,mixed,orange))
    return samples


def _release(row):
    camera,cassette,tag,mixed,orange=row
    return {"specimen":camera.ref(),"optical_setup":cassette.key,"observation_use":tag,
            "direct_response_per_unit_nm":report_number(cassette.direct.strength),
            "order_response_per_unit_nm":report_number(cassette.leak.strength),
            "raw_overlap_band":mixed.public(),"separate_release_band":orange.public() if orange else None}


def _verify_single_pump(samples,cfg):
    allow=numeric_option(cfg,"maximum_common_sample_pump_delta_nm",.5,.001,40.)
    physical=[row[0].info.excitation_nm for row in samples]
    if any(value is None for value in physical):
        raise Error("The filter observations need original measured excitation metadata.")
    if max(physical)-min(physical)>allow:
        raise Error("Joint optical-order fitting requires the same physical pump setting for all specimen originals.")


def _spectral_reference_arrays(cassettes):
    arrays={}
    for i,cassette in enumerate(cassettes):
        prefix=f"response_{i+1}_"
        std=cassette.direct
        paired=std.spectrum.valid&cassette.leak.spectrum.valid
        arrays[prefix+"native_wavelength_nm"]=std.spectrum.wavelength
        arrays[prefix+"direct_emission_shape"]=std.spectrum.intensity/std.known_intensity
        arrays[prefix+"higher_order_shape"]=cassette.leak.spectrum.intensity/cassette.leak.known_intensity
        arrays[prefix+"shared_supported_bins"]=paired
    return arrays


def _held_element(row,estimate,allow,ok,box):
    measured=row[3].energy
    return {**_release(row),"projected_native_band_radiance":report_number(estimate),
            "observed_native_band_radiance":report_number(measured),
            "signed_prediction_error":report_number(estimate-measured),
            "fits_measured_independent_uncertainty":bool(ok),"absolute_tolerance":report_number(allow),
            "prediction_range_from_fit_compatible_models":numbers(box)}


def order_report(native,calibration,axis,raw=None):
    cfg=optional(raw,"Observed diffraction orders")
    band=atom_band(cfg.get("band_nm"),"Native overlap band")
    setups=[mapping(entry,"Original physical filter setup") for entry in
            sequence(cfg.get("setups"),"Recorded overlap configurations",1,14)]
    style=ExtractSettings.read(native,cfg)
    cassettes=[_cassette(native,entry,band,calibration,axis,style,cfg) for entry in setups]
    unique([setup.key for setup in cassettes],"Physical configuration IDs")
    seen_standards=set()
    for cassette in cassettes:
        for physical_reference in (cassette.direct,cassette.leak):
            stamp=physical_reference.exposure.source_sha
            if stamp in seen_standards:
                raise Error("Calibrate each physical order and each cassette with independently acquired originals.")
            seen_standards.add(stamp)
    samples=_system(cassettes,calibration,axis,style,cfg)
    if not samples:
        raise Error("The configured cassette analysis has no measured material originals.")
    _verify_single_pump(samples,cfg)
    fitting=[row for row in samples if row[2]=="fit" and row[3].qualified]
    held=[row for row in samples if row[2]=="held" and row[3].qualified]
    if not fitting:
        raise Error("No physically observed mix-band cells qualify for the requested order fit.")
    fit_response=np.asarray([row[1].response for row in fitting])
    samples_seen=np.asarray([row[3].energy for row in fitting])
    noise=np.asarray([row[3].uncertainty for row in fitting])
    tol=numeric_option(cfg,"absolute_sensor_mixture_tolerance",.012,.000001,1e5)
    upper=np.asarray([numeric_option(cfg,"maximum_direct_emission",5.,.00001,1e8),
                      numeric_option(cfg,"maximum_higher_order_light",5.,.00001,1e8)])
    model=bounded_fit(fit_response,samples_seen,noise,("nonelastic first-order emission","higher-order elastic source"),
                      Constraints(upper,tol,0.,numeric_option(cfg,"rank_relative_floor",.001,1e-8,.2),1e-5))
    independent=[]
    arrays=_spectral_reference_arrays(cassettes)
    if held:
        x_held=np.array([row[1].response for row in held])
        y_held=np.array([row[3].energy for row in held])
        spread_held=np.array([row[3].uncertainty for row in held])
        calculated,limits,acceptable=held_check(model,x_held,y_held,spread_held,tolerance=tol)
        intervals=predictive_range(model,x_held,upper,tol)
        independent=[_held_element(group,pred,lim,ok,box) for group,pred,lim,ok,box in
                     zip(held,calculated,limits,acceptable,intervals)]
        arrays.update({"held_calibrated_responses":x_held,"held_measured_radiance":y_held,"held_predicted_radiance":calculated})
    outcome=bool(independent) and all(row["fits_measured_independent_uncertainty"] for row in independent)
    summary={"native_overlap_band_nm":band.public(),"normal_uses_isolated_physical_order_standards":True,
             "measured_cassette_responses":[cassette.public() for cassette in cassettes],"observed_samples":[_release(row) for row in samples],
             "selected_fit":model.report(),"independent_cassette_observations":independent,
             "independent_cassette_checked":bool(independent),"independent_cassette_agrees":outcome,
             "qualification":"resolved and held" if outcome and model.estimable and model.success else
                             "pair of orders stays unresolved" if not model.estimable else "held check absent or disagrees"}
    arrays.update({"physical_mix_fit_design":fit_response,"measured_overlap_radiance":samples_seen,
                   "predicted_overlap_radiance":model.prediction,"overlap_radiance_noise":noise,
                   "fitted_physical_source_intensities":model.coefficient,
                   "compatible_intensity_lower_bounds":model.lower,"compatible_intensity_upper_bounds":model.upper})
    if "shape_analysis" in cfg:
        physically_resolved,spectral=order_shape_report(cassettes,style,calibration,axis,cfg,cfg["shape_analysis"],upper)
        arrays.update(spectral)
        summary["native_line_shape_fit"]=physically_resolved
    return summary,arrays
