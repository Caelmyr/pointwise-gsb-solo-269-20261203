"""Qualify calibrated camera regions against independent capped and diffuser originals."""

from dataclasses import dataclass

import numpy as np

from .contracts import (Error, Window, boolean, int_option, mapping, numbers, numeric_option, optional,
                        report_number, scalar, sequence, token)
from .detector import fit_calibration


@dataclass(frozen=True)
class ReferencePoint:
    frame: object
    level: float
    role: str
    expected_adc_sigma: float


@dataclass
class QualityMap:
    label: str
    refs: tuple
    observed: np.ndarray
    residuals: np.ndarray
    tolerance: np.ndarray
    active: np.ndarray
    qualified: np.ndarray
    center: np.ndarray
    scatter: np.ndarray
    progress: list
    native_window: Window

    @property
    def jointly_observed(self):
        return self.observed.all(axis=0)

    @property
    def observed_once(self):
        return self.observed.any(axis=0)

    def overall(self):
        confirmed=self.active
        retained=confirmed&self.qualified
        full=confirmed.sum()
        common=self.jointly_observed
        polled=self.observed_once
        center=self.center[confirmed]
        scattered=self.scatter[confirmed]
        return {"kind":self.label,"native_window_xyxy":self.native_window.public(),
                "independent_levels":[ref.level for ref in self.refs],
                "independent_held_exposures":[point.frame.ref() for point in self.refs],
                "sites_supported_at_least_once":int(polled.sum()),"sites_supported_in_every_hold":int(common.sum()),
                "sites_at_required_prevalence":int(full),
                "qualified_native_sites":int(retained.sum()),"held_invalid_sites_at_required_prevalence":int((confirmed&~retained).sum()),
                "native_pass_rate":report_number(retained.sum()/full) if full else None,
                "site_median_residual_5_50_95_adc":numbers(np.quantile(center,[.05,.5,.95])) if center.size else None,
                "site_residual_mad_5_50_95_adc":numbers(np.quantile(scattered,[.05,.5,.95])) if scattered.size else None,
                "individual_exposure_checks":self.progress}


def _load_held_sources(native,values,reference_type,seen):
    settings=sequence(values,f"Independent held {reference_type} originals",1,18)
    assigned=[]
    for raw in settings:
        cfg=mapping(raw,"Independent radiometric reference")
        capture=native.frame(token(cfg.get("id"),"Held native camera ID"),roles=(("dark",) if reference_type=="dark" else ("flat","irradiance")))
        time_id=(capture.info.camera_tick,"clock")
        if capture.source_sha in seen or (time_id[0] is not None and time_id in seen):
            raise Error("Calibration and held radiometry must use independent original bytes and camera ticks.")
        seen.add(capture.source_sha)
        if time_id[0] is not None:
            seen.add(time_id)
        if reference_type=="dark":
            if "radiance" in cfg and cfg["radiance"]!=0:
                raise Error("A capped reference must carry zero specified incident light.")
            level=0.
        else:
            level=scalar(cfg.get("radiance"),"Certified held reference radiance",.000001,10000.)
            if capture.info.monitor_power is None:
                raise Error("Independent live diffuser calibration requires a measured native monitor reading.")
        meter_uncertainty=scalar(cfg.get("reference_adc_sigma",0.),"Independent certificate uncertainty (ADC)",0.,65535.)
        assigned.append(ReferencePoint(capture,level,reference_type,meter_uncertainty))
    return tuple(assigned)


def _training_signatures(model):
    keys=set()
    for frame in (*model.dark.sources,*model.flats):
        keys.add(frame.source_sha)
        if frame.info.camera_tick is not None:
            keys.add((frame.info.camera_tick,"clock"))
    return keys


def _point_map(point,calibration,window,config):
    record=point.frame
    dark,available,time_within=calibration.dark.for_frame(record,calibration.clip_dark_extrapolation)
    scaled=point.level*record.info.exposure_s*(record.info.monitor_power or 1.)
    predicted=dark.copy()
    known=available.copy()
    if point.role=="flat":
        predicted+=calibration.slope*scaled
        known&=calibration.qualified
    code=record.codes.astype(float)
    saturation=code>=calibration.saturation
    native=record.observed&known&~saturation&np.isfinite(predicted)
    per_pixel_dark=np.nan_to_num(calibration.dark.noise,nan=0.)
    model_spread=per_pixel_dark**2+point.expected_adc_sigma**2
    if scaled:
        # Photon shot noise and traversed flat response enter the pixel bound once.
        signal=np.maximum(calibration.slope*scaled,0)
        model_spread+=signal+(signal*np.nan_to_num(calibration.noise,nan=0.))**2
    cfg=optional(config,"Held site tolerance")
    multiplier=numeric_option(cfg,"uncertainty_multiplier",2.6,0.,20.)
    baseline=numeric_option(cfg,"absolute_adc_tolerance",4.5,.001,65534.)
    relative=numeric_option(cfg,"relative_photo_tolerance",.012,0.,1.)
    ranges=baseline+multiplier*np.sqrt(model_spread)+relative*abs(predicted-dark)
    diff=code-predicted
    valid=window.region(native)
    span=window.region(ranges)
    values=window.region(diff)
    only=values[valid]
    fits=abs(values)<=span
    information={"source":record.ref(),"reference_norm_radiance":point.level,"recorded_exposure_s":record.info.exposure_s,
                 "certified_native_uncertainty_adc":point.expected_adc_sigma,
                 "supported_native_sites":int(valid.sum()),"passing_native_sites":int((fits&valid).sum()),
                 "clipping_sites":int(window.region(saturation&record.observed).sum()),
                 "missing_original_sites":int((~window.region(record.observed)).sum()),
                 "known_dark_time_sites":int(window.region(time_within).sum()),
                 "reference_intensity_adc_5_50_95":numbers(np.quantile(window.region(predicted)[valid],[.05,.5,.95])) if valid.any() else None,
                 "median_absolute_observed_adc_departure":report_number(np.median(abs(only))) if only.size else None,
                 "largest_absolute_observed_adc_departure":report_number(max(abs(only))) if only.size else None}
    return valid,np.where(valid,values,np.nan),np.where(valid,span,np.nan),information


def _by_order(observed,valid):
    size=observed.shape
    seen=valid.sum(axis=0)
    center=np.full(size[1:],np.nan)
    spread=np.full(size[1:],np.nan)
    complete=seen>0
    if complete.any():
        sample=observed[:,complete]
        center[complete]=np.nanmedian(sample,axis=0)
        departures=abs(sample-center[complete])
        spread[complete]=np.nanmedian(departures,axis=0)*1.4826
    return center,spread


def _quality(label,chosen,cal,window,cfg):
    items=[_point_map(source,cal,window,cfg) for source in chosen]
    valid=np.asarray([item[0] for item in items])
    residuals=np.asarray([item[1] for item in items])
    tolerance=np.asarray([item[2] for item in items])
    min_count=int_option(cfg,"minimum_held_originals_per_site",1,1,len(items))
    minimum_fraction=numeric_option(cfg,"required_site_pass_fraction",1.,.05,1.)
    count=valid.sum(0)
    satisfied=valid&(abs(residuals)<=tolerance)
    fraction=np.divide(satisfied.sum(0),count,out=np.zeros(count.shape,float),where=count>0)
    active=count>=min_count
    qualified=active&(fraction>=minimum_fraction)
    center,variability=_by_order(residuals,valid)
    return QualityMap(label,chosen,valid,residuals,tolerance,active,qualified,center,variability,[item[3] for item in items],window)


def _separate_runs(bits):
    expanded=np.r_[False,bits,False]
    walk=expanded[1:].astype(int)-expanded[:-1]
    return zip(np.flatnonzero(walk==1),np.flatnonzero(walk==-1))


def _native_rejections(quality,max_detail):
    alive=quality.active
    rejected=alive&~quality.qualified
    digest=[]
    for raw_y,row in enumerate(rejected):
        if row.any():
            this_center=quality.center[raw_y]
            for left,right in _separate_runs(row):
                width=right-left
                first=quality.native_window.x0+left
                actual_y=quality.native_window.y0+raw_y
                measured=this_center[left:right]
                max_err=abs(measured).max()
                digest.append({"native_camera_y":actual_y,"from_x_inclusive":first,"until_x_exclusive":first+width,
                               "site_count":width,"worst_abs_median_adc_departure":report_number(max_err),
                               "median_signed_adc_departure":report_number(np.median(measured))})
    worst=sorted(digest,key=lambda row:(-row["worst_abs_median_adc_departure"],-row["site_count"],
                                       row["native_camera_y"],row["from_x_inclusive"]))
    return {"retained_failing_native_segments":worst[:max_detail],"total_failing_runs":len(worst)}


def _native_readout_axes(quality,min_fraction):
    count=quality.active.sum(axis=0)
    total=quality.active.shape[0]
    enough=count>=min_fraction*total
    passn=(quality.active&quality.qualified).sum(axis=0)
    fractions=np.divide(passn,count,out=np.full(count.shape,np.nan),where=enough)
    dead=np.flatnonzero(enough&(fractions<.8))+quality.native_window.x0
    broken=[]
    for x in dead[:36]:
        local=x-quality.native_window.x0
        broken.append({"original_native_x":int(x),"site_fraction_qualified":report_number(fractions[local]),
                       "observed_tested_sites":int(count[local]),"passing_native_count":int(passn[local])})
    return {"readout_column_coverage":min_fraction,"qualified_readout_columns":int(enough.sum()),
            "columns_with_under_80_percent_passing_sites":broken,"column_rejection_count":len(dead)},fractions


def quality_report(native,raw=None):
    cfg=optional(raw,"Independent radiometric inspection")
    calibrated=fit_calibration(native,cfg.get("calibration",{}))
    dark_set=cfg.get("withheld_dark")
    flat_set=cfg.get("withheld_flat")
    if dark_set is None and flat_set is None:
        raise Error("Select at least one held capped or lit camera original independent of model fit.")
    previously=_training_signatures(calibrated)
    w,h=native.info.width,native.info.height
    area=Window.read(cfg.get("window",native.info.defaults.public()),w,h,"Native detector quality area")
    configurations=[]
    if dark_set is not None:
        configurations.append(("dark",_load_held_sources(native,dark_set,"dark",previously)))
    if flat_set is not None:
        configurations.append(("flat",_load_held_sources(native,flat_set,"flat",previously)))
    publication=[]
    arrays={}
    outputs=[]
    threshold=numeric_option(cfg,"minimum_qualified_native_fraction",.85,.05,1.)
    maximum_rows=int_option(cfg,"maximum_failing_run_details",16,1,100)
    support_floor=numeric_option(cfg,"minimum_readout_column_coverage",.7,.05,1.)
    for kind,points in configurations:
        report=_quality(kind,points,calibrated,area,cfg)
        lines,columns=_native_readout_axes(report,support_floor)
        summary=report.overall()
        total_fraction=summary["qualified_native_sites"]/area.area
        qualified=bool(total_fraction>=threshold)
        outputs.append(qualified)
        publication.append({**summary,**_native_rejections(report,maximum_rows),**lines,
                            "tested_and_passing_fraction_of_requested_window":report_number(total_fraction),
                            "test_kind_qualifies":qualified})
        fields={"observed_native_sites":report.observed_once,"observed_in_all_originals":report.jointly_observed,
                "qualified":report.qualified,"median_residual_adc":report.center,"median_absolute_site_deviation":report.scatter,
                "readout_column_pass_fraction":columns}
        arrays.update({f"{kind}_{key}":value for key,value in fields.items()})
    return {"required_qualified_window_fraction":threshold,"detector_calibration":calibrated.report(),
            "independent_held_radiometry_passes":bool(outputs and all(outputs)),
            "independent_held_quality":publication},arrays
