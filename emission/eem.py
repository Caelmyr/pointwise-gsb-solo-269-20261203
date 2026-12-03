"""Physical excitation/emission maps from monitored, independently captured rows."""

from dataclasses import dataclass

import numpy as np

from .contracts import (Band, Error, boolean, choice, int_option, numbers, numeric_option,
                        optional, report_number, sequence, token, unique)
from .repeats import matrix_repeatability
from .spectra import ExtractSettings, bin_weights, extract, require_independent


@dataclass
class ExcitationGroup:
    wavelength: float
    aperture: tuple
    sources: tuple
    actual_wavelengths: tuple
    total_monitor_weight: float

    def report(self):
        return {"reference_excitation_nm":report_number(self.wavelength),
                "original_excitation_range_nm":numbers([min(self.actual_wavelengths),max(self.actual_wavelengths)]),
                "original_excitation_settings_nm":list(self.actual_wavelengths),"photometric_path":list(self.aperture),
                "measured_monitors_power_seconds":report_number(self.total_monitor_weight),
                "contributing_originals":[frame.ref() for frame in self.sources]}


@dataclass
class MatrixRow:
    group: ExcitationGroup
    radiance: np.ndarray
    uncertainty: np.ndarray
    support_count: np.ndarray
    native_coverage: np.ndarray
    qualified: np.ndarray
    replicated_rmse: np.ndarray

    def report(self):
        exists=self.qualified
        counts=self.support_count[exists]
        disagreements=self.replicated_rmse[np.isfinite(self.replicated_rmse)&exists]
        return {**self.group.report(),"supported_emission_bins":int(exists.sum()),
                "mean_independent_captures_per_qualified_bin":report_number(counts.mean()) if len(counts) else None,
                "median_overlapping_repeat_disagreement":report_number(np.median(disagreements)) if len(disagreements) else None,
                "typical_native_row_coverage":report_number(np.median(self.native_coverage[exists])) if exists.any() else None}


@dataclass
class EmissionMatrix:
    rows: tuple
    physical_wave: np.ndarray
    wave_edges: np.ndarray
    original_profiles: tuple
    mode: str
    minimum_repeats: int
    minimum_coverage: float

    @property
    def heat(self):
        return np.asarray([row.radiance for row in self.rows])

    @property
    def support(self):
        return np.asarray([row.qualified for row in self.rows])

    @property
    def excitation(self):
        return np.asarray([row.group.wavelength for row in self.rows])

    def export(self):
        return {"excitation_nm":self.excitation,"emission_nm":self.physical_wave,
                "emission_native_edges_nm":self.wave_edges,"intensity":self.heat,"valid":self.support,
                "estimated_sigma":np.asarray([row.uncertainty for row in self.rows]),
                "repeat_count":np.asarray([row.support_count for row in self.rows]),
                "native_coverage":np.asarray([row.native_coverage for row in self.rows]),
                "repeat_disagreement":np.asarray([row.replicated_rmse for row in self.rows])}

    def report(self):
        valid=self.support
        used=valid.sum()
        state=np.where(valid,self.heat,-np.inf)
        if used:
            i,j=np.unravel_index(np.argmax(state),state.shape)
            best={"excitation_nm":report_number(self.excitation[i]),
                  "emission_nm":report_number(self.physical_wave[j]),"radiance":report_number(state[i,j])}
        else:
            best=None
        return {"qualified_matrix_cells":int(used),"unsupported_matrix_cells":int(valid.size-used),
                "excitation_groups":len(self.rows),"native_emission_bins":len(self.physical_wave),
                "repeat_weighting":self.mode,"minimum_exposures_per_cell":self.minimum_repeats,"peak":best,
                "matrix_rows":[row.report() for row in self.rows]}


def select_frames(native,cfg,name="exposures",roles=("sample",),minimum=1):
    records=cfg.get(name)
    if records is None:
        selected=tuple(frame for frame in native.frames.values() if frame.info.role in roles)
    else:
        keys=unique([token(item,"Selected exposure") for item in sequence(records,name,minimum,80)],name)
        selected=tuple(native.frame(key,roles=roles) for key in keys)
    if len(selected)<minimum:
        raise Error(f"Select at least {minimum} qualifying independent originals.")
    used=set()
    for frame in selected:
        if frame.source_sha in used:
            raise Error(f"Selected original {frame.key} repeats an image.")
        used.add(frame.source_sha)
    return selected


def optical_aperture(frame):
    return (frame.info.optical_path,frame.info.filter_id,frame.info.stage)


def excitation_inputs(frames,raw,minimum=1):
    cfg=optional(raw,"Excitation grouping")
    width=numeric_option(cfg,"excitation_group_width_nm",.35,.001,12.)
    native_limit=boolean(cfg.get("single_photometric_path",True),"Require a single physical collection geometry")
    normal=boolean(cfg.get("require_pump_monitor",True),"Require independent physical excitation monitors")
    qualified=[]
    distinct_ticks=set()
    for frame in frames:
        if frame.info.excitation_nm is None:
            raise Error(f"Original {frame.key} has no recorded physical excitation.")
        if normal and frame.info.monitor_power is None:
            raise Error(f"Original {frame.key} has no measured excitation monitor.")
        tick=frame.info.camera_tick
        if tick is not None:
            if tick in distinct_ticks:
                raise Error(f"Original {frame.key} is mapped to a repeated acquisition clock.")
            distinct_ticks.add(tick)
        qualified.append(frame)
    apertures={optical_aperture(view) for view in qualified}
    if native_limit and len(apertures)!=1:
        raise Error("Group one measured collection path, filter and stage at a time for the excitation map.")
    groups=[]
    for aperture in sorted(apertures):
        views=sorted((view for view in qualified if optical_aperture(view)==aperture),
                     key=lambda view:(view.info.excitation_nm,view.key))
        block=[]
        lower=None
        for view in views:
            value=view.info.excitation_nm
            if lower is None:
                lower=value
            if value>lower+width:
                groups.append(_build_group(block,aperture))
                block=[]
                lower=value
            block.append(view)
        if block:
            groups.append(_build_group(block,aperture))
    if len(groups)<minimum:
        raise Error(f"At least {minimum} physical excitation settings must remain after grouping.")
    return tuple(sorted(groups,key=lambda group:(group.wavelength,group.aperture)))


def _monitor_energy(view):
    return (view.info.monitor_power or 1.)*view.info.exposure_s


def _build_group(frames,aperture):
    pumps=tuple(frame.info.excitation_nm for frame in frames)
    weights=np.asarray([_monitor_energy(frame) for frame in frames])
    return ExcitationGroup(float(np.average(pumps,weights=weights)),aperture,tuple(frames),pumps,float(weights.sum()))


def _average_row(group,profiles,mode,repeat_count,minimum_support):
    masks=np.array([profile.valid for profile in profiles],dtype=bool)
    coverage=np.array([profile.row_support for profile in profiles])
    values=np.array([profile.intensity for profile in profiles])
    uncertainty=np.array([profile.uncertainty for profile in profiles])
    count=masks.sum(axis=0)
    if mode=="independent inverse variance":
        positive=(uncertainty>1e-8)&masks
        weights=np.divide(1.,uncertainty**2,out=np.zeros_like(uncertainty),where=positive)
        weights[masks&~positive]=1e16
    elif mode=="recorded monitor exposure":
        monitors=np.asarray([_monitor_energy(view) for view in group.sources])[:,None]
        weights=np.where(masks,monitors,0.)
    else:
        weights=masks.astype(float)
    total=weights.sum(axis=0)
    valid=(count>=repeat_count)&(total>0)
    means=np.divide(np.where(masks,values*weights,0.).sum(axis=0),total,out=np.full(total.shape,np.nan),where=valid)
    masked_coverage=np.divide(np.where(masks,coverage,0.).sum(axis=0),count,
                              out=np.zeros(count.shape,float),where=count>0)
    valid &= masked_coverage>=minimum_support
    expected=np.sum(np.where(masks,(uncertainty*weights)**2,0.),axis=0)
    standard_error=np.divide(np.sqrt(expected),total,out=np.full(total.shape,np.nan),where=valid)
    residual_total=np.sum(np.where(masks,(values-means)**2,0),axis=0)
    repeat_std=np.sqrt(np.divide(residual_total,count-1,out=np.full(count.shape,np.nan),where=count>1))
    actual=np.fmax(standard_error,np.divide(repeat_std,np.sqrt(count),out=np.full(count.shape,np.nan),where=count>1))
    return MatrixRow(group,np.where(valid,means,np.nan),np.where(valid,actual,np.nan),
                     count,masked_coverage,valid,repeat_std)


def gather(native,calibration,axis,raw=None, *, frames=None,minimum_excitations=2):
    cfg=optional(raw,"Excitation-emission matrix")
    views=frames if frames is not None else select_frames(native,cfg,minimum=minimum_excitations)
    groups=excitation_inputs(views,cfg,minimum_excitations)
    settings=ExtractSettings.read(native,cfg)
    repeats=int_option(cfg,"minimum_repeats",1,1,12)
    mode=choice(cfg.get("repeat_weighting","recorded monitor exposure"),"Combine repeated captures",
                ("recorded monitor exposure","equal independent captures","independent inverse variance"))
    rows=[]
    all_spectra=[]
    for group in groups:
        profiles=tuple(extract(view,calibration,axis,settings,cfg) for view in group.sources)
        all_spectra.extend(profiles)
        rows.append(_average_row(group,profiles,mode,repeats,settings.min_row_support))
    first=all_spectra[0]
    return EmissionMatrix(tuple(rows),first.wavelength,first.edges,tuple(all_spectra),mode,repeats,
                          settings.minimum_band_coverage)


def excitation_curve(matrix,band):
    overlap=bin_weights(matrix.wave_edges,band)
    curve=[]
    for row in matrix.rows:
        mask=(overlap>0)&row.qualified
        width=float(overlap[mask].sum())
        energy=float(np.dot(overlap[mask],row.radiance[mask])) if width else None
        error=float(np.linalg.norm(overlap[mask]*row.uncertainty[mask])) if width else None
        curve.append({"excitation_nm":report_number(row.group.wavelength),"band_nm":band.public(),
                      "source_ids":[view.key for view in row.group.sources],"coverage_fraction":report_number(width/band.span),
                      "observed_integrated_radiance":report_number(energy),
                      "mean_radiance_over_observed_band":report_number(energy/width) if width else None,
                      "passes_band_coverage":bool(width/band.span>=matrix.minimum_coverage),
                      "estimated_integral_sigma":report_number(error)})
    return curve


def at_cell(matrix,excitation,emission):
    chosen=np.abs(matrix.excitation-excitation)
    if np.count_nonzero(np.isclose(chosen,chosen.min(),atol=1e-7,rtol=0))>1:
        raise Error("Two original rows are equally close. Select an exact measured excitation setting.")
    i=int(chosen.argmin())
    j=int(np.searchsorted(matrix.wave_edges,emission,"right")-1)
    if j<0 or j>=len(matrix.physical_wave):
        raise Error("The requested emission wavelength lies outside the calculated native window.")
    row=matrix.rows[i]
    sources=[]
    native_column=int(matrix.original_profiles[0].camera_columns[j])
    selected_set={frame.key for frame in row.group.sources}
    for profile in matrix.original_profiles:
        if profile.source.key in selected_set:
            sources.append({"original":profile.source.ref(),"native_x":native_column,
                            "measured_row_coverage":report_number(profile.row_support[j]),
                            "contributed":bool(profile.valid[j]),"radiance":report_number(profile.intensity[j])})
    return {"selected_excitation_nm":report_number(row.group.wavelength),"recorded_emission_nm":report_number(matrix.physical_wave[j]),
            "qualified":bool(row.qualified[j]),"underlying_exposures":sources,
            "radiance":report_number(row.radiance[j]),"estimated_sigma":report_number(row.uncertainty[j])}


def matrix_report(native,calibration,axis,raw=None):
    cfg=optional(raw,"Excitation-emission matrix")
    explicit=cfg.get("exposures")
    selected=select_frames(native,cfg,roles=("sample","holdout") if explicit is not None else ("sample",),minimum=2)
    matrix=gather(native,calibration,axis,cfg,frames=selected)
    summary=matrix.report()
    if "band_nm" in cfg:
        summary["physical_excitation_curve"]=excitation_curve(matrix,Band.read(cfg["band_nm"],low=195.,high=1600.))
    if "at_cell_nm" in cfg:
        xy=sequence(cfg["at_cell_nm"],"Physical excitation and emission point",2)
        ex,em=(numeric_option({"wave":q},"wave",1,195.,1600.) for q in xy)
        summary["cell_original_trace"]=at_cell(matrix,ex,em)
    exported=matrix.export()
    if "repeat_audit" in cfg:
        data, independent=matrix_repeatability(matrix,cfg["repeat_audit"])
        summary["original_repeatability"]=data
        exported.update(independent)
    return summary,exported
