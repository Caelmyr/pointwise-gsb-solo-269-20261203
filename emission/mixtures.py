"""Attribute observed emission to independently measured excitation-dependent sources."""

from dataclasses import dataclass

import numpy as np

from .contracts import (Band, Error, boolean, choice, mapping, numbers, numeric_option, optional,
                        report_number, scalar, sequence, text, unique)
from .eem import gather, select_frames
from .inference import Constraints, bounded_fit
from .spectra import bin_weights, weighted_similarity


@dataclass
class ReferenceSurface:
    name: str
    certified_scale: float
    matrix: object
    upper: float

    def report(self):
        return {"measured_source":self.name,"certified_source_strength":self.certified_scale,
                "maximum_physical_component":self.upper,"excitations_nm":numbers(self.matrix.excitation),
                "independent_originals":[spectrum.source.ref() for spectrum in self.matrix.original_profiles]}


@dataclass
class AttributionSet:
    used_row_maps: list
    target: object
    observed: np.ndarray
    error: np.ndarray
    supported: np.ndarray
    references: np.ndarray
    reference_noise: np.ndarray
    labels: tuple
    common_counts: list
    wavelengths_nm: np.ndarray

    def report(self):
        return {"original_excitation_row_count":len(self.target.rows),"joint_native_cells":int(self.supported.sum()),
                "sample_cells_with_missing_reference":int((self.target.support&~self.supported).sum()),
                "measured_rows_and_source_links":self.used_row_maps,
                "pairwise_qualified_source_shape_comparisons":self.common_counts}


def _read_reference(native,declaration,cal,axis,cfg):
    raw=mapping(declaration,"Independent emitting material")
    label=text(raw.get("label"),"Physical pure-source name",90)
    scale=scalar(raw.get("calibrated_source_strength"),"Independent reference intensity",1e-6,100000.)
    cap=scalar(raw.get("maximum_coefficient",15.),"Maximum source contribution",.0001,100000.)
    captures=select_frames(native,raw,"exposures",roles=("emission standard",),minimum=2)
    reference=gather(native,cal,axis,cfg,frames=captures,minimum_excitations=2)
    return ReferenceSurface(label,scale,reference,cap)


def _matching_excitation(target_row,reference,maximum):
    distances=abs(reference.matrix.excitation-target_row.group.wavelength)
    if float(distances.min())>maximum:
        return None
    ties=np.flatnonzero(np.isclose(distances,distances.min(),rtol=0,atol=1e-7))
    if len(ties)>1:
        return None
    return int(ties[0])


def _paired_map(target,references,maximum,band,strict_aperture):
    for standard in references:
        if not np.allclose(standard.matrix.wave_edges,target.wave_edges,atol=1e-7,rtol=0):
            raise Error("Material and independent pure-source maps need the same physical native wavelength grid.")
    band_pick=np.ones(len(target.physical_wave),bool) if band is None else bin_weights(target.wave_edges,band)>0
    views=target.heat.shape
    joint=np.zeros(views,bool)
    table=np.full([*views,len(references)],np.nan)
    errors=np.full_like(table,np.nan)
    links=[]
    for row_index,target_row in enumerate(target.rows):
        simult=target_row.qualified&band_pick
        mapped=[]
        for col,reference in enumerate(references):
            qualified=_matching_excitation(target_row,reference,maximum)
            if qualified is None:
                mapped.append({"source":reference.name,"matched_original_excitation_nm":None,"independent_reads":[]})
                simult=np.zeros_like(simult)
                continue
            surface=reference.matrix.rows[qualified]
            matching_path=target_row.group.aperture==surface.group.aperture
            detail={"source":reference.name,"matched_original_excitation_nm":report_number(surface.group.wavelength),
                    "physical_setup_matches":matching_path,"independent_reads":[view.ref() for view in surface.group.sources]}
            mapped.append(detail)
            if strict_aperture and not matching_path:
                simult=np.zeros_like(simult)
                continue
            table[row_index,:,col]=surface.radiance/reference.certified_scale
            errors[row_index,:,col]=surface.uncertainty/reference.certified_scale
            simult &= surface.qualified
        joint[row_index]=simult
        links.append({"material_excitation_nm":report_number(target_row.group.wavelength),
                      "native_material_originals":[view.ref() for view in target_row.group.sources],
                      "joint_supported_wavelength_cells":int(simult.sum()),"matching_references":mapped})
    contrasts=[]
    for i,first in enumerate(references):
        for k,other in enumerate(references[i+1:],i+1):
            left=table[:,:,i]
            right=table[:,:,k]
            common=np.isfinite(left)&np.isfinite(right)&joint
            contrasts.append({"one":first.name,"two":other.name,**weighted_similarity(left,right,common)})
    return AttributionSet(links,target,target.heat,np.asarray([row.uncertainty for row in target.rows]),
                          joint,table,errors,tuple(ref.name for ref in references),contrasts,target.physical_wave)


def _check_independence(withheld,material,references):
    originals=set()
    ticks=set()
    sources=[material.original_profiles]
    if withheld:
        sources.append(withheld.original_profiles)
    sources.extend(reference.matrix.original_profiles for reference in references)
    for part in sources:
        for profile in part:
            capture=profile.source
            stamp=capture.info.camera_tick
            if capture.source_sha in originals or (stamp is not None and stamp in ticks):
                raise Error("Attribution needs independent original bytes and capture indices through fit, purity and held scans.")
            originals.add(capture.source_sha)
            if stamp is not None:
                ticks.add(stamp)


def _fit_noise(table,unknown,default):
    refs=table.reference_noise[table.supported,:]
    target=table.error[table.supported]
    propagated=np.linalg.norm(refs*unknown[None,:],axis=1)
    return np.maximum(np.hypot(propagated,target),default)


def _inversion(data,physical,settings):
    p=len(physical)
    where=data.supported
    X=data.references[where,:]
    y=data.observed[where]
    if len(y)<4:
        raise Error("This emitting mixture has fewer than four native sample-and-standard measurement cells in common.")
    if len(y)>8000:
        raise Error("Restrict the emission window or excitation series for this optical inverse analysis.",status=413)
    standard_deviation=data.error[where]
    column_cap=np.array([reference.upper for reference in physical])
    tolerance=numeric_option(settings,"absolute_source_pattern_tolerance",.004,.000001,1e4)
    noise_floor=numeric_option(settings,"minimum_native_intensity_sigma",.00006,1e-9,100.)
    floor=numeric_option(settings,"minimum_source_rank_fraction",.008,1e-8,.2)
    ridge=numeric_option(settings,"source_fit_regularization",0.,0.,1.)
    options=Constraints(column_cap,tolerance,ridge,floor,noise_floor)
    first=bounded_fit(X,y,standard_deviation,data.labels,options,intervals=False)
    with_references=_fit_noise(data,first.coefficient,noise_floor)
    fitted=bounded_fit(X,y,with_references,data.labels,options)
    return fitted,options


def _material_closure(table,fit,options):
    selected=table.supported
    estimation=np.full(table.observed.shape,np.nan)
    estimation[selected]=table.references[selected,:]@fit.coefficient
    estimate_error=np.full(table.observed.shape,np.nan)
    estimate_error[selected]=_fit_noise(table,fit.coefficient,options.minimum_noise)
    residual=np.where(selected,table.observed-estimation,np.nan)
    bounds=np.maximum(options.absolute_tolerance,2*estimate_error)
    good=selected&(abs(residual)<=bounds)
    row_report=[]
    for i,source in enumerate(table.target.rows):
        span=selected[i,:]
        readings=residual[i,span]
        if len(readings):
            rmse=float(np.sqrt(np.mean(readings**2)))
            bias=float(np.mean(readings))
            maxabs=float(np.max(abs(readings)))
        else:
            rmse=bias=maxabs=None
        row_report.append({"measured_excitation_nm":report_number(source.group.wavelength),
                           "checked_native_emission_cells":int(span.sum()),"accepted_native_cells":int(good[i].sum()),
                           "spectral_bias":report_number(bias),"spectral_rmse":report_number(rmse),
                           "worst_cell_residual":report_number(maxabs)})
    whole=table.observed[selected]
    summary={"joint_supported_native_cells":int(selected.sum()),"within_native_cell_tolerance":int(good.sum()),
             "within_native_cell_tolerance_fraction":report_number(good.sum()/selected.sum()) if selected.any() else None,
             "spectral_residual_rmse":report_number(np.sqrt(np.nanmean(residual**2))) if whole.size else None,
             "matrix_rows":row_report}
    return summary,{"source_mix_prediction":estimation,"material_emission_matrix":table.observed,
                    "signed_prediction_residual":residual,"qualified_source_mix_cells":selected,
                    "residual_threshold":bounds,"cell_agrees":good}


def mixture_report(native,calibration,axis,raw=None):
    cfg=optional(raw,"Independent source attribution")
    refs=sequence(cfg.get("references"),"Pure multi-excitation source standards",2,7)
    known=[_read_reference(native,row,calibration,axis,cfg) for row in refs]
    unique([ref.name for ref in known],"Independent material source names")
    material=select_frames(native,cfg,"exposures",roles=("sample",),minimum=2)
    fitted=gather(native,calibration,axis,cfg,frames=material,minimum_excitations=2)
    kept=None
    if "held" in cfg:
        unused=select_frames(native,cfg,"held",roles=("holdout","sample"),minimum=1)
        kept=gather(native,calibration,axis,cfg,frames=unused,minimum_excitations=1)
    _check_independence(kept,fitted,known)
    maximum=numeric_option(cfg,"maximum_excitation_match_nm",.75,.001,15.)
    strict=boolean(cfg.get("require_identical_collection_geometry",True),"Require identical collection geometry")
    band=Band.read(cfg["band_nm"],low=195.,high=1600.) if "band_nm" in cfg else None
    first=_paired_map(fitted,known,maximum,band,strict)
    model,opts=_inversion(first,known,cfg)
    closure,draw=_material_closure(first,model,opts)
    summary={"real_pure_source_measurements":[reference.report() for reference in known],
             "fit":model.report(),"fit_support":first.report(),"training_closure":closure,"held_checked":False}
    arrays={**draw,"first_order_wavelength_nm":first.wavelengths_nm,"actual_excitation_nm":fitted.excitation,
            "source_compatible_minimum":model.lower,"source_compatible_maximum":model.upper,
            "measured_source_coefficients":model.coefficient}
    if kept:
        independent=_paired_map(kept,known,maximum,band,strict)
        report,held_draw=_material_closure(independent,model,opts)
        fraction=report["within_native_cell_tolerance_fraction"]
        minimum=numeric_option(cfg,"minimum_held_agreement_fraction",.87,.5,1.)
        summary.update({"held_support":independent.report(),"held_closure":report,
                        "held_checked":bool(independent.supported.any()),"independent_map_agreement_fraction_required":minimum,
                        "qualified_source_attribution":bool(fraction is not None and fraction>=minimum and model.estimable and model.success)})
        arrays.update({f"held_{key}":value for key,value in held_draw.items()})
    return summary,arrays
