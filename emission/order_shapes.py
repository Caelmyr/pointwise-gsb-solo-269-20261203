"""Check whether separately measured order standards distinguish detector line shapes."""

import numpy as np

from .contracts import Error, int_option, numbers, numeric_option, optional, report_number
from .inference import Constraints, bounded_fit, held_check
from .spectra import bin_weights, extract


def _fit_rows(cassette,profile,minimum):
    first=cassette.direct.spectrum
    last=cassette.leak.spectrum
    first.assert_compatible(last)
    first.assert_compatible(profile)
    width=bin_weights(profile.edges,cassette.band)
    active=first.valid&last.valid&profile.valid&(width>0)
    qualified_width=width[active].sum()
    if qualified_width/cassette.band.span<minimum:
        return None
    values=np.c_[first.intensity[active]/cassette.direct.known_intensity,
                 last.intensity[active]/cassette.leak.known_intensity]
    between=np.c_[first.uncertainty[active]/cassette.direct.known_intensity,
                  last.uncertainty[active]/cassette.leak.known_intensity]
    observed=profile.intensity[active]
    native=profile.camera_columns[active]
    y_noise=profile.uncertainty[active]
    return {"values":values,"unc":between,"observed":observed,"native_x":native,"original":profile.source.ref(),
            "wavelength_nm":profile.wavelength[active],"native_read_noise":y_noise,"apparent_width_nm":qualified_width,
            "cassette":cassette.key}


def _train(blocks,raw,caps):
    if not blocks:
        raise Error("The diffraction shape fit needs joint native specimen and isolated standard bins.")
    where=sum(len(block["observed"]) for block in blocks)
    maximum=int_option(raw,"maximum_usable_native_cells",2700,5,8000)
    if where>maximum:
        raise Error("Restrict original native wavelength windows for the diffraction shape fit.")
    setup=np.vstack([record["values"] for record in blocks])
    y=np.concatenate([record["observed"] for record in blocks])
    native_std=np.concatenate([record["native_read_noise"] for record in blocks])
    spread=np.vstack([record["unc"] for record in blocks])
    tol=numeric_option(raw,"measured_native_radiance_tolerance",.0012,1e-7,100.)
    uncertainty_floor=numeric_option(raw,"native_response_sigma_floor",.00012,1e-8,10.)
    rank=numeric_option(raw,"minimum_relative_shape_rank",.018,1e-8,.3)
    opts=Constraints(caps,tol,0.,rank,uncertainty_floor)
    first=bounded_fit(setup,y,native_std,("first-order emission","higher-order elastic"),opts,intervals=False)
    sigma=np.hypot(native_std,np.linalg.norm(spread*first.coefficient,axis=1))
    model=bounded_fit(setup,y,sigma,("first-order emission","higher-order elastic"),opts)
    return model,opts


def _probe_one(record,fit,tol):
    noise=np.hypot(record["native_read_noise"],np.linalg.norm(record["unc"]*fit.coefficient,axis=1))
    predictions,error,passed=held_check(fit,record["values"],record["observed"],noise,tolerance=tol)
    delta=predictions-record["observed"]
    accepted={"optical_filter":record["cassette"],"held_detector_original":record["original"],
              "actual_detector_column_range":[int(record["native_x"][0]),int(record["native_x"][-1])],
              "qualified_native_cells":len(passed),"outside_native_tolerance":int((~passed).sum()),
              "under_threshold_fraction":report_number(np.mean(passed)),
              "measured_wavelength_coverage_nm":report_number(record["apparent_width_nm"]),
              "absolute_shape_residual_rms":report_number(np.sqrt(np.mean(delta**2))),
              "largest_signed_radiance_residual":report_number(delta[np.argmax(abs(delta))])}
    originals={"measured":record["observed"],"estimated":predictions,"native_x":record["native_x"],
               "recorded_wavelength":record["wavelength_nm"],"tolerance":error,"passes":passed}
    return accepted,originals


def _joint_calibration_rows(cassettes):
    table=[]
    for cassette in cassettes:
        a=cassette.direct.spectrum
        b=cassette.leak.spectrum
        active=a.valid&b.valid&(bin_weights(a.edges,cassette.band)>0)
        if not active.any():
            continue
        one=a.intensity[active]/cassette.direct.known_intensity
        two=b.intensity[active]/cassette.leak.known_intensity
        power=float(np.dot(one,two))
        denom=np.linalg.norm(one)*np.linalg.norm(two)
        contrast=power/denom if denom>1e-12 else None
        mass_ratio=np.linalg.norm(two)/np.linalg.norm(one) if np.linalg.norm(one)>1e-12 else None
        table.append({"original_filter":cassette.key,"input_originals":[a.source.ref(),b.source.ref()],
                      "native_wavelength_cells":int(active.sum()),"native_shape_collinearity_cosine":report_number(contrast),
                      "higher_to_first_order_response_norm":report_number(mass_ratio),
                      "qualified_wavelength_range_nm":numbers([a.wavelength[active][0],a.wavelength[active][-1]])})
    return table


def order_shape_report(cassettes,style,calibration,axis,extraction,settings,caps):
    cfg=optional(settings,"Calibrated native line-shape fit")
    minimum=numeric_option(cfg,"minimum_joint_shape_band_fraction",.76,.05,1.)
    training=[]
    held=[]
    missing=[]
    for cassette in cassettes:
        for role,values in (("fit",cassette.samples),("held",cassette.held)):
            for original in values:
                profile=extract(original,calibration,axis,style,extraction)
                described=_fit_rows(cassette,profile,minimum)
                if described is None:
                    missing.append({"role":role,"recorded_cassette":cassette.key,"capture":original.ref()})
                elif role=="fit":
                    training.append(described)
                else:
                    held.append(described)
    found,tolerance=_train(training,cfg,caps)
    validation=[]
    figures={"shape_native_design":found.design,"shape_training_original":found.observed,
             "shape_training_fit":found.prediction,"shape_native_training_standardized_delta":found.residual_sigma,
             "shape_resolved_component_estimates":found.coefficient}
    for i,source in enumerate(held,1):
        report,curves=_probe_one(source,found,tolerance.absolute_tolerance)
        validation.append(report)
        for key,value in curves.items():
            if i<=5:
                figures[f"shape_check_{i}_{key}"]=value
    threshold=numeric_option(cfg,"minimum_passing_held_wavelength_fraction",.87,.05,1.)
    validates=bool(validation and all(card["under_threshold_fraction"]>=threshold for card in validation))
    return {"resolution":found.report(),"shape_standard_comparisons":_joint_calibration_rows(cassettes),
            "excluded_observations_for_native_shape":missing,"physical_wavelength_support_requirement":minimum,
            "required_independent_native_cell_acceptance":threshold,"held_originals":validation,
            "qualified_at_original_detector_scale":bool(found.estimable and found.success and validates)},figures
