"""Bounded optical inverse fitting with explicit identifiability and feasible intervals."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, lsq_linear

from .contracts import Error, numbers, report_number


@dataclass(frozen=True)
class Constraints:
    upper_bound: np.ndarray
    absolute_tolerance: float
    regularization: float
    rank_fraction: float
    minimum_noise: float


@dataclass
class Inversion:
    design: np.ndarray
    observed: np.ndarray
    observation_sigma: np.ndarray
    prediction: np.ndarray
    coefficient: np.ndarray
    rank: int
    singular_values: np.ndarray
    condition: float
    lower: np.ndarray
    upper: np.ndarray
    within_uncertainty: np.ndarray
    estimable: bool
    success: bool
    relative_fit_error: float
    residual_sigma: np.ndarray
    labels: tuple
    retained_scale: np.ndarray
    resolution: float

    @property
    def residual(self):
        return self.observed-self.prediction

    def report(self):
        if len(self.observed):
            rms=float(np.sqrt(np.mean(self.residual**2)))
            worst=float(np.max(abs(self.residual)))
            typical=float(np.median(abs(self.residual_sigma)))
        else:
            rms=worst=typical=None
        parameters=[]
        for i,name in enumerate(self.labels):
            parameters.append({"component":name,"nonnegative_estimate":report_number(self.coefficient[i]),
                               "smallest_observation_compatible":report_number(self.lower[i]),
                               "largest_observation_compatible":report_number(self.upper[i]),
                               "weighted_design_column_scale":report_number(self.retained_scale[i]),
                               "interval_width":report_number(self.upper[i]-self.lower[i])})
        return {"fit_usable":self.success,"rank_resolves_all_physical_components":self.estimable,
                "observation_count":len(self.observed),"modeled_components":len(self.labels),
                "weighted_rank":self.rank,"scaled_design_singular_values":numbers(self.singular_values,10),
                "conditioning":report_number(self.condition),"relative_spectral_rmse":report_number(self.relative_fit_error),
                "native_residual_rmse":report_number(rms),"worst_reading_residual":report_number(worst),
                "typical_absolute_standardized_residual":report_number(typical),
                "readings_outside_independent_tolerance":int((~self.within_uncertainty).sum()),
                "resolution_floor_relative_singular_value":self.resolution,"estimates":parameters}


def _shape(X,y,sigma,labels,options):
    X=np.asarray(X,dtype=float)
    y=np.asarray(y,dtype=float)
    sigma=np.asarray(sigma,dtype=float)
    p=len(labels)
    if X.ndim!=2 or X.shape!=(len(y),p) or sigma.shape!=y.shape or y.ndim!=1:
        raise Error("The inverse model dimensions do not match its physical observations.",status=422)
    if p<1 or p>24 or not np.isfinite(X).all() or not np.isfinite(y).all() or not np.isfinite(sigma).all():
        raise Error("Inverse measurements need finite design, meter readings and uncertainty.",status=422)
    limits=np.asarray(options.upper_bound,dtype=float)
    if limits.shape!=(p,) or (limits<=0).any() or not np.isfinite(limits).all():
        raise Error("Every physical component requires a finite positive bound.",status=422)
    if len(X)>64000:
        raise Error("There are too many usable cells for one bounded optical fit.",status=413)
    if (sigma<0).any() or options.minimum_noise<=0 or options.absolute_tolerance<0 or options.regularization<0:
        raise Error("An inverse fit requires nonnegative physical uncertainty and a positive noise floor.")
    return X,y,np.maximum(sigma,options.minimum_noise),limits


def feasibility_system(design,observed,tolerance):
    lower=observed-tolerance
    upper=observed+tolerance
    return np.concatenate([design,-design],axis=0),np.r_[upper,-lower]


def _small_tolerance(center,independent,absolute):
    float_margin=np.maximum(1e-12,abs(center)*1e-12)
    return np.maximum(absolute,independent*2)+float_margin


def _physical_extent(X,y,tolerance,bounds,labels):
    p=len(labels)
    matric,cap=feasibility_system(X,y,tolerance)
    base=linprog(np.zeros(p),A_ub=matric,b_ub=cap,bounds=bounds,method="highs")
    if not base.success:
        return np.full(p,np.nan),np.full(p,np.nan),False
    lows=np.full(p,np.nan)
    highs=np.full(p,np.nan)
    for j in range(p):
        objective=np.zeros(p)
        objective[j]=1
        low=linprog(objective,A_ub=matric,b_ub=cap,bounds=bounds,method="highs")
        high=linprog(-objective,A_ub=matric,b_ub=cap,bounds=bounds,method="highs")
        if low.success:
            lows[j]=max(0,low.x[j])
        if high.success:
            highs[j]=min(bounds[j][1],high.x[j])
    return lows,highs,bool(np.isfinite(lows).all() and np.isfinite(highs).all())


def bounded_fit(X,y,uncertainty,labels,options, *, intervals=True):
    source,y,stdev,maxima=_shape(X,y,uncertainty,labels,options)
    p=len(labels)
    if len(y)==0:
        raise Error("There are no jointly observed native wavelength cells for this optical fit.")
    weighted=source/stdev[:,None]
    target=y/stdev
    column_scale=np.linalg.norm(weighted,axis=0)
    usable_scale=np.where(column_scale>1e-12,column_scale,1.)
    X_norm=weighted/usable_scale[None,:]
    spectrum=np.linalg.svd(X_norm,compute_uv=False)
    largest=float(spectrum[0]) if len(spectrum) else 0.
    min_singular=max(options.rank_fraction*largest,1e-12)
    rank=int(np.count_nonzero(spectrum>=min_singular))
    condition=float(largest/spectrum[-1]) if rank==p and spectrum[-1]>0 else float("inf")
    if options.regularization:
        stabilize=np.diag(np.sqrt(options.regularization)/usable_scale)
        solve_x=np.r_[X_norm,stabilize]
        solve_y=np.r_[target,np.zeros(p)]
    else:
        solve_x,solve_y=X_norm,target
    fitted=lsq_linear(solve_x,solve_y,bounds=(np.zeros(p),maxima*usable_scale),
                      method="trf",max_iter=350,tol=1e-10)
    coeff=np.maximum(0,np.minimum(maxima,fitted.x/usable_scale))
    calculated=source@coeff
    tol=_small_tolerance(y,stdev,options.absolute_tolerance)
    residual=y-calculated
    accepted=abs(residual)<=tol
    if intervals:
        low,high,possible=_physical_extent(source,y,tol,list(zip(np.zeros(p),maxima)),labels)
    else:
        low,high,possible=np.full(p,np.nan),np.full(p,np.nan),bool(accepted.all())
    values=np.linalg.norm(y)
    rms_ratio=np.linalg.norm(residual)/max(values,1e-12)
    return Inversion(source,y,stdev,calculated,coeff,rank,spectrum,condition,low,high,accepted,
                     rank==p,bool(fitted.success and possible),float(rms_ratio),
                     residual/stdev,tuple(labels),column_scale,options.rank_fraction)


def held_check(fit,design,observed,uncertainty, *, tolerance):
    X=np.asarray(design,dtype=float)
    actual=np.asarray(observed,dtype=float)
    spread=np.asarray(uncertainty,dtype=float)
    if X.ndim!=2 or X.shape!=(len(actual),len(fit.coefficient)) or actual.ndim!=1 or actual.shape!=spread.shape:
        raise Error("Independent optical observations use an incompatible response matrix.")
    if not np.isfinite(actual).all() or not np.isfinite(X).all() or not np.isfinite(spread).all():
        raise Error("Independent optical observations contain unavailable measurements.")
    predicted=X@fit.coefficient
    allowed=_small_tolerance(actual,spread,tolerance)
    difference=predicted-actual
    return predicted, allowed, abs(difference)<=allowed


def predictive_range(fit,held,caps,tolerance):
    history,cap=feasibility_system(fit.design,fit.observed,
                                   _small_tolerance(fit.observed,fit.observation_sigma,tolerance))
    box=list(zip(np.zeros(len(fit.coefficient)),caps))
    outcomes=[]
    for query in held:
        positive=linprog(query,A_ub=history,b_ub=cap,bounds=box,method="highs")
        negative=linprog(-query,A_ub=history,b_ub=cap,bounds=box,method="highs")
        outcomes.append((float(query@positive.x),float(query@negative.x)) if positive.success and negative.success else (None,None))
    return outcomes
