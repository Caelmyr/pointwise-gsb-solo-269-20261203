"""Compose the normal measurement operations and preserve their exact original trace."""

from dataclasses import dataclass
import csv
from hashlib import sha256
from io import BytesIO, StringIO
from threading import RLock
from time import monotonic

import numpy as np

from .contracts import Error, boolean, canonical, digest, integer, mapping, optional, report_number, text, token
from .detector import correct, detector_report, fit_calibration, hold_irradiance
from .dispersion import dispersion_report, fit_axis
from .eem import matrix_report, select_frames
from .mixtures import mixture_report
from .native import admit, local_probe
from .order import order_report
from .pump import pump_split
from .radiometry import quality_report
from .slit import slit_report
from .slit_readout import slit_sheet_report
from .spectra import report_profiles
from .storage import read_result_bundle
from .transport import transport_report
from .visit import visit_report


OPERATION_VERSION="1.0"
MAX_RUN_MEMORY=96*1024*1024
MAX_RECENT_ARRAYS=6
MIB=1024*1024


@dataclass(frozen=True)
class Operation:
    key: str
    title: str
    instruction: str
    need_axis: bool
    user_result: str

    def description(self):
        return {"id":self.key,"title":self.title,"instructions":self.instruction,"uses_wavelength":self.need_axis,
                "result":self.user_result}


OPERATIONS=(
    Operation("native","Original detector","Select a camera exposure and inspect exact native site evidence.",False,
              "Original ADC codes, observed support, native camera ticks and unmodified bytes."),
    Operation("detector","Dark and flat","Use independent capped and live references to qualify the detector.",False,
              "Measured gain, dark response, saturation and physically supported radiance."),
    Operation("dispersion","Wavelength marks","Fit collected spectral lines, then examine an independent marked original.",False,
              "Wavelength scale, calibrated detector columns and native held-line residual."),
    Operation("spectrum","Emission spectrum","Extract a native row window and integrate the supported part of a wavelength band.",True,
              "Native emission trace, physical band area and common supported coverage."),
    Operation("matrix","Excitation–emission map","Group independently monitored specimen exposures at measured excitation settings.",True,
              "Measured excitation and emission matrix with missing native cells and link to originals."),
    Operation("pump","Pump and holder blank","Compare paired live specimen and open-holder originals at the same physical excitation.",True,
              "Observed blank, elastic footprint and remaining nonelastic band."),
    Operation("orders","Diffraction orders","Bring physically isolated emission and higher-order standards for each filter configuration.",True,
              "Measured order contributions, nonidentifiability intervals and independent cassette residual."),
    Operation("slit_readout","Slit readout sheet","Fix one signed weight sheet over both cassettes' lamp-defined native cells and read plane A emission.",True,
              "Fixed signed sampling weights, plane A emission readout, blocked-cell deliverability and independent pump absorption."),
    Operation("transport","Optical path transmission","Compare measured empty and occupied paths, then check an independent optical view.",True,
              "Native transmissivity, inner-filter correction and physical path transfer fit."),
    Operation("mixture","Independent source signatures","Use separately acquired pure source maps and held captures to measure mix closure.",True,
              "Estimated source components and independently observed excitation-dependent model residual."),
    Operation("visit","Repeat verification","Verify an independent collected view under a declared spectral acceptance policy.",True,
              "Measured native paired intervals, combined uncertainty and an accept, reject or hold receipt."),
)
OPERATIONS_BY_ID={tool.key:tool for tool in OPERATIONS}
SECONDARY_SUPPORTED={"visit"}


def operation(key):
    try:
        return OPERATIONS_BY_ID[key]
    except (TypeError, KeyError) as err:
        raise Error("The selected normal measurement operation does not exist.",status=404) from err


def operations():
    return [method.description() for method in OPERATIONS]


def _array_stamp(array):
    data=np.asarray(array)
    if data.dtype.kind not in "fiub":
        raise Error("An optical measurement includes unsupported numeric output.",status=422)
    copy=np.ascontiguousarray(np.where(np.isfinite(data),data,np.nan)) if data.dtype.kind=="f" else np.ascontiguousarray(data)
    canonical_bytes=copy.astype(copy.dtype.newbyteorder("<"),copy=False)
    hashable=sha256()
    hashable.update(canonical(list(copy.shape)))
    hashable.update(copy.dtype.kind.encode("ascii"))
    hashable.update(str(copy.dtype.itemsize).encode("ascii"))
    hashable.update(canonical_bytes.tobytes())
    return hashable.hexdigest()


def _plain(array):
    if np.asarray(array).ndim==0:
        return report_number(array)
    if np.asarray(array).ndim==1:
        if array.dtype.kind=="f":
            return [report_number(value,10) for value in array]
        return array.tolist()
    return [_plain(row) for row in array]


def _card(name,array,inline_limit=5200):
    basic={"name":name,"shape":list(array.shape),"dtype":str(array.dtype),"sha256":_array_stamp(array)}
    if array.ndim>=1 and array.size<=inline_limit:
        basic["values"]=_plain(array)
    return basic


def _static_model(native,cfg):
    cal=fit_calibration(native,optional(cfg.get("calibration",cfg),"Detector radiometry"))
    axis=fit_axis(native,cal,optional(cfg.get("dispersion",cfg),"Wavelength dispersion"))
    return cal,axis


def _native_report(native,cfg):
    item=native.frame(token(cfg.get("capture"),"Selected original exposure"))
    w,h=native.info.width,native.info.height
    x=integer(cfg.get("x",w//2),"Exact native camera x",0,w-1)
    y=integer(cfg.get("y",h//2),"Exact native camera y",0,h-1)
    radius=integer(cfg.get("radius",0),"Integer probe radius",0,18)
    result={"frame":item.public(),"native_probe":local_probe(item,x,y,radius),"source_is_program_original":native.info.synthetic}
    return result,{"original_native_adc":item.codes,"original_measured_support":item.observed}


def _detect(native,cfg):
    if "radiometric_audit" in cfg:
        audit={**cfg["radiometric_audit"],"calibration":cfg.get("calibration",{})}
        observed, arrays=quality_report(native,audit)
        return {"summary":observed,"detector_model":observed["detector_calibration"]},arrays
    if "references" in cfg:
        return hold_irradiance(native,cfg)
    selection=native.frame(token(cfg.get("capture"),"Selected detector exposure"))
    return detector_report(native,selection,cfg.get("calibration",cfg))


def _wavelength(native,cfg):
    model=fit_calibration(native,cfg.get("calibration",cfg))
    summary, values=dispersion_report(native,model,cfg.get("dispersion",cfg))
    if "slit_audit" in cfg:
        requested={**cfg.get("dispersion",{}),**cfg["slit_audit"]}
        audit, arrays=slit_report(native,model,requested)
        summary["slit_registration"]=audit
        values.update({f"slit_{name}":array for name,array in arrays.items()})
    return summary,values


def _spectrum(native,cal,axis,cfg):
    selected=select_frames(native,cfg,roles=("sample","holdout","emission standard","order standard","transmission","blank","line calibration"),minimum=1)
    return report_profiles(native,selected,cal,axis,cfg)


def _run(native,key,cfg,secondary):
    if key=="native":
        return _native_report(native,cfg)
    if key=="detector":
        return _detect(native,cfg)
    if key=="dispersion":
        return _wavelength(native,cfg)
    cal,axis=_static_model(native,cfg)
    if key=="visit":
        return visit_report(native,cal,axis,cfg,secondary)
    if key=="pump":
        specimen=native.frame(token(cfg.get("capture"),"Measured light specimen"),roles=("sample","holdout"))
        return pump_split(native,specimen,cal,axis,cfg)
    if key=="slit_readout":
        return slit_sheet_report(native,cfg)
    handler={"spectrum":_spectrum,"orders":order_report,"transport":transport_report,"mixture":mixture_report,
             "matrix":matrix_report}[key]
    return handler(native,cal,axis,cfg)


@dataclass
class Measurement:
    method: Operation
    settings: dict
    summary: dict
    arrays: dict
    acquisition: object
    repeat: object | None

    def receipt(self):
        refs=[{"id":before.id,"original_archive_sha256":before.archive_sha,
               "manifest_sha256":digest(before.original_manifest),"camera_frame_count":len(before.frames)} for before in
              (self.acquisition,self.repeat) if before is not None]
        return {"operation":self.method.key,"version":OPERATION_VERSION,
                "originals":refs,"settings_sha256":digest(canonical(self.settings)),
                "summary":self.summary,
                "evidence_arrays":[_card(name,array,inline_limit=0) for name,array in self.arrays.items()]}

    def screen(self):
        data=self.receipt()
        data["evidence_arrays"]=[_card(name,array) for name,array in self.arrays.items()]
        return data

    @property
    def memory(self):
        return sum(array.nbytes for array in self.arrays.values())

    def bundle_arrays(self):
        out=BytesIO()
        np.savez_compressed(out,**self.arrays)
        return out.getvalue()

    def signature(self):
        return digest(canonical(self.receipt()))

    def tables(self):
        if self.method.key=="native":
            return {}
        out={}
        if self.method.key=="slit_readout":
            sheet=StringIO(newline="")
            writer=csv.writer(sheet,lineterminator="\n")
            writer.writerow(["cassette","native_row","native_column","signed_weight"])
            rows=self.arrays["weight_native_rows"]
            cols=self.arrays["weight_native_columns"]
            index=self.arrays["weight_cassette_index"]
            weights=self.arrays["signed_weight_values"]
            cassette_names=self.summary["cassettes"]
            for cassette_id,row,col,weight in zip(index,rows,cols,weights):
                writer.writerow([cassette_names[int(cassette_id)],int(row),int(col),
                                 _spreadsheet_number(weight)])
            out["slit_readout_sheet"]=sheet.getvalue().encode("utf-8")
        for name,values in self.arrays.items():
            if values.ndim not in (1,2) or values.size>10000 or len(out)>=28:
                continue
            rows=values.reshape((-1,1)) if values.ndim==1 else values
            if rows.shape[0]==0 or rows.shape[1]==0:
                continue
            table=StringIO(newline="")
            result=csv.writer(table,lineterminator="\n")
            result.writerow(["row_index"]+[f"column_{index}" for index in range(rows.shape[1])])
            for i,row in enumerate(rows):
                result.writerow([i]+[_spreadsheet_number(point) for point in row])
            if table.tell()<900000:
                out[name]=table.getvalue().encode("utf-8")
        return out


def _spreadsheet_number(item):
    if not np.isfinite(item):
        return ""
    if type(item) is np.bool_:
        return int(item)
    if np.issubdtype(type(item),np.integer):
        return int(item)
    return format(float(item),".12g")


def measure(native,key,settings,repeat=None):
    method=operation(key)
    cfg=mapping(settings,"Optical measurement recipe")
    if len(canonical(cfg))>290000:
        raise Error("The measurement recipe exceeds its allowed size.",status=413)
    if repeat is not None and key not in SECONDARY_SUPPORTED:
        raise Error("Only repeat verification accepts a separate independent acquisition bundle.")
    summary,arrays=_run(native,key,cfg,repeat)
    details=mapping(summary,"Measurement result")
    result={token(name,"Measurement data heading"):np.asarray(array) for name,array in arrays.items()}
    if len(result)>115:
        raise Error("The result has too many independent numeric views.",status=413)
    recorded=Measurement(method,cfg,details,result,native,repeat)
    if recorded.memory>MAX_RUN_MEMORY:
        raise Error("The requested numeric result exceeds the work area memory limit.",status=413)
    canonical(recorded.receipt())
    return recorded


class ActiveResults:
    def __init__(self):
        self.cache={}
        self.last={}
        self.use=0
        self.lock=RLock()

    def remember(self,output):
        key=output.signature()
        size=output.memory
        with self.lock:
            if key in self.cache:
                self.last[key]=monotonic()
                return key
            while self.cache and (self.use+size>MAX_RUN_MEMORY or len(self.cache)>=MAX_RECENT_ARRAYS):
                oldest=min(self.last,key=self.last.get)
                self.use-=self.cache.pop(oldest).memory
                del self.last[oldest]
            self.cache[key]=output
            self.last[key]=monotonic()
            self.use+=size
        return key

    def get(self,key):
        with self.lock:
            if key not in self.cache:
                raise Error("The plotted preview has expired. Reopen or recalculate the measurement.",status=404)
            self.last[key]=monotonic()
            return self.cache[key]


def reproduce(vault,key):
    value=vault.result(key)
    first=vault.acquisition(value["primary_id"]).native
    extra=vault.acquisition(value["secondary_id"]).native if value["secondary_id"] else None
    output=measure(first,value["method"],value["request"],extra)
    original=value["result"]
    current=output.receipt()
    matches=canonical(original)==canonical(current)
    return output,{"recorded_receipt_sha256":digest(canonical(original)),
                   "recomputed_receipt_sha256":digest(canonical(current)),"recomputed_same_measurements":matches,
                   "measurement_id":value["id"]}


def assert_reproduces(vault,key):
    output,replay=reproduce(vault,key)
    if not replay["recomputed_same_measurements"]:
        raise Error("The selected files produce a different result than the saved measurement.",status=409)
    return output,replay


def _admit_bundle(blob,receipt):
    original=admit(blob)
    if not receipt or original.id!=receipt.get("id") or original.archive_sha!=receipt.get("original_archive_sha256"):
        raise Error("Bundle original does not match the measurement's recorded acquisition identity.",status=409)
    return original


def _verify_numeric_bytes(blob,output):
    try:
        with np.load(BytesIO(blob),allow_pickle=False,max_header_size=4096) as zipped:
            if set(zipped.files)!=set(output.arrays):
                raise Error("Packaged numeric keys differ from the recomputed originals.",status=409)
            for name,array in output.arrays.items():
                if _array_stamp(zipped[name])!=_array_stamp(array):
                    raise Error(f"Packaged numeric table {name} differs from the recomputed original images.",status=409)
    except (ValueError,OSError,KeyError) as exc:
        if isinstance(exc,Error):
            raise
        raise Error("The bundled numeric data cannot be reopened safely.",status=409) from exc


def verify_and_import(vault,blob, *, persist=False):
    saved=read_result_bundle(blob)
    record=saved["measurement"]
    original=saved["files"]["inputs/primary.zip"]
    extra=saved["files"].get("inputs/repeat.zip")
    refs=record["result"].get("originals")
    if not isinstance(refs,list) or len(refs) not in (1,2):
        raise Error("Measurement does not document a valid original archive list.",status=409)
    primary=_admit_bundle(original,refs[0])
    if record["primary_id"]!=primary.id:
        raise Error("Measurement's primary acquisition ID does not match the original.",status=409)
    secondary=None
    if len(refs)==2:
        secondary=_admit_bundle(extra if extra is not None else original,refs[1])
        if record["secondary_id"]!=secondary.id:
            raise Error("The independent repeat acquisition belongs to a different measurement.",status=409)
    elif extra is not None or record["secondary_id"] is not None:
        raise Error("Evidence contains a repeat original that the measurement did not use.",status=409)
    result=measure(primary,record["method"],record["request"],secondary)
    if canonical(result.receipt())!=canonical(record["result"]):
        raise Error("Reading the bundled original camera bytes yields a different measurement.",status=409)
    _verify_numeric_bytes(saved["files"]["numeric-evidence.npz"],result)
    stored=None
    if persist:
        vault.store_source(original,"reopened-primary.zip","Reopened from complete original measurement evidence.")
        if extra is not None:
            vault.store_source(extra,"reopened-independent.zip","Reopened independent repeat acquisition evidence.")
        stored=vault.store_result(primary.id,record["method"],record["label"],record["request"],
                                  record["result"],secondary.id if secondary else None)
    return result,{"matching_original_files":True,"matching_numeric_evidence":True,
                   "matching_saved_recipe":True,"stored_measurement":stored,"origin_measurement_id":record["id"]}
