"""Native light measurement contracts, bounded detector inputs and physical axes."""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import PurePosixPath
import re

import numpy as np


SCHEMA = "emission-atlas-native/1"
CAPACITY_SCHEMA = "emission-capacity-native/1"
EVIDENCE_SCHEMA = "emission-atlas-evidence/1"
PROJECT_BYTES = 72 * 1024 * 1024
FILE_BYTES = 8 * 1024 * 1024
INPUT_EXPANSION = 96 * 1024 * 1024
MAX_NATIVE_PIXELS = 340_000
MAX_ALL_PIXELS = 7_000_000
MAX_RECORDS = 96
NATIVE_ROLES = ("sample", "holdout", "dark", "flat", "blank", "irradiance", "transmission",
                "line calibration", "emission standard", "order standard")
TOKEN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}\Z")


class Error(ValueError):
    def __init__(self, message, status=400, field=None):
        super().__init__(message)
        self.status = status
        self.field = field


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(raw):
    return sha256(raw).hexdigest()


def parse(raw, name):
    try:
        return json.loads(raw, parse_constant=_bad_constant)
    except (ValueError, UnicodeDecodeError) as exc:
        raise Error(f"{name} must contain finite UTF-8 JSON.") from exc


def _bad_constant(token):
    raise ValueError(f"Illegal constant {token}")


def mapping(value, field):
    if not isinstance(value, dict):
        raise Error(f"{field} must be an object.", field=field)
    return value


def optional(value, field):
    return {} if value is None else mapping(value, field)


def sequence(value, field, minimum, maximum=None):
    limit = minimum if maximum is None else maximum
    if not isinstance(value, (tuple,list)) or not minimum <= len(value) <= limit:
        raise Error(f"{field} needs {minimum} to {limit} entries.", field=field)
    return value


def text(value, field, maximum=130, blank=False):
    if not isinstance(value, str):
        raise Error(f"{field} must be text.", field=field)
    seen = value.strip()
    if len(seen) > maximum or (not blank and not seen) or any(ord(code)<32 for code in seen):
        raise Error(f"{field} has an invalid length or contains control codes.", field=field)
    return seen


def token(value, field):
    key = text(value, field, 80)
    if not TOKEN.fullmatch(key) or key in (".", ".."):
        raise Error(f"{field} contains invalid characters.", field=field)
    return key


def path_name(value, field):
    read = text(value, field, 230)
    name = PurePosixPath(read)
    if name.is_absolute() or ".." in name.parts or "\\" in read or str(name) != read or read == ".":
        raise Error(f"{field} must be a normal relative ZIP path.", field=field)
    return read


def scalar(value, name, low=-math.inf, high=math.inf):
    if type(value) not in (float,int):
        raise Error(f"{name} must be a finite number.", field=name)
    result = float(value)
    if not math.isfinite(result) or not low <= result <= high:
        raise Error(f"{name} must be between {low:g} and {high:g}.", field=name)
    return result


def integer(value, name, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise Error(f"{name} must be an integer between {lo} and {hi}.", field=name)
    return value


def boolean(value, name):
    if type(value) is not bool:
        raise Error(f"{name} must be true or false.", field=name)
    return value


def choice(value, name, choices):
    if value not in choices:
        raise Error(f"{name} must be one of {', '.join(choices)}.", field=name)
    return value


def unique(items, name):
    if len(set(items)) != len(items):
        raise Error(f"{name} contains duplicate entries.", field=name)
    return items


def report_number(value, digits=7):
    return round(float(value), digits) if value is not None and np.isfinite(value) else None


def numbers(values, digits=7):
    return [report_number(value,digits) for value in values]


def numeric_option(raw, key, default, lo, hi):
    return scalar(raw.get(key,default), key.replace("_"," "), lo, hi)


def int_option(raw, key, default, lo, hi):
    return integer(raw.get(key,default), key.replace("_"," "), lo, hi)


@dataclass(frozen=True)
class Window:
    x0: int
    y0: int
    x1: int
    y1: int

    @classmethod
    def read(cls, value, width, height, field="Detector window", min_width=1, min_height=1):
        if value is None:
            return cls(0,0,width,height)
        x0,y0,x1,y1=sequence(value,field,4)
        left=integer(x0,field,0,width-1)
        top=integer(y0,field,0,height-1)
        right=integer(x1,field,left+min_width,width)
        bottom=integer(y1,field,top+min_height,height)
        return cls(left,top,right,bottom)

    def region(self, image):
        return image[self.y0:self.y1,self.x0:self.x1]

    @property
    def shape(self):
        return (self.y1-self.y0, self.x1-self.x0)

    @property
    def area(self):
        return self.shape[0]*self.shape[1]

    def public(self):
        return [self.x0,self.y0,self.x1,self.y1]


@dataclass(frozen=True)
class Band:
    start: float
    stop: float

    @classmethod
    def read(cls, raw, field="Wavelength band", *, low=250., high=1200.):
        one,two=sequence(raw,field,2)
        low_edge=scalar(one,field,low,high)
        high_edge=scalar(two,field,low_edge+.0001,high)
        return cls(low_edge,high_edge)

    @property
    def center(self):
        return .5*(self.start+self.stop)

    @property
    def span(self):
        return self.stop-self.start

    def public(self):
        return [self.start,self.stop]


def dimension_pair(raw):
    column, row=sequence(raw,"Native detector dimensions",2)
    w=integer(column,"Native detector width",24,1700)
    h=integer(row,"Native detector height",5,1000)
    if w*h > MAX_NATIVE_PIXELS:
        raise Error("One detector frame exceeds the native pixel limit.", status=413)
    return w,h


def wavelength_axis(value,width):
    if value is None:
        return None
    axis=tuple(scalar(element,"Physical emission wavelength",250.,1200.) for element in
               sequence(value,"Independent wavelength axis",width))
    if not all(edge>prior for prior,edge in zip(axis,axis[1:])):
        raise Error("A native wavelength axis must increase strictly across columns.")
    return axis


def _legacy_role(purpose):
    label=purpose.casefold()
    if label == "independent":
        return "holdout"
    if "dark" in label:
        return "dark"
    if "flat" in label:
        return "flat"
    if "transmission" in label:
        return "transmission"
    if "blank" in label:
        return "blank"
    if "order calibration" in label:
        return "order standard"
    if "emission standar" in label:
        return "emission standard"
    return "sample"


@dataclass(frozen=True)
class Exposure:
    id: str
    original_name: str
    coverage_name: str | None
    role: str
    title: str
    excitation_nm: float | None
    exposure_s: float
    monitor_power: float | None
    camera_tick: int | None
    stage: str
    optical_path: str
    filter_id: str
    original_declared: str | None
    support_declared: str | None

    @classmethod
    def read(cls, request, kind):
        info=mapping(request,"Camera exposure")
        key=token(info.get("id"),"Camera exposure ID")
        source=path_name(info.get("path"),"Camera original path")
        mask=info.get("support")
        role=info.get("role")
        title=text(info.get("title",info.get("purpose",key)),"Exposure title",130)
        if role is None and kind==CAPACITY_SCHEMA:
            role=_legacy_role(info.get("purpose","sample"))
        actual=info.get("excitation_nm")
        monitor=info.get("independent_pump_monitor")
        clock=info.get("sampled_camera_tick")
        return cls(
            key,source,None if mask is None else path_name(mask,"Separate detector cover path"),
            choice(role or "sample","Exposure role",NATIVE_ROLES),title,
            None if actual is None else scalar(actual,"Physical excitation wavelength",250,1200),
            scalar(info.get("recorded_exposure",1),"Measured exposure seconds",.00001,3600),
            None if monitor is None else scalar(monitor,"Measured pump reference",.000001,100000),
            None if clock is None else integer(clock,"Hardware camera tick",0,2**53-1),
            text(info.get("stage","Station A"),"Stage identity",85),
            text(info.get("optical_path","Ordinary collection"),"Optical path",85),
            text(info.get("filter_id","Unfiltered"),"Physical filter",85),
            _sha_field(info.get("sha256_png"),"Declared original SHA-256"),
            _sha_field(info.get("sha256_support"),"Declared cover SHA-256"),
        )

    def public(self):
        return {"id":self.id,"path":self.original_name,"support":self.coverage_name,
                "role":self.role,"title":self.title,"excitation_nm":self.excitation_nm,
                "recorded_exposure":self.exposure_s,"independent_pump_monitor":self.monitor_power,
                "sampled_camera_tick":self.camera_tick,"stage":self.stage,"optical_path":self.optical_path,
                "filter_id":self.filter_id}


def _sha_field(value,name):
    if value is None:
        return None
    result=text(value,name,64)
    if not re.fullmatch(r"[0-9a-f]{64}",result):
        raise Error(f"{name} is not a SHA-256 digest.",field=name)
    return result


@dataclass(frozen=True)
class Acquisition:
    title: str
    module: str
    kind: str
    synthetic: bool
    width: int
    height: int
    axis_nm: tuple | None
    defaults: Window
    flat_scale: float | None
    captures: tuple

    @classmethod
    def read(cls,value):
        data=mapping(value,"Native acquisition manifest")
        schema=data.get("schema")
        if schema not in (SCHEMA,CAPACITY_SCHEMA):
            raise Error("Use the native EmissionAtlas manifest schema.")
        w,h=dimension_pair(data.get("native_dimensions"))
        body=sequence(data.get("captures"),"Acquisition exposures",2,MAX_RECORDS)
        if w*h*len(body)>MAX_ALL_PIXELS:
            raise Error("This batch exceeds the total measured detector pixel limit.",status=413)
        views=tuple(Exposure.read(raw,schema) for raw in body)
        unique([view.id for view in views],"Exposure IDs")
        includes=[key for view in views for key in (view.original_name,view.coverage_name) if key]
        unique(includes,"Source members")
        if "manifest.json" in includes:
            raise Error("An original cannot use the manifest filename.")
        initial=data.get("median_extraction_rows")
        default_window=Window.read(data.get("default_window"),w,h)
        if initial is not None and data.get("default_window") is None:
            lo,hi=sequence(initial,"Recorded extraction rows",2)
            default_window=Window.read([0,lo,w,hi],w,h)
        flat=data.get("calibration_flat_known")
        return cls(
            text(data.get("title",data.get("module","Optical acquisition")),"Acquisition title"),
            text(data.get("module","Excitation and emission"),"Measurement module"),schema,
            boolean(data.get("program_originals",False),"Synthetic source label"),w,h,
            wavelength_axis(data.get("spectral_axis_nm"),w),default_window,
            None if flat is None else scalar(flat,"Measured flat response",.000001,100000),
            views,
        )

    def public(self):
        return {"schema":self.kind,"title":self.title,"module":self.module,"program_originals":self.synthetic,
                "native_dimensions":[self.width,self.height],"spectral_axis_nm":self.axis_nm,
                "default_window":self.defaults.public(),"calibration_flat_known":self.flat_scale,
                "captures":[frame.public() for frame in self.captures]}
