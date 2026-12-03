"""Read and retain 16-bit detector originals and separately acquired native support."""

from dataclasses import dataclass
from io import BytesIO
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo
import warnings

import numpy as np
from PIL import Image, UnidentifiedImageError

from .contracts import (Acquisition, Error, FILE_BYTES, INPUT_EXPANSION, MAX_NATIVE_PIXELS,
                        MAX_RECORDS, PROJECT_BYTES, Window, canonical, digest, parse,
                        path_name, report_number, numbers)


def open_zip(raw, limit=PROJECT_BYTES):
    if not raw or len(raw)>limit:
        raise Error("The uploaded ZIP is empty or too large.",status=413)
    try:
        return ZipFile(BytesIO(raw))
    except BadZipFile as error:
        raise Error("The supplied package is not a readable ZIP.") from error


def list_members(pack, *, expansion=INPUT_EXPANSION, single=FILE_BYTES, maximum=2*MAX_RECORDS+4):
    headers=pack.infolist()
    if len(headers)>maximum:
        raise Error("The ZIP has too many independent parts.",status=413)
    result={}
    weight=0
    for header in headers:
        if header.is_dir():
            continue
        name=path_name(header.filename,"Archive member path")
        if name in result:
            raise Error(f"Repeated original member {name}.")
        if header.flag_bits&1:
            raise Error("Encrypted archive members cannot be used for detector evidence.")
        if not 0<header.file_size<=single:
            raise Error(f"Recorded byte count for {name} is not within the archive limit.",status=413)
        weight+=header.file_size
        result[name]=header
    if weight>expansion:
        raise Error("The archive would expand beyond the allowed native data size.",status=413)
    return result


def read_member(pack,table,name,limit=FILE_BYTES):
    item=table.get(name)
    if item is None:
        raise Error(f"Missing native member {name}.")
    if item.file_size>limit:
        raise Error(f"{name} is larger than its configured budget.",status=413)
    try:
        with pack.open(item) as contents:
            blob=contents.read(limit+1)
    except (BadZipFile,RuntimeError,NotImplementedError,OSError) as exc:
        raise Error(f"The bytes of {name} may be corrupt.") from exc
    if len(blob)!=item.file_size:
        raise Error(f"Expanded size of {name} disagrees with the archive description.")
    return blob


def write_member(pack,name,value):
    entry=ZipInfo(name,(2020,1,1,0,0,0))
    entry.compress_type=ZIP_DEFLATED
    entry.external_attr=0o100644<<16
    pack.writestr(entry,value)


def png(arr):
    output=BytesIO()
    Image.fromarray(np.asarray(arr)).save(output,format="PNG")
    return output.getvalue()


def _valid_source_depth(raw,image):
    if image.format=="PNG":
        return len(raw)>=33 and raw[:8]==b"\x89PNG\r\n\x1a\n" and raw[12:16]==b"IHDR" and raw[24:26]==bytes((16,0))
    depth=image.tag_v2.get(258,())
    if isinstance(depth,int):
        depth=(depth,)
    sample_format=image.tag_v2.get(339,(1,))
    if isinstance(sample_format,int):
        sample_format=(sample_format,)
    return depth==(16,) and sample_format==(1,)


def raw_still(raw, width, height, *, mask=False):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error",Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as image:
                modes=("1","L") if mask else ("I;16","I;16B","I;16L","I")
                expected=("PNG",) if mask else ("PNG","TIFF")
                if image.mode not in modes or image.format not in expected:
                    kind="binary PNG" if mask else "unsigned 16-bit gray PNG or TIFF"
                    raise Error(f"An original needs to be one {kind} frame.")
                if getattr(image,"n_frames",1)!=1 or image.size!=(width,height):
                    raise Error("Source orientation and native dimensions must match the manifest.")
                if image.width*image.height>MAX_NATIVE_PIXELS:
                    raise Error("The detector exceeds its native pixel budget.",status=413)
                if mask:
                    cover=np.asarray(image.convert("L"))
                    if not np.isin(cover,[0,255]).all():
                        raise Error("The detector support image must contain only 0 or 255.")
                    return cover>0,"image/png"
                if not _valid_source_depth(raw,image):
                    raise Error("Camera originals must record native unsigned 16-bit gray samples.")
                detector=np.asarray(image)
                if detector.ndim!=2 or detector.min()<0 or detector.max()>65535:
                    raise Error("Native detector codes must be unsigned 16-bit values.")
                mime="image/png" if image.format=="PNG" else "image/tiff"
                return np.asarray(detector,dtype=np.uint16),mime
    except (ValueError,UnidentifiedImageError,OSError,Image.DecompressionBombWarning,Image.DecompressionBombError) as exc:
        if isinstance(exc,Error):
            raise
        raise Error("Unable to read these bytes as a native detector original.") from exc


@dataclass(frozen=True)
class Frame:
    info: object
    codes: np.ndarray
    observed: np.ndarray
    source_sha: str
    support_sha: str | None
    media_type: str

    @property
    def key(self):
        return self.info.id

    @property
    def usable_codes(self):
        return self.codes[self.observed]

    def ref(self):
        return {"id":self.key,"source_sha256":self.source_sha,"support_sha256":self.support_sha,
                "role":self.info.role,"path":self.info.optical_path,"camera_tick":self.info.camera_tick}

    def public(self):
        n=int(self.observed.sum())
        y,x=np.nonzero(self.observed)
        extent=[int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1] if n else None
        code=self.usable_codes
        typical=(np.quantile(code,[.02,.5,.98]).tolist() if n else [None,None,None])
        return {**self.info.public(),"source_sha256":self.source_sha,"support_sha256":self.support_sha,
                "media_type":self.media_type,"native_observed_pixels":n,"native_missing_pixels":int(self.observed.size-n),
                "native_window_xyxy":extent,"adc_percentiles":numbers(typical),
                "native_saturated_pixels":int(np.count_nonzero(code>=65532))}


@dataclass(frozen=True)
class NativeSet:
    id: str
    info: Acquisition
    materials: dict
    original_manifest: bytes
    archive_sha: str
    frames: dict

    def public(self):
        return {"id":self.id,"archive_sha256":self.archive_sha,"manifest_sha256":digest(self.original_manifest),
                "manifest":self.info.public(),"frames":[frame.public() for frame in self.frames.values()]}

    def frame(self,key,*,roles=None):
        if not isinstance(key,str):
            raise Error("Select an original exposure by its ID.")
        found=self.frames.get(key)
        if found is None:
            raise Error(f"The original exposure {key} is absent.",status=404)
        if roles and found.info.role not in roles:
            raise Error(f"The original {key} does not have a qualifying exposure role.")
        return found

    def with_role(self,role):
        return tuple(frame for frame in self.frames.values() if frame.info.role==role)


def _validate_frame(info,assets,w,h):
    raw=assets[info.original_name]
    source=digest(raw)
    if info.original_declared and info.original_declared!=source:
        raise Error(f"{info.id} original bytes differ from their recorded digest.",status=409)
    detector,media=raw_still(raw,w,h)
    masked=info.coverage_name is not None
    support_data=assets[info.coverage_name] if masked else None
    mask_id=digest(support_data) if masked else None
    if info.support_declared and info.support_declared!=mask_id:
        raise Error(f"{info.id} support differs from its recorded digest.",status=409)
    observed,_=raw_still(support_data,w,h,mask=True) if masked else (np.ones((h,w),dtype=bool),None)
    return Frame(info,detector,observed,source,mask_id,media)


def admit(raw):
    with open_zip(raw) as incoming:
        entries=list_members(incoming)
        original_manifest=read_member(incoming,entries,"manifest.json",1024*1024)
        protocol=Acquisition.read(parse(original_manifest,"Original manifest"))
        required={name for source in protocol.captures for name in (source.original_name,source.coverage_name) if name}
        extra=set(entries)-required-{"manifest.json"}
        if extra:
            raise Error("This acquisition contains unlisted original data.")
        assets={name:read_member(incoming,entries,name) for name in sorted(required)}
    observations={item.id:_validate_frame(item,assets,protocol.width,protocol.height) for item in protocol.captures}
    identity={"manifest":digest(original_manifest),"origins":{path:digest(value) for path,value in assets.items()}}
    return NativeSet("opt-"+digest(canonical(identity))[:24],protocol,assets,original_manifest,digest(raw),observations)


def density_plot(frame,*,masked=True,log=False):
    used=frame.usable_codes
    value=frame.codes.astype(float)
    if log:
        value=np.log1p(value)
        used=np.log1p(used)
    lo,hi=np.quantile(used,[.015,.99]) if used.size else (0,1)
    scale=max(1e-5,hi-lo)
    codes=np.rint(np.clip((value-lo)/scale,0,1)*255).astype(np.uint8)
    rgb=np.stack((codes,np.minimum(np.uint16(codes)*.91+8,255),np.minimum(np.uint16(codes)*.85+12,255)),axis=-1).astype(np.uint8)
    if masked:
        y,x=np.indices(codes.shape)
        missed=~frame.observed
        rgb[missed&((y+x)%8<3)]=(137,90,118)
        rgb[missed&((y+x)%8>=3)]=(68,43,65)
    return png(rgb)


def local_probe(frame,x,y,radius=0):
    h,w=frame.codes.shape
    window=Window(max(0,x-radius),max(0,y-radius),min(w,x+radius+1),min(h,y+radius+1))
    supported=window.region(frame.observed)
    observed=window.region(frame.codes)[supported]
    present=bool(frame.observed[y,x])
    return {
        "origin":frame.ref(),"native_camera_xy":[x,y],"supported_original_xy":present,
        "original_adc_code":int(frame.codes[y,x]) if present else None,
        "native_window_xyxy":window.public(),"actual_observed_windows":int(len(observed)),
        "native_window_sites":window.area,"neighbour_mean_adc":report_number(np.mean(observed)) if len(observed) else None,
        "neighbour_code_percentiles":numbers(np.quantile(observed,[.05,.5,.95])) if len(observed) else None,
    }
