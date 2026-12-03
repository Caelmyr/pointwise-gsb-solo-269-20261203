"""Create an acquisition ZIP from separately recorded original camera and support files."""

from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

from .contracts import (Acquisition, Error, FILE_BYTES, INPUT_EXPANSION, PROJECT_BYTES, SCHEMA,
                        canonical, digest, mapping, parse, path_name, sequence, text, token)
from .native import admit, raw_still, write_member


@dataclass(frozen=True)
class SubmittedFile:
    supplied: str
    physical_key: str
    contents: bytes

    @classmethod
    def read(cls, upload):
        name=text(PurePosixPath(upload.filename or "").name,"Camera material file label",140)
        referenced=path_name(name,"Camera image filename")
        if "/" in referenced:
            raise Error("Each independently selected camera image is a single file.")
        raw=upload.stream.read(FILE_BYTES+1)
        if not raw or len(raw)>FILE_BYTES:
            raise Error(f"Original camera file {name} exceeds its individual upload size.",status=413)
        return cls(name,referenced,raw)


def _external_name(name,group):
    return path_name(f"{group}/{name}","Original archive member")


def _read_capture_metadata(meta,files,width,height):
    raw=dict(mapping(meta,"Original camera metadata"))
    for field,group in (("path","originals"),("support","support")):
        source=raw.get(field)
        if field=="support" and source is None:
            continue
        merely=path_name(source,field)
        if merely not in files:
            raise Error(f"Recorded subject {merely} is not among the independently selected image files.")
        original=files.pop(merely)
        is_support=field=="support"
        raw_still(original.contents,width,height,mask=is_support)
        raw[field]=_external_name(original.physical_key,group)
        header="sha256_support" if is_support else "sha256_png"
        stamped=raw.get(header)
        exact=digest(original.contents)
        if stamped is not None and stamped!=exact:
            raise Error(f"Submitted file {merely} fails its supplied native SHA-256.",status=409)
        raw[header]=exact
        yield raw[field],original.contents
    yield None,raw


def _aggregate_files(streams):
    collected={}
    accrued=0
    for stream in streams:
        camera=SubmittedFile.read(stream)
        if camera.physical_key in collected:
            raise Error(f"Multiple source files share the name {camera.physical_key}. Name originals uniquely.")
        collected[camera.physical_key]=camera
        accrued+=len(camera.contents)
        if accrued>INPUT_EXPANSION:
            raise Error("The captured original images exceed the native work area limit.",status=413)
    return collected


def assembly_result(description,submit):
    request=mapping(description,"Native acquisition builder")
    raw={**request,"schema":SCHEMA}
    contract=Acquisition.read(raw)
    source_files=_aggregate_files(submit)
    if not source_files:
        raise Error("Select the camera originals and any independent support images.")
    archive={}
    revised=[]
    identifiers={}
    for capture in raw["captures"]:
        for key,blob in _read_capture_metadata(capture,source_files,contract.width,contract.height):
            if key is None:
                revised.append(blob)
            else:
                stamp=digest(blob)
                identifiers.setdefault(stamp,[]).append(key)
                archive[key]=blob
    if source_files:
        raise Error(f"These uploaded files have no recorded camera or coverage association: {', '.join(sorted(source_files))}.")
    raw["captures"]=revised
    detached=BytesIO()
    with ZipFile(detached,"w") as store:
        write_member(store,"manifest.json",canonical(raw))
        for name,blob in archive.items():
            write_member(store,name,blob)
    packaged=detached.getvalue()
    if len(packaged)>PROJECT_BYTES:
        raise Error("The assembled camera ZIP exceeds the usable native archive size.",status=413)
    ready=admit(packaged)
    repeated=[names for names in identifiers.values() if len(names)>1 and any(name.startswith("originals/") for name in names)]
    summary={"camera_capture_count":len(ready.frames),"exact_original_archive_sha256":ready.archive_sha,
             "matches_submitted_detector_dimensions":[ready.info.width,ready.info.height],
             "program_originals":ready.info.synthetic,"duplicated_original_file_bytes":repeated,
             "archive_native_image_bytes":sum(map(len,archive.values()))}
    return packaged,ready,summary


def read_uploaded_manifest(upload):
    if upload is None:
        raise Error("Select a native physical acquisition manifest.")
    raw=upload.stream.read(1024*1024+1)
    if not raw or len(raw)>1024*1024:
        raise Error("The native acquisition manifest is empty or too large.",status=413)
    options=parse(raw,"Native acquisition manifest")
    return mapping(options,"Native acquisition manifest")
