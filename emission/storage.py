"""Atomic acquisition and immutable measurement persistence on one normal data volume."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import io
import json
import os
from pathlib import Path
import secrets
from threading import RLock
from zipfile import ZIP_DEFLATED, ZipFile

from .contracts import EVIDENCE_SCHEMA, Error, canonical, digest, mapping, parse, text, token
from .native import admit, list_members, open_zip, read_member


RECORD_SCHEMA="emission-atlas-record/1"
SHELF_SCHEMA="emission-atlas-shelf/1"
MAX_RECEIPT_BYTES=8*1024*1024
EVIDENCE_LIMIT=162*1024*1024


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _with_manifest(body):
    return {**body,"manifest_content_sha256":digest(canonical(body))}


def _verify_manifest(payload):
    obj=mapping(payload,"Evidence manifest")
    expect=digest(canonical({key:value for key,value in obj.items() if key!="manifest_content_sha256"}))
    if obj.get("manifest_content_sha256")!=expect:
        raise Error("Evidence manifest content does not match its recorded digest.",status=409)
    return obj


def _put_file(path,data):
    temp=path.with_name(f".{path.name}.{secrets.token_hex(5)}.pending")
    try:
        with temp.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp,path)
        directory=os.open(path.parent,os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temp.unlink(missing_ok=True)


def _bytes(path,description,limit):
    if not path.is_file():
        raise Error(f"{description} is absent from this volume.",status=404)
    if path.stat().st_size>limit:
        raise Error(f"{description} exceeds the normal size limit.",status=413)
    return path.read_bytes()


def _read_doc(path,description,limit=MAX_RECEIPT_BYTES):
    return mapping(parse(_bytes(path,description,limit),description),description)


def _write_doc(path,value):
    data=canonical(value)
    if len(data)>MAX_RECEIPT_BYTES:
        raise Error("The stored measurement metadata exceeds its maximum size.",status=413)
    _put_file(path,data)


def _valid_key(key,prefix):
    key=token(key,"Saved volume object ID")
    valid=len(key)==len(prefix)+24 and key.startswith(prefix) and all(c in "abcdef0123456789" for c in key[len(prefix):])
    if not valid:
        raise Error("This saved object identifier is invalid.")
    return key


@dataclass(frozen=True)
class StoredAcquisition:
    native: object
    inserted: str
    original_filename: str
    notes: str

    def listing(self):
        data=self.native
        return {"id":data.id,"title":data.info.title,"module":data.info.module,"added_at":self.inserted,
                "program_originals":data.info.synthetic,"capture_count":len(data.frames),
                "native_dimensions":[data.info.width,data.info.height],"archive_sha256":data.archive_sha,
                "original_filename":self.original_filename,"notes":self.notes}


@dataclass(frozen=True)
class StoredResult:
    id: str
    label: str
    method: str
    primary: str
    secondary: str | None
    added: str
    signature: str
    summary: dict

    @classmethod
    def load(cls,data):
        if data.get("schema")!=RECORD_SCHEMA:
            raise Error("The stored measurement uses an unsupported schema.",status=409)
        report=mapping(data.get("result"),"Stored result")
        return cls(data["id"],data["label"],data["method"],data["primary_id"],data.get("secondary_id"),
                   data["saved_at"],data["content_sha256"],mapping(report.get("summary"),"Saved summary"))

    def listing(self):
        status=self.summary.get("overall_status",self.summary.get("qualification"))
        if status is None and "emission_label_allowed" in self.summary:
            absorption=self.summary.get("absorption_evidence",{})
            status=f"emission label={'yes' if self.summary['emission_label_allowed'] else 'no'}; {absorption.get('return_decision','no pump evidence')}"
        return {"id":self.id,"label":self.label,"method":self.method,"primary_id":self.primary,
                "secondary_id":self.secondary,"saved_at":self.added,"content_sha256":self.signature,
                "reading_status":status}


class Vault:
    def __init__(self,path):
        self.root=Path(path).resolve()
        self.acquisition_dir=self.root/"originals"
        self.metadata_dir=self.root/"metadata"
        self.measurement_dir=self.root/"measurements"
        self.view_dir=self.root/"views"
        self.vault_lock=self.root/".volume.lock"
        self.lock=RLock()
        for item in (self.root,self.acquisition_dir,self.metadata_dir,self.measurement_dir,self.view_dir):
            item.mkdir(parents=True,exist_ok=True)

    @contextmanager
    def transition(self):
        with self.lock,self.vault_lock.open("ab") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(guard.fileno(),fcntl.LOCK_UN)

    def health(self):
        return {"open":all(entry.is_dir() for entry in (self.acquisition_dir,self.metadata_dir,self.measurement_dir)),
                "volume_writable":os.access(self.root,os.R_OK|os.W_OK),
                "saved_acquisitions":len(list(self.acquisition_dir.glob("opt-*.zip"))),
                "saved_measurements":len(list(self.measurement_dir.glob("mea-*.json")))}

    def _original_path(self,key):
        return self.acquisition_dir/f"{_valid_key(key,'opt-')}.zip"

    def _metadata_path(self,key):
        return self.metadata_dir/f"{_valid_key(key,'opt-')}.json"

    def _result_path(self,key):
        return self.measurement_dir/f"{_valid_key(key,'mea-')}.json"

    def _plan_path(self,key):
        return self.view_dir/f"{_valid_key(key,'opt-')}.json"

    def source_bytes(self,key):
        return _bytes(self._original_path(key),"Original acquisition archive",72*1024*1024)

    def acquisition(self,key):
        archive=self.source_bytes(key)
        original=admit(archive)
        notes=_read_doc(self._metadata_path(key),"Acquisition metadata")
        if original.id!=key or notes.get("archive_sha256")!=original.archive_sha or notes.get("id")!=key:
            raise Error("The acquisition bytes differ from the stored acquisition identity.",status=409)
        return StoredAcquisition(original,notes["created"],notes["client_filename"],notes.get("notes",""))

    def store_source(self,archive,filename,notes):
        acquisition=admit(archive)
        filename=text(filename,"Original file label",165)
        subtitle=text(notes,"Measurement notes",900,blank=True)
        path=self._original_path(acquisition.id)
        identity=self._metadata_path(acquisition.id)
        with self.transition():
            if path.exists():
                old=path.read_bytes()
                if digest(old)!=acquisition.archive_sha:
                    raise Error("Another archive already has the shortened acquisition identity.",status=409)
            if not identity.exists():
                data={"id":acquisition.id,"title":acquisition.info.title,"module":acquisition.info.module,
                      "created":stamp(),"client_filename":filename,"notes":subtitle,
                      "archive_sha256":acquisition.archive_sha,"program_originals":acquisition.info.synthetic,
                      "capture_count":len(acquisition.frames),"native_dimensions":[acquisition.info.width,acquisition.info.height]}
                _write_doc(identity,data)
            if not path.exists():
                _put_file(path,archive)
        meta=_read_doc(identity,"Original acquisition identity")
        return StoredAcquisition(acquisition,meta["created"],meta["client_filename"],meta["notes"])

    def acquisitions(self):
        collected=[]
        for label in self.metadata_dir.glob("opt-*.json"):
            if not self._original_path(label.stem).exists():
                continue
            item=_read_doc(label,"Acquisition listing")
            collected.append({"id":item["id"],"title":item["title"],"module":item["module"],
                              "program_originals":item["program_originals"],"added_at":item["created"],
                              "native_dimensions":item["native_dimensions"],"capture_count":item["capture_count"],
                              "archive_sha256":item["archive_sha256"],"original_filename":item["client_filename"],
                              "notes":item.get("notes","")})
        return sorted(collected,key=lambda item:(item["added_at"],item["id"]),reverse=True)

    def workspace(self,key):
        self._original_path(key)
        filename=self._plan_path(key)
        if not filename.exists():
            return {"schema":SHELF_SCHEMA,"acquisition_id":key,"revision":0,"values":{},"updated_at":None}
        data=_read_doc(filename,"Acquisition workspace")
        if data.get("schema")!=SHELF_SCHEMA or data.get("acquisition_id")!=key:
            raise Error("This work area belongs to another original.",status=409)
        return data

    def save_workspace(self,key,values,expected):
        archive=self._original_path(key)
        if not archive.exists():
            raise Error("Save the native acquisition before recording a work area.",status=404)
        values=mapping(values,"Workspace measurement preferences")
        if len(canonical(values))>350000:
            raise Error("The work area preferences exceed 350 KB.",status=413)
        if type(expected) is not int or not 0<=expected<=2**51:
            raise Error("An update must specify its current workspace revision.",status=409)
        with self.transition():
            prior=self.workspace(key)
            if expected!=prior["revision"]:
                raise Error("The acquisition workspace changed. Reopen it before saving revisions.",status=409)
            current={"schema":SHELF_SCHEMA,"acquisition_id":key,"revision":expected+1,
                     "values":values,"updated_at":stamp()}
            _write_doc(self._plan_path(key),current)
        return current

    def store_result(self,primary,method,label,request,result,secondary=None):
        kind=token(method,"Measurement operation")
        title=text(label,"Saved measurement label",135)
        if not self._original_path(primary).is_file():
            raise Error("The measurement's primary native archive does not exist.",status=404)
        if secondary and not self._original_path(secondary).is_file():
            raise Error("The measurement's second native archive does not exist.",status=404)
        body={"schema":RECORD_SCHEMA,"label":title,"method":kind,"primary_id":primary,"secondary_id":secondary,
              "request":request,"result":result}
        signature=digest(canonical(body))
        key="mea-"+signature[:24]
        payload={**body,"id":key,"saved_at":stamp(),"content_sha256":signature}
        filename=self._result_path(key)
        with self.transition():
            if filename.exists():
                existing=self.result(key)
                if existing["content_sha256"]!=signature:
                    raise Error("Stored result identity collision.",status=409)
                return existing
            _write_doc(filename,payload)
        return payload

    def result(self,key):
        path=self._result_path(key)
        value=_read_doc(path,"Saved measurement")
        signature=digest(canonical({field:item for field,item in value.items() if field not in ("id","saved_at","content_sha256")}))
        if value.get("id")!=key or signature!=value.get("content_sha256") or key!="mea-"+signature[:24]:
            raise Error("The saved measurement has changed since it was recorded.",status=409)
        StoredResult.load(value)
        return value

    def results(self,selected=None):
        if selected is not None:
            self._original_path(selected)
        entries=[]
        for tag in self.measurement_dir.glob("mea-*.json"):
            payload=self.result(tag.stem)
            row=StoredResult.load(payload)
            if selected is None or selected in (row.primary,row.secondary):
                entries.append(row.listing())
        return sorted(entries,key=lambda row:(row["saved_at"],row["id"]),reverse=True)

    def export_result(self,key,arrays,csv_files):
        record=self.result(key)
        primary,secondary=record["primary_id"],record["secondary_id"]
        reports={
            "measurement.json":canonical(record),
            "numeric-evidence.npz":arrays,
            "inputs/primary.zip":self.source_bytes(primary),
        }
        if secondary and secondary!=primary:
            reports["inputs/repeat.zip"]=self.source_bytes(secondary)
        for label,content in csv_files.items():
            reports[f"tables/{token(label,'Evidence table name')}.csv"]=content
        if sum(map(len,reports.values()))>EVIDENCE_LIMIT:
            raise Error("The complete evidence bundle would exceed the export limit.",status=413)
        bundle={"schema":EVIDENCE_SCHEMA,"measurement_id":key,"operation":record["method"],
                "measurement_content_sha256":record["content_sha256"],
                "entry_sha256":{name:digest(raw) for name,raw in reports.items()}}
        packaged=io.BytesIO()
        with ZipFile(packaged,"w",compression=ZIP_DEFLATED,compresslevel=4) as archive:
            archive.writestr("evidence.json",canonical(_with_manifest(bundle)))
            for name,raw in reports.items():
                archive.writestr(name,raw)
        return packaged.getvalue()


def read_result_bundle(blob):
    if not blob or len(blob)>EVIDENCE_LIMIT:
        raise Error("An evidence bundle must be present and below 162 MB.",status=413)
    with open_zip(blob,limit=EVIDENCE_LIMIT) as archive:
        members=list_members(archive,expansion=EVIDENCE_LIMIT,single=72*1024*1024,maximum=140)
        metadata=_verify_manifest(parse(read_member(archive,members,"evidence.json",MAX_RECEIPT_BYTES),"Evidence manifest"))
        if metadata.get("schema")!=EVIDENCE_SCHEMA:
            raise Error("This archive does not have the EmissionAtlas evidence structure.")
        entries=mapping(metadata.get("entry_sha256"),"Evidence file digests")
        if set(entries) != set(members)-{"evidence.json"}:
            raise Error("Evidence ZIP contents differ from the signed list of material files.",status=409)
        need={"measurement.json","numeric-evidence.npz","inputs/primary.zip"}
        if not need.issubset(entries):
            raise Error("The evidence must contain a measurement, numeric result and original acquisition.")
        completed={}
        for name,expected in entries.items():
            data=read_member(archive,members,name,EVIDENCE_LIMIT)
            if digest(data)!=expected:
                raise Error(f"Evidence entry {name} differs from its recorded digest.",status=409)
            completed[name]=data
    document=mapping(parse(completed["measurement.json"],"Evidence measurement"),"Evidence measurement")
    record=StoredResult.load(document)
    signature=digest(canonical({field:item for field,item in document.items() if field not in ("id","saved_at","content_sha256")}))
    if signature!=metadata.get("measurement_content_sha256") or signature!=record.signature:
        raise Error("Evidence measurement content differs from its recorded digest.",status=409)
    if record.id!="mea-"+signature[:24] or record.id!=metadata.get("measurement_id"):
        raise Error("Evidence measurement identity differs from the recorded manifest.",status=409)
    return {"manifest":metadata,"measurement":document,"files":completed}
