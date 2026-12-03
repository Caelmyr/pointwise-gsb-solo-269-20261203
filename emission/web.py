"""The isolated normal EmissionAtlas HTTP service."""

from dataclasses import dataclass
from io import BytesIO, StringIO
import os
from pathlib import Path
from threading import BoundedSemaphore
from time import monotonic

from flask import Flask, Response, jsonify, request, send_file, send_from_directory, url_for
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from .assemble import assembly_result, read_uploaded_manifest
from .charts import chart
from .configuration import clean_recipe, guidance
from .contracts import Error, PROJECT_BYTES, boolean, choice, integer, mapping, parse, scalar, text, token
from .flow import ActiveResults, assert_reproduces, measure, operation, operations, reproduce, verify_and_import
from .native import density_plot
from .storage import EVIDENCE_LIMIT, Vault


STATIC=Path(__file__).resolve().parents[1]/"static"
HOST="127.0.0.1"
APP_RECEIPT="emission-atlas/1"


def _send(raw,mime,name=None):
    if name is None:
        result=Response(raw,content_type=mime)
        result.headers["Cache-Control"]="no-cache"
        return result
    return send_file(BytesIO(raw),mimetype=mime,as_attachment=True,download_name=name,max_age=0)


def _uploaded(name,limit):
    joined=request.files.get(name)
    if joined is None:
        raise Error(f"Select the {name} file for this operation.")
    raw=joined.stream.read(limit+1)
    if len(raw)>limit:
        raise Error(f"The uploaded {name} exceeds the work area limit.",status=413)
    if not raw:
        raise Error(f"The uploaded {name} has no bytes.")
    return raw,joined.filename


def _request_json(maximum=340000):
    if not request.is_json:
        raise Error("Send an application/json measurement request.",status=415)
    if request.content_length and request.content_length>maximum:
        raise Error("The measurement request is too large.",status=413)
    raw=request.stream.read(maximum+1)
    if len(raw)>maximum:
        raise Error("The measurement request is too large.",status=413)
    return mapping(parse(raw,"Measurement request"),"Measurement request")


def _qint(name,default,lo,hi):
    candidate=request.args.get(name)
    if candidate is None:
        return default
    try:
        convert=int(candidate)
    except ValueError as error:
        raise Error(f"{name} must be an integer.") from error
    return integer(convert,name,lo,hi)


def _bool_q(name,default):
    value=request.args.get(name)
    if value is None:
        return default
    return choice(value,name,("yes","no"))=="yes"


def _span():
    if "x0" not in request.args and "x1" not in request.args:
        return None
    try:
        zero=float(request.args["x0"])
        one=float(request.args["x1"])
    except (KeyError,ValueError) as exc:
        raise Error("A plot window needs two finite physical endpoints.") from exc
    return scalar(zero,"Start plot x",-1e8,1e8),scalar(one,"End plot x",zero+.000001,1e8)


@dataclass
class Dependencies:
    vault: Vault
    active: ActiveResults
    resource_limit: BoundedSemaphore

    def safe(self,capture, *args, **kwargs):
        if not self.resource_limit.acquire(blocking=False):
            raise Error("The work area is measuring other originals. Retry when a slot is free.",status=429)
        try:
            return capture(*args,**kwargs)
        finally:
            self.resource_limit.release()

    def screen(self,output, *, elapsed=None):
        run_id=self.active.remember(output)
        return {"run_id":run_id,"result":output.screen(),
                "chart_url":url_for("render_active",run_id=run_id),"measurement_wall_ms":elapsed}


def _response_headers(response):
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers["X-Frame-Options"]="SAMEORIGIN"
    response.headers["Referrer-Policy"]="same-origin"
    if request.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control","no-store")
    return response


def _error_response(problem):
    return jsonify({"error":{"message":str(problem),"field":problem.field}}),problem.status


def _http_error(problem):
    if request.path.startswith("/api/"):
        return jsonify({"error":{"message":problem.description,"field":None}}),problem.code
    return problem


def _size_error(problem):
    return _error_response(Error("This request exceeds the normal optical file upload size.",status=413))


def _normal_reads(app,box):
    @app.get("/")
    def page():
        return send_from_directory(STATIC,"index.html")

    @app.get("/health")
    def health():
        inspection=box.vault.health()
        status=200 if inspection["open"] and inspection["volume_writable"] else 503
        return jsonify({"product":"EmissionAtlas","schema":APP_RECEIPT,"persistence":inspection}),status

    @app.get("/api/operations")
    def list_operations():
        return jsonify({"operations":operations()})

    @app.get("/api/acquisitions")
    def list_acquisitions():
        return jsonify({"acquisitions":box.vault.acquisitions()})

    @app.get("/api/acquisitions/<key>")
    def detail_acquisition(key):
        data=box.safe(box.vault.acquisition,key)
        return jsonify({"acquisition":data.native.public(),"saved":data.listing()})

    @app.get("/api/acquisitions/<key>/archive")
    def get_archive(key):
        return _send(box.vault.source_bytes(key),"application/zip",f"{key}-native-acquisition.zip")

    @app.get("/api/acquisitions/<key>/manifest")
    def get_manifest(key):
        source=box.safe(box.vault.acquisition,key).native
        return _send(source.original_manifest,"application/json",f"{key}-native-manifest.json")

    @app.get("/api/acquisitions/<key>/captures/<capture>/preview")
    def frame_preview(key,capture):
        native=box.safe(box.vault.acquisition,key).native
        frame=native.frame(capture)
        source=density_plot(frame,masked=_bool_q("support",True),log=_bool_q("log",False))
        return _send(source,"image/png")

    @app.get("/api/acquisitions/<key>/captures/<capture>/original")
    def read_frame_original(key,capture):
        native=box.safe(box.vault.acquisition,key).native
        frame=native.frame(capture)
        wants_cover=_bool_q("coverage",False)
        name=frame.info.coverage_name if wants_cover else frame.info.original_name
        if name is None:
            raise Error("This exposure declares full support without a separate camera mask.",status=404)
        mime="image/png" if wants_cover else frame.media_type
        return _send(native.materials[name],mime,name.rsplit("/",1)[-1])

    @app.get("/api/acquisitions/<key>/guidance/<method>")
    def measurement_guidance(key,method):
        data=box.safe(box.vault.acquisition,key).native
        query={}
        if request.args.get("capture"):
            query["capture"]=request.args["capture"]
        return jsonify(guidance(data,method,query))

    @app.post("/api/acquisitions/<key>/pump-return")
    def read_pump_return(key):
        native=box.safe(box.vault.acquisition,key).native
        raw,name=_uploaded("pump_csv",8*1024*1024)
        if not name.lower().endswith(".csv"):
            raise Error("Select the independent pump return CSV with its original codes.")
        try:
            plane_a=scalar(float(request.form.get("plane_a_readout","0")),"Plane A readout",-1e6,1e6)
        except (TypeError, ValueError) as exc:
            raise Error("Plane A readout must be a finite number.") from exc
        from .pump_monitor import absorption_report
        report=absorption_report(StringIO(raw.decode("utf-8")),name,native.archive_sha,plane_a)
        return jsonify({"pump_return":report})


def _commits(app,box,demo):
    @app.post("/api/acquisitions")
    def insert_acquisition():
        raw,name=_uploaded("acquisition",PROJECT_BYTES)
        notes=request.form.get("notes","")
        saved=box.safe(box.vault.store_source,raw,name,notes)
        return jsonify({"acquisition":saved.native.public(),"saved":saved.listing()}),201

    @app.post("/api/acquisitions/assemble")
    def assemble_originals():
        manifest=read_uploaded_manifest(request.files.get("manifest"))
        files=request.files.getlist("camera_images")
        bundle,native,details=box.safe(assembly_result,manifest,files)
        selected=boolean(request.form.get("download_only","no")=="yes","Download only")
        if selected:
            return _send(bundle,"application/zip",f"{native.id}-assembled-native.zip")
        saved=box.safe(box.vault.store_source,bundle,f"{native.id}-assembled-native.zip",request.form.get("notes",""))
        return jsonify({"assembly":details,"acquisition":saved.native.public(),"saved":saved.listing()}),201

    @app.get("/api/demos")
    def available_examples():
        return jsonify({"examples":demo.catalog()})

    @app.post("/api/demos/<example>")
    def open_example(example):
        item=demo.read(example)
        saved=box.safe(box.vault.store_source,item["original"],item["archive_name"],item["notes"])
        return jsonify({"acquisition":saved.native.public(),"saved":saved.listing(),"example_settings":item["settings"]}),201

    @app.get("/api/acquisitions/<key>/workspace")
    def get_workspace(key):
        return jsonify(box.vault.workspace(key))

    @app.put("/api/acquisitions/<key>/workspace")
    def update_workspace(key):
        added=_request_json()
        saved=box.vault.save_workspace(key,added.get("values"),added.get("revision"))
        return jsonify(saved)


def _calculation_routes(app,box):
    @app.post("/api/acquisitions/<key>/measure/<method>")
    def execute_measurement(key,method):
        operation(method)
        started=monotonic()
        cfg=_request_json()
        controls=clean_recipe(method,mapping(cfg.get("settings"),"Physical measurement recipe"))
        second=cfg.get("repeat_acquisition")
        if second is not None:
            second=token(second,"Independent repeat acquisition ID")
        first=box.safe(box.vault.acquisition,key).native
        extra=box.safe(box.vault.acquisition,second).native if second else None
        observed=box.safe(measure,first,method,controls,extra)
        timing=round((monotonic()-started)*1000)
        rendered=box.screen(observed,elapsed=timing)
        name=cfg.get("save_as")
        if name is not None:
            title=text(name,"Saved measurement label",135)
            rendered["saved"]=box.vault.store_result(first.id,method,title,controls,observed.receipt(),second)
        return jsonify(rendered),201 if name is not None else 200

    @app.get("/api/results/active/<run_id>/figure")
    def render_active(run_id):
        run=box.active.get(token(run_id,"Recent measurement ID"))
        width=_qint("width",920,340,1920)
        height=_qint("height",375,250,1100)
        art=box.safe(chart,run,width,height,_span())
        label=f"{run.method.key}-measurement.png" if _bool_q("download",False) else None
        return _send(art,"image/png",label)

    @app.get("/api/results")
    def result_index():
        return jsonify({"measurements":box.vault.results(request.args.get("acquisition"))})

    @app.get("/api/results/<result_id>")
    def saved_result(result_id):
        row=box.vault.result(result_id)
        return jsonify({"measurement":row,"rehydrate_url":url_for("reopen_result",result_id=result_id),
                        "export_url":url_for("export_saved",result_id=result_id)})

    @app.post("/api/results/<result_id>/reopen")
    def reopen_result(result_id):
        output,replay=box.safe(reproduce,box.vault,result_id)
        response=box.screen(output)
        response["reopen"]=replay
        response["saved"]=box.vault.result(result_id)
        return jsonify(response)

    @app.get("/api/results/<result_id>/evidence")
    def export_saved(result_id):
        output,replay=box.safe(assert_reproduces,box.vault,result_id)
        archive=box.safe(box.vault.export_result,result_id,output.bundle_arrays(),output.tables())
        return _send(archive,"application/zip",f"{result_id}-original-evidence.zip")

    @app.post("/api/results/verify")
    def verify_evidence():
        raw,name=_uploaded("evidence",EVIDENCE_LIMIT)
        persist=choice(request.form.get("store","no"),"Store verified evidence",("yes","no"))=="yes"
        output,receipt=box.safe(verify_and_import,box.vault,raw,persist=persist)
        response=box.screen(output)
        response["evidence_verification"]=receipt
        response["checked_bundle"]=name
        return jsonify(response),201 if persist else 200


def create_app(data_directory=None,demo_provider=None):
    root=data_directory or os.environ.get("EMISSION_DATA","./data")
    if demo_provider is None:
        from .fixtures.library import DemoLibrary
        demo_provider=DemoLibrary()
    app=Flask(__name__,static_folder=str(STATIC),static_url_path="/assets")
    app.config.update(MAX_CONTENT_LENGTH=EVIDENCE_LIMIT+2*1024*1024,MAX_FORM_PARTS=240,
                      MAX_FORM_MEMORY_SIZE=380000,JSON_SORT_KEYS=False)
    app.json.sort_keys=False
    box=Dependencies(Vault(root),ActiveResults(),BoundedSemaphore(2))
    app.extensions["optical_volume"]=box
    app.after_request(_response_headers)
    app.register_error_handler(Error,_error_response)
    app.register_error_handler(RequestEntityTooLarge,_size_error)
    app.register_error_handler(HTTPException,_http_error)
    _normal_reads(app,box)
    _commits(app,box,demo_provider)
    _calculation_routes(app,box)
    return app


def main():
    create_app().run(host=os.environ.get("EMISSION_BIND",HOST),port=int(os.environ.get("EMISSION_PORT","8080")),
                     threaded=True,debug=False,use_reloader=False)


if __name__=="__main__":
    main()
