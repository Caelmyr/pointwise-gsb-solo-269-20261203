"use strict";

const byId=id=>document.getElementById(id);
const clone=value=>structuredClone(value);
const state={methods:[], method:"native", acquisitions:[], acquisition:null, availableFrames:[], example:{}, memory:0,
  remembered:{}, prefs:null, guide:null, current:null, sourcePreview:null, secondary:null, secondFrames:[]};

async function api(uri,options={}){
  const response=await fetch(uri,options);
  const form=await response.json();
  if(!response.ok)throw Error(form.error?.message||`Request failed (${response.status}).`);
  return form;
}
function json(body,method="POST"){
  return {method,headers:{"Content-Type":"application/json"},body:JSON.stringify(body)};
}
function make(tag,label=null,parent=null){
  const node=document.createElement(tag);
  if(label!==null)node.textContent=label;
  if(parent)parent.append(node);
  return node;
}
function flash(message="",kind="notice"){
  const target=byId("banner");
  target.hidden=!message;
  target.dataset.kind=kind;
  target.textContent=message;
}
function busy(button,job){
  return async event=>{
    if(event && event.type==="submit")event.preventDefault();
    const control=typeof button==="string"?byId(button):button;
    if(control)control.disabled=true;
    try{await job(event);}
    catch(error){flash(error.message,"error");byId("formState").textContent="";}
    finally{if(control)control.disabled=false;}
  };
}
function fmt(value){
  if(value===null||value===undefined)return "Unavailable";
  if(typeof value==="boolean")return value?"Yes":"No";
  if(typeof value==="number"){
    if(Number.isInteger(value))return value.toLocaleString("en");
    return Number(value.toPrecision(5)).toString();
  }
  return String(value);
}
function caption(raw){
  const labels={adc:"ADC",nm:"nm",rmse:"RMSE",id:"ID",sha256:"SHA-256",px:"px",snr:"SNR"};
  return raw.split("_").map((part,i)=>labels[part]||(i===0?part[0].toUpperCase()+part.slice(1):part)).join(" ");
}
function addOption(menu,key,label){
  const choice=make("option",label,menu);
  choice.value=key;
  return choice;
}
function selectedFrames(roles,frames=state.availableFrames){
  return frames.filter(frame=>!roles||roles.includes(frame.role));
}
function holder(parent,label){
  const wrap=make("label",null,parent);
  wrap.className="field";
  make("span",label,wrap);
  return wrap;
}
function getValue(path){
  return path.reduce((value,part)=>value?.[part],state.prefs);
}
function setValue(path,value){
  let seed=state.prefs;
  for(let i=0;i<path.length-1;i++){
    const key=path[i];
    const wantsArray=typeof path[i+1]==="number";
    if(seed[key]===null||typeof seed[key]!=="object"||Array.isArray(seed[key])!==wantsArray)seed[key]=wantsArray?[]:{};
    seed=seed[key];
  }
  const end=path.at(-1);
  if(value===undefined)delete seed[end];
  else seed[end]=value;
  byId("recipeRaw").value=JSON.stringify(state.prefs,null,2);
}
function select(parent,label,path,choices,{multi=false,after=null}={}){
  const node=make("select",null,holder(parent,label));
  node.dataset.control=path.join(".");
  node.multiple=multi;
  if(!multi)addOption(node,"","Select "+label.toLowerCase());
  for(const [value,listed] of choices)addOption(node,value,listed);
  const value=getValue(path);
  if(multi)for(const option of node.options)option.selected=Array.isArray(value)&&value.includes(option.value);
  else node.value=value??"";
  node.onchange=()=>{
    const selection=multi?[...node.selectedOptions].map(item=>item.value):node.value||undefined;
    setValue(path,selection);
    if(after)after(selection);
  };
  return node;
}
function original(parent,label,path,{roles=null,multi=false,after=null,frames=null}={}){
  const choices=selectedFrames(roles,frames||state.availableFrames).map(frame=>[frame.id,`${frame.title} · ${frame.excitation_nm?frame.excitation_nm+" nm":frame.role}`]);
  return select(parent,label,path,choices,{multi,after});
}
function numeric(parent,label,path,{step="any",minimum=null,maximum=null}={}){
  const node=make("input",null,holder(parent,label));
  node.type="number";node.step=step;node.value=getValue(path)??"";node.dataset.control=path.join(".");
  if(minimum!==null)node.min=minimum;
  if(maximum!==null)node.max=maximum;
  node.oninput=()=>setValue(path,node.value===""?undefined:node.valueAsNumber);
  return node;
}
function tuple(parent,label,path,count,{step="any",names=null}={}){
  const section=make("div",null,parent);
  section.className="two";
  const controls=[];
  for(let i=0;i<count;i++){
    const row=holder(section,names?.[i]||`${label} ${i+1}`);
    const node=make("input",null,row);
    node.type="number";node.step=step;node.value=getValue(path)?.[i]??"";
    node.dataset.control=`${path.join(".")}.${i}`;
    controls.push(node);
  }
  for(const node of controls)node.oninput=()=>{
    if(controls.every(item=>item.value!==""))setValue(path,controls.map(item=>item.valueAsNumber));
  };
}
function jsonField(parent,label,path,suggest=[],rows=5){
  const node=make("textarea",null,holder(parent,label));
  node.rows=rows;
  node.spellcheck=false;
  node.dataset.control=path.join(".");
  node.value=JSON.stringify(getValue(path)??suggest,null,2);
  const update=()=>{
    try{
      const parsed=JSON.parse(node.value);
      node.setCustomValidity("");
      setValue(path,parsed);
    }catch(error){node.setCustomValidity("Enter a complete JSON value.");}
  };
  node.oninput=update;
  return node;
}
function box(parent,label){
  const block=make("div",null,parent);
  block.className="subfields";
  make("h3",label,block);
  return block;
}
function fixedBand(parent,path=["band_nm"]){
  tuple(parent,"Emission band",path,2,{names:["Band start (nm)","Band stop (nm)"]});
}
function specimenOptions(node,multi=false){
  original(node,multi?"Specimen originals":"Specimen original",[multi?"exposures":"capture"],
    {roles:["sample","holdout"],multi,after:chosen=>{
      const first=Array.isArray(chosen)?chosen[0]:chosen;
      if(first)showSource(first);
    }});
}
function installMethodControls(){
  const body=byId("controls");
  body.replaceChildren();
  if(state.method==="native"){
    original(body,"Camera original",["capture"],{after:showSource});
    const positions=box(body,"Native camera coordinates");
    const fields=make("div",null,positions);
    fields.className="two";
    const [w,h]=state.acquisition.manifest.native_dimensions;
    numeric(fields,"Column x",["x"],{minimum:0,maximum:w-1,step:1});
    numeric(fields,"Row y",["y"],{minimum:0,maximum:h-1,step:1});
    numeric(positions,"Neighbourhood radius (pixels)",["radius"],{minimum:0,maximum:18,step:1});
  }else if(state.method==="detector"){
    original(body,"Target original",["capture"],{after:showSource});
    const references=box(body,"Independent detector references");
    select(references,"Dark response",["calibration","dark_model"],
      [["constant offset","Independently measured offset"],["exposure fit","Exposure-dependent fit"]]);
    original(references,"Capped originals",["calibration","dark_exposures"],{roles:["dark"],multi:true});
    original(references,"Flat originals",["calibration","flat_exposures"],{roles:["flat"],multi:true});
    const verification=make("details",null,body);
    make("summary","Verify independent radiometry",verification);
    const known={withheld_dark:[{id:"cap-held"}],withheld_flat:[{id:"irradiance-3",radiance:.065}]};
    const heldCalibration={...state.prefs.calibration,dark_exposures:["cap-1","cap-2","cap-3"],flat_exposures:["flat-1","flat-2"]};
    const audit=jsonField(verification,"Held dark and live reference assignments",["radiometric_audit"],{},5);
    if(state.acquisition?.manifest?.program_originals&&state.availableFrames.some(frame=>frame.id==="cap-held")){
      const example=make("button","Use independent training originals",verification);
      example.type="button";example.className="plain";
      example.onclick=()=>{
        setValue(["radiometric_audit"],known);
        setValue(["calibration"],heldCalibration);
        installMethodControls();
        byId("controls").querySelector("details").open=true;
      };
    }
    const reset=make("button","Clear independent check",verification);
    reset.type="button";reset.className="plain";
    reset.onclick=()=>{setValue(["radiometric_audit"],undefined);audit.value="{}";audit.setCustomValidity("");};
  }else if(state.method==="dispersion"){
    const references=box(body,"Native lamp peaks");
    jsonField(references,"Recorded line marks",["dispersion","line_marks"],[],9);
    const row=make("div",null,references);row.className="two";
    numeric(row,"Polynomial degree",["dispersion","dispersion_degree"],{minimum:1,maximum:3,step:1});
    numeric(row,"Held error limit (nm)",["dispersion","maximum_held_error_nm"],{minimum:.001,maximum:20});
    make("p","Each mark contains source, window, wavelength_nm and use.",references).className="small";
  }else if(state.method==="spectrum"||state.method==="matrix"){
    specimenOptions(body,true);
    fixedBand(body);
    if(state.method==="matrix"){
      select(body,"Combine repeated acquisitions",["repeat_weighting"],[
        ["recorded monitor exposure","Recorded monitor × time"],["equal independent captures","Equal independent captures"],
        ["independent inverse variance","Independent inverse variance"]]);
      tuple(body,"Read one matrix cell",["at_cell_nm"],2,{names:["Cell excitation (nm)","Cell emission (nm)"]});
    }
  }else if(state.method==="pump"){
    specimenOptions(body);
    original(body,"Independent empty holder",["blank"],{roles:["blank"],after:chosen=>{if(chosen)showSource(chosen);}});
    numeric(body,"Elastic guard (nm)",["elastic_guard_nm"],{minimum:.005,maximum:60});
    select(body,"Blank scaling",["blank_scaling"],[["measured pump and time","Measured pump and time"],
      ["independent elastic anchors","Independent elastic anchors"],["fixed measured throughput","Fixed measured throughput"]]);
    fixedBand(body);
  }else if(state.method==="orders"){
    fixedBand(body);
    jsonField(body,"Recorded filter and standard assignments",["setups"],[],10);
    numeric(body,"Optical mixture tolerance",["absolute_sensor_mixture_tolerance"],{minimum:.000001});
  }else if(state.method==="slit_readout"){
    fixedBand(body);
    jsonField(body,"Two cassettes, four independent lamp originals each",["cassettes"],[],12);
    jsonField(body,"Paired target originals (cassette order)",["target_frames"],[],4);
    jsonField(body,"Independent full and masked return pairs",["return_frames"],[],8);
    const toggles=make("div",null,body);toggles.className="two";
    const narrow=holder(toggles,"Narrow-mask compatible sheet");
    const narrowBox=make("input",null,narrow);narrowBox.type="checkbox";narrowBox.checked=!!getValue(["narrow_compatible_sheet"]);
    narrowBox.onchange=()=>setValue(["narrow_compatible_sheet"],narrowBox.checked||undefined);
    numeric(body,"Maximum weight cells (blank = all supported cells)",["maximum_weight_cells"],{minimum:4,step:1});
    const pump=box(body,"Independent pump absorption returns");
    make("p","Attach the held-full / held-narrow three-head pump CSVs. Each file is read with its own dark codes and photon scale.",pump).className="small";
    const pumpInput=make("input",null,pump);pumpInput.type="file";pumpInput.multiple=true;pumpInput.accept=".csv,text/csv";
    pumpInput.onchange=busy(pumpInput,async()=>{
      const files=[...pumpInput.files];
      const entries=(getValue(["pump_returns"])??[]).filter(existing=>!files.some(f=>f.name.startsWith(existing.label)));
      for(const file of files){
        entries.push({label:file.name.replace(/-pump\.csv$/,""),csv_text:await file.text()});
      }
      setValue(["pump_returns"],entries);
      flash(`Attached ${files.length} independent pump return file(s).`);
    });
    if(getValue(["pump_returns"])?.length){
      make("p",`Attached: ${getValue(["pump_returns"]).map(x=>x.label).join(", ")}`,pump).className="small";
    }
  }else if(state.method==="transport"){
    fixedBand(body);
    if(state.prefs.path_observations)jsonField(body,"Physical path observations",["path_observations"],[],8);
    else{
      specimenOptions(body);
      const transmission=box(body,"Paired transmission originals");
      original(transmission,"Material in path",["transmission",0],{roles:["transmission"]});
      original(transmission,"Empty physical path",["transmission",1],{roles:["transmission"]});
      numeric(body,"Collection optical depth fraction",["collection_optical_depth_fraction"],{minimum:0,maximum:6});
    }
  }else if(state.method==="mixture"){
    specimenOptions(body,true);
    original(body,"Independent repeat originals",["held"],{roles:["holdout","sample"],multi:true});
    jsonField(body,"Independent pure source assignments",["references"],[],7);
    fixedBand(body);
  }else if(state.method==="visit"){
    const repeat=make("select",null,holder(body,"Repeat acquisition ZIP"));
    addOption(repeat,"","Current native acquisition");
    for(const available of state.acquisitions)if(available.id!==state.acquisition.id)addOption(repeat,available.id,available.title);
    repeat.value=state.secondary||"";
    repeat.onchange=busy(repeat,async()=>{
      state.secondary=repeat.value||null;
      state.secondFrames=state.secondary?(await api(`/api/acquisitions/${state.secondary}`)).acquisition.frames:[];
      setValue(["repeat","capture"],undefined);
      installMethodControls();
    });
    original(body,"Initial camera original",["initial","capture"],{roles:["sample","holdout"]});
    original(body,"Repeat camera original",["repeat","capture"],{roles:["sample","holdout"],frames:state.secondary?state.secondFrames:null});
    select(body,"Physical comparison mode",["comparison_mode"],[
      ["repeat at same setup","Repeat at same setup"],["compare optical paths","Compare optical paths"],
      ["compare excitation settings","Compare excitation settings"]]);
    jsonField(body,"Verification bands in nanometres",["bands_nm"],[],4);
    const limits=make("div",null,body);limits.className="two";
    numeric(limits,"Shared wavelength fraction",["minimum_shared_wavelength_fraction"],{minimum:.05,maximum:1});
    numeric(limits,"Absolute band tolerance",["maximum_absolute_band_delta"],{minimum:.000001});
  }
  if(["spectrum","matrix","pump","orders","slit_readout","transport","mixture"].includes(state.method)){
    const optics=make("details",null,body);
    make("summary","Extraction window",optics);
    tuple(optics,"Detector extraction coordinates",["window"],4,{step:1,names:["Left x","Top y","Right x","Bottom y"]});
    numeric(optics,"Minimum native row fraction",["minimum_row_support"],{minimum:.05,maximum:1});
  }
  const raw=byId("recipeRaw");
  raw.value=JSON.stringify(state.prefs,null,2);
  makeFacts([]);
}
function setPicture(path,native=false){
  const image=byId("visual");
  image.hidden=!path;
  byId("visualEmpty").hidden=!!path;
  if(path)image.src=path;else image.removeAttribute("src");
  image.classList.toggle("native-image",native);
  image.classList.toggle("probe-target",state.method==="native"&&native);
}
function downloads(display){
  for(const key of ["itemOriginal","itemSupport","plotDownload","recordDownload"]){
    const link=byId(key);
    link.hidden=!display[key];
    if(display[key])link.href=display[key];else link.removeAttribute("href");
  }
}
function showSource(id){
  if(!id||!state.acquisition)return;
  const capture=state.availableFrames.find(one=>one.id===id);
  if(!capture)return;
  const root=`/api/acquisitions/${state.acquisition.id}/captures/${encodeURIComponent(id)}`;
  state.sourcePreview=id;
  byId("resultTitle").textContent=capture.title;
  setPicture(root+"/preview",true);
  downloads({itemOriginal:root+"/original",itemSupport:capture.support?root+"/original?coverage=yes":null});
  byId("resultDetails").hidden=true;
  byId("saveForm").hidden=true;
  makeFacts([["Observed pixels",capture.native_observed_pixels],["Missing pixels",capture.native_missing_pixels],
    ["Camera tick",capture.sampled_camera_tick],["Excitation nm",capture.excitation_nm]]);
}
function makeFacts(chips){
  const target=byId("resultFacts");
  target.replaceChildren();
  for(const [label,value] of chips){
    const card=make("div",null,target);
    card.className="fact";
    make("strong",fmt(value),card);
    make("label",label,card);
    card.title=fmt(value);
  }
}
function firstLabel(record){
  return record?.source?.id||record?.specimen?.id||record?.original?.id||record?.original?.source_sha256||record?.id||null;
}
function chipsFor(method,summary){
  if(method==="native")return [["Original ADC",summary.native_probe.original_adc_code],["Supported site",summary.native_probe.supported_original_xy],
    ["Probe x",summary.native_probe.native_camera_xy[0]],["Probe y",summary.native_probe.native_camera_xy[1]]];
  if(method==="detector"&&summary.summary.independent_held_quality)return [["Held camera check",summary.summary.independent_held_radiometry_passes],
    ["Independent checks",summary.summary.independent_held_quality.length],
    ["Qualified first region",summary.summary.independent_held_quality[0]?.qualified_native_sites]];
  if(method==="detector")return [["Calibrated sites",summary.summary.calibrated_supported_pixels??summary.summary.supported_fit_sites],
    ["Independent references",summary.summary.independent_flat_count??summary.summary.independent_certified_originals??summary.summary.independent_held_quality?.length],
    ["Saturation",summary.summary.saturated_original_pixels]];
  if(method==="dispersion")return [["Calibrated columns",summary.calibrated_detector_columns],
    ["Held marks",summary.held_lines.length],["Held passes",summary.calibration.held_wavelength_validation]];
  if(method==="spectrum"){
    const band=summary.spectra[0]?.observed_band;
    return [["Measured band area",band?.observed_integrated_radiance_nm],
      ["Band support",band?.fraction_of_requested_band_observed],["Original traces",summary.spectra.length]];
  }
  if(method==="matrix")return [["Excitation groups",summary.excitation_groups],["Supported cells",summary.qualified_matrix_cells],
    ["Missing cells",summary.unsupported_matrix_cells],["Peak (nm)",summary.peak?.emission_nm]];
  if(method==="pump")return [["Eligible emission bins",summary.qualified_nonelastic_bins],
    ["Elastic bins quarantined",summary.quarantined_elastic_bins],["Residual passes",summary.residual_elastic_passes]];
  if(method==="orders")return [["Physical rank",summary.selected_fit.weighted_rank],["Held originals",summary.independent_cassette_observations.length],
    ["Held agreement",summary.independent_cassette_agrees],["Input modes",summary.measured_cassette_responses.length]];
  if(method==="slit_readout")return [["Plane A readout",summary.plane_a_emission_readout],
    ["2-sigma half width",summary.readout_uncertainty?.two_sigma_half_width],
    ["Emission label",summary.emission_label_allowed],["Weight cells",summary.weight_cell_count],
    ["Precision course",summary.precision_course_pass],
    ["Absorption decision",summary.absorption_evidence?.return_decision]];
  if(method==="transport")return [["Physical rank",summary.fit?.weighted_rank],["Independent paths",summary.usable_held_count],
    ["Transmittance bins",summary.qualified_transmission_bins],["Held rank checks",summary.independently_checked_rank]];
  if(method==="mixture")return [["Physical rank",summary.fit.weighted_rank],["Sources",summary.real_pure_source_measurements.length],
    ["Observed held cells",summary.held_closure?.joint_supported_native_cells],["Held map qualifies",summary.qualified_source_attribution]];
  if(method==="visit")return [["Receipt",summary.overall_status.toUpperCase()],["Measured bands",summary.native_band_measurements.length],
    ["Same excitation",summary.physical_setup.same_measured_pump_setting]];
  return [];
}
function table(parent,title,value,level=0){
  const chunk=make("div",null,parent);
  chunk.className="table-group";
  if(title)make("h3",title,chunk);
  const entries=Object.entries(value).filter(entry=>entry[1]===null||typeof entry[1]!=="object");
  if(entries.length){
    const lines=make("table",null,chunk);
    for(const [key,element] of entries){
      const row=make("tr",null,lines);
      make("th",caption(key),row);
      make("td",fmt(element),row);
    }
  }
  if(level>1)return;
  for(const [key,group] of Object.entries(value)){
    if(group===null||typeof group!=="object")continue;
    if(Array.isArray(group)&&group.every(one=>one===null||typeof one!=="object")){
      if(group.length)make("p",`${caption(key)} · ${group.map(fmt).join(", ")}`,chunk).className="small";
      continue;
    }
    const detail=make("details",null,chunk);make("summary",caption(key),detail);
    if(Array.isArray(group)){for(const [i,item] of group.slice(0,20).entries())if(item&&typeof item==="object")table(detail,firstLabel(item)||`Reading ${i+1}`,item,level+1);}
    else table(detail,"",group,level+1);
  }
}
function displayResult(response){
  const details=response.result.summary;
  state.current=response;
  byId("resultTitle").textContent=state.methods.find(one=>one.id===response.result.operation)?.title||"Measured result";
  byId("resultDetails").hidden=false;
  const receipt=byId("receipt");
  const trimmed={...response.result,evidence_arrays:response.result.evidence_arrays.map(({values,...meta})=>meta)};
  receipt.textContent=JSON.stringify(trimmed,null,2);
  const tableHolder=byId("summaryTables");
  tableHolder.replaceChildren();
  table(tableHolder,"",details);
  const archive=response.saved?.id;
  const isNative=response.result.operation==="native";
  if(isNative&&state.acquisition){
    const id=details.frame.id;
    const root=`/api/acquisitions/${state.acquisition.id}/captures/${encodeURIComponent(id)}`;
    state.sourcePreview=id;
    setPicture(root+"/preview",true);
    downloads({itemOriginal:root+"/original",itemSupport:details.frame.support?root+"/original?coverage=yes":null,
      plotDownload:response.chart_url+"?download=yes",recordDownload:archive?`/api/results/${archive}/evidence`:null});
  }else{
    setPicture(response.chart_url);
    downloads({plotDownload:response.chart_url+"?download=yes",recordDownload:archive?`/api/results/${archive}/evidence`:null});
  }
  makeFacts(chipsFor(response.result.operation,details));
  byId("formState").textContent=response.reopen?.recomputed_same_measurements?"Recomputed from saved originals":
    archive?"Measurement saved":"Measurement complete";
  byId("saveForm").hidden=!!archive||response.result.originals[0]?.id!==state.acquisition?.id;
  if(!archive)byId("saveName").value=byId("resultTitle").textContent;
}
async function listOriginals(){
  state.acquisitions=(await api("/api/acquisitions")).acquisitions;
  const select=byId("acquisitionList");
  select.replaceChildren();
  addOption(select,"","Select an acquisition");
  for(const item of state.acquisitions)addOption(select,item.id,item.title);
  select.value=state.acquisition?.id||"";
}
async function listRecords(){
  const where=state.acquisition?`?acquisition=${state.acquisition.id}`:"";
  const saved=(await api("/api/results"+where)).measurements;
  const list=byId("recordList");list.replaceChildren();
  for(const record of saved){
    const button=make("button",record.label,make("li",null,list));
    button.type="button";
    button.dataset.record=record.id;
    button.onclick=busy(button,async()=>reopen(record));
  }
  if(!saved.length)make("li","No saved measurements",list).className="small";
}
function nav(){
  const node=byId("operationList");node.replaceChildren();
  for(const method of state.methods){
    const element=make("button",null,node);
    element.type="button";
    element.classList.toggle("active",method.id===state.method);
    element.dataset.method=method.id;
    element.setAttribute("aria-current",method.id===state.method?"page":"false");
    make("i",null,element).setAttribute("aria-hidden","true");
    make("span",method.title,element);
    element.onclick=busy(element,async()=>chooseMethod(method.id));
  }
}
async function chooseMethod(id, override=null){
  state.method=id;
  nav();
  if(!state.acquisition)return;
  const method=state.methods.find(item=>item.id===id);
  byId("methodTitle").textContent=method.title;
  byId("methodHelp").textContent=method.instructions;
  state.guide=await api(`/api/acquisitions/${state.acquisition.id}/guidance/${id}`);
  state.prefs=clone(override??state.remembered[id]??state.example[id]??state.guide.suggested_settings);
  state.current=null;
  state.secondary=null;
  byId("formState").textContent="";
  byId("resultDetails").hidden=true;
  byId("saveForm").hidden=true;
  installMethodControls();
  const idHint=state.prefs.capture||state.prefs.exposures?.[0]||state.prefs.initial?.capture||state.availableFrames[0]?.id;
  if(idHint)showSource(idHint);
}
async function viewAcquisition(id,presets={}, seed=null){
  if(!id)return;
  const [data,reopened]=await Promise.all([seed||api(`/api/acquisitions/${id}`),api(`/api/acquisitions/${id}/workspace`)]);
  state.acquisition=data.acquisition;
  state.availableFrames=data.acquisition.frames;
  state.example=presets;
  state.memory=reopened.revision;
  state.remembered=reopened.values;
  byId("acquisitionList").value=id;
  byId("acquisitionTitle").textContent=data.saved.title;
  byId("acquisitionInfo").textContent=`${data.saved.capture_count} originals · ${data.saved.native_dimensions.join(" × ")} detector · 16-bit`;
  byId("trainingMark").hidden=!data.saved.program_originals;
  byId("sourceZip").href=`/api/acquisitions/${id}/archive`;
  byId("empty").hidden=true;
  byId("workspace").hidden=false;
  await Promise.all([chooseMethod(state.method),listRecords()]);
}
async function loadTraining(){
  const payload=await api("/api/demos/paper-and-cassettes",{method:"POST"});
  await listOriginals();
  await viewAcquisition(payload.acquisition.id,payload.example_settings,payload);
  flash("Program-generated training originals opened.");
}
async function calculate(saveAs=null){
  byId("formState").textContent="Reading original camera data…";
  const settings=state.prefs;
  const payload={settings};
  if(state.secondary)payload.repeat_acquisition=state.secondary;
  if(saveAs)payload.save_as=saveAs;
  const response=await api(`/api/acquisitions/${state.acquisition.id}/measure/${state.method}`,json(payload));
  displayResult(response);
  if(response.saved)await listRecords();
  return response;
}
async function reopen(record){
  if(record.primary_id!==state.acquisition?.id)await viewAcquisition(record.primary_id);
  const opened=await api(`/api/results/${record.id}/reopen`,{method:"POST"});
  await chooseMethod(opened.saved.method,opened.saved.request);
  if(opened.saved.secondary_id){
    state.secondary=opened.saved.secondary_id;
    state.secondFrames=(await api(`/api/acquisitions/${state.secondary}`)).acquisition.frames;
    installMethodControls();
  }
  displayResult(opened);
}
function setupGuide(){
  byId("guideButton").onclick=()=>{
    const list=byId("guideList");list.replaceChildren();
    for(const note of state.guide.known_original_constraints)make("p",note,list).className="quiet";
    for(const [role,rows] of Object.entries(state.guide.reference_material.by_role)){
      const show=make("details",null,list);
      make("summary",`${caption(role)} · ${rows.length}`,show);
      for(const cut of rows){
        const unit=make("button",`${cut.title} · ${cut.camera_tick??"No camera tick"}`,show);
        unit.className="plain";
        unit.onclick=busy(unit,async()=>{
          byId("guideDialog").close();
          await chooseMethod("native",{capture:cut.id,x:Math.floor(state.acquisition.manifest.native_dimensions[0]/2),
            y:Math.floor(state.acquisition.manifest.native_dimensions[1]/2),radius:1});
        });
      }
    }
    byId("guideDialog").showModal();
  };
}
function setupImport(){
  byId("addButton").onclick=()=>byId("importDialog").showModal();
  byId("inputMode").onchange=()=>{
    const assembled=byId("inputMode").value==="assemble";
    for(const x of document.querySelectorAll(".zip-only"))x.hidden=assembled;
    for(const x of document.querySelectorAll(".build-only"))x.hidden=!assembled;
  };
  byId("importForm").onsubmit=busy(byId("importForm").querySelector("button[type=submit]"),async()=>{
    const composed=byId("inputMode").value==="assemble";
    const bundle=new FormData();
    bundle.append("notes",byId("importNotes").value);
    if(composed){
      const manifest=byId("manifestFile").files[0];
      if(!manifest||!byId("cameraFiles").files.length)throw Error("Select the native manifest and independently recorded native images.");
      bundle.append("manifest",manifest);
      for(const source of byId("cameraFiles").files)bundle.append("camera_images",source);
    }else{
      const loaded=byId("zipFile").files[0];
      if(!loaded)throw Error("Select a native acquisition ZIP.");
      bundle.append("acquisition",loaded);
    }
    const fresh=await api("/api/acquisitions"+(composed?"/assemble":""),{method:"POST",body:bundle});
    byId("importDialog").close();
    await listOriginals();
    await viewAcquisition(fresh.acquisition.id,{},fresh);
    flash("The original acquisition was stored.");
  });
  byId("verifyButton").onclick=()=>byId("verifyDialog").showModal();
  byId("verifyForm").onsubmit=busy(byId("verifyForm").querySelector("button[type=submit]"),async()=>{
    const data=new FormData();
    data.append("evidence",byId("evidenceFile").files[0]);
    data.append("store",byId("verifyStore").checked?"yes":"no");
    const output=await api("/api/results/verify",{method:"POST",body:data});
    const note=byId("verificationResult");
    note.textContent="Original archive, recipe and numeric evidence match the recomputed measurement.";
    note.hidden=false;
    const stored=output.evidence_verification.stored_measurement;
    if(stored){
      await listOriginals();
      await viewAcquisition(stored.primary_id);
      await reopen(stored);
    }
  });
}
function wire(){
  byId("demoButton").onclick=busy("demoButton",loadTraining);
  byId("introDemo").onclick=busy("introDemo",loadTraining);
  byId("acquisitionList").onchange=busy("acquisitionList",event=>viewAcquisition(event.target.value));
  byId("recipeForm").onsubmit=busy("runButton",()=>calculate());
  byId("saveForm").onsubmit=busy(byId("saveForm").querySelector("button"),()=>calculate(byId("saveName").value.trim()));
  byId("applyRecipe").onclick=busy("applyRecipe",async()=>{
    const input=JSON.parse(byId("recipeRaw").value);
    if(!input||Array.isArray(input)||typeof input!=="object")throw Error("An optical recipe must be a JSON object.");
    state.prefs=input;
    installMethodControls();
    flash("Edited recipe applied to the measurement controls.");
  });
  byId("rememberButton").onclick=busy("rememberButton",async()=>{
    const recipe={...state.remembered,[state.method]:state.prefs};
    const saved=await api(`/api/acquisitions/${state.acquisition.id}/workspace`,json({revision:state.memory,values:recipe},"PUT"));
    state.remembered=saved.values;
    state.memory=saved.revision;
    flash("Measurement controls remembered on this volume.");
  });
  byId("visual").onclick=busy(null,async event=>{
    if(state.method!=="native"||!event.currentTarget.classList.contains("probe-target")||!state.sourcePreview)return;
    const rect=event.currentTarget.getBoundingClientRect();
    const [w,h]=state.acquisition.manifest.native_dimensions;
    setValue(["capture"],state.sourcePreview);
    setValue(["x"],Math.max(0,Math.min(w-1,Math.floor((event.clientX-rect.left)/rect.width*w))));
    setValue(["y"],Math.max(0,Math.min(h-1,Math.floor((event.clientY-rect.top)/rect.height*h))));
    installMethodControls();
    await calculate();
  });
  for(const button of document.querySelectorAll("[data-close]"))button.onclick=()=>byId(button.dataset.close).close();
  setupGuide();
  setupImport();
}
async function start(){
  state.methods=(await api("/api/operations")).operations;
  wire();
  nav();
  await listOriginals();
  await listRecords();
}
start().catch(error=>flash(error.message,"error"));
