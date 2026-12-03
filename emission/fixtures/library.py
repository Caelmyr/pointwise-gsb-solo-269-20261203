"""Deterministic inert optical training originals. The normal engine is used for all analysis."""

from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile

import numpy as np

from ..contracts import canonical, digest
from ..native import png, write_member


WIDTH,HEIGHT=241,34
AXIS=320.+2.5*np.arange(WIDTH)
ORDERS=(("Clear",1.,1.),("Longpass",.85,.025),("Amber",.07,.12))
BAND=[504.,548.]
MIX_BAND=[737.,784.]


def peak(center,spread):
    values=np.exp(-.5*((AXIS-center)/spread)**2)
    return values/(values.sum()*2.5)


class LabSample:
    def __init__(self,name,seed):
        self.title=name
        self.random=np.random.default_rng(seed)
        self.time=seed*11
        y,x=np.indices((HEIGHT,WIDTH))
        self.dark=117+1.7*np.cos(x/13)+1.1*np.sin(y/4)
        self.rate=4+.5*np.cos(x/17)+.3*np.cos(y/4)
        self.gain=27200*(.89+.10*np.sin(x/33+.28)+.055*np.cos(y/4.)+.03*x/WIDTH)
        self.frames=[]
        self.originals={}
        self.pedestal=np.broadcast_to(.0002+0.00005*np.cos(AXIS/33),(HEIGHT,WIDTH))

    def record(self,key,role,pattern, *, pump=None,time=1.,monitor=1.,path="Front collection",filter_="Clear",stage="Slide A",
               gap=None, noise=.48):
        native_window=np.ones((HEIGHT,WIDTH),bool)
        native_window[:1,:]=False
        native_window[-1:,:]=False
        if gap:
            left,right,start_row,stop_row=gap
            native_window[start_row:stop_row,left:right]=0
        surface=np.array(pattern,dtype=float)
        native_signal=self.gain*(surface*time*monitor)
        codes=np.rint(np.clip(self.dark+self.rate*time+native_signal+self.random.normal(0,noise,self.dark.shape),0.,65535)).astype(np.uint16)
        batch=png(codes)
        mask=png(native_window.astype(np.uint8)*255)
        source=f"camera/{key}.png"
        coverage=f"support/{key}.png"
        self.originals[source]=batch
        self.originals[coverage]=mask
        self.frames.append({"id":key,"role":role,"title":key.replace("-"," "),"path":source,"support":coverage,
                            "excitation_nm":pump,"independent_pump_monitor":monitor,"recorded_exposure":time,
                            "sampled_camera_tick":self.time+113*len(self.frames),"stage":stage,"optical_path":path,
                            "filter_id":filter_,"sha256_png":digest(batch),"sha256_support":digest(mask)})

    def calibration(self):
        for i,t in enumerate((.6,1.,1.5)):
            self.record(f"cap-{i+1}","dark",0.,time=t,monitor=1.)
        self.record("cap-held","dark",0.,time=1.16,monitor=1.)
        for i,t in enumerate((.78,1.23)):
            self.record(f"flat-{i+1}","flat",.32,time=t,monitor=1.)
        for i,strength in enumerate((.025,.092,.065)):
            self.record(f"irradiance-{i+1}","irradiance",strength,time=[.74,1.12,.91][i],monitor=1.)
        first=(342.5,455.,575.,755.,887.5)
        lamp=sum(4.1*peak(nm,3.45) for nm in first)+.002
        second=sum(3.7*peak(nm,3.7) for nm in (510.,670.,820.))+.002
        self.record("lamp-fit","line calibration",lamp)
        self.record("lamp-held","line calibration",second,time=1.07)

    def mixtures(self):
        wavelengths=(365,405,455)
        for i,nm in enumerate(wavelengths):
            first=(.86+.27*i)*peak(527,11.)+(.31-.09*i)*peak(598,14.)
            second=(.23+.11*i)*peak(527,11.)+(1.45-.39*i)*peak(612.,12.)
            empty=.11*peak(nm,3.1)+.009*peak(735,18.)+self.pedestal
            mixture=.71*first+.45*second
            self.record(f"clear-holder-{nm}","blank",empty,pump=nm,monitor=.94+.04*i,time=1.04)
            self.record(f"mint-reference-{nm}","emission standard",first,pump=nm,monitor=.80+.07*i,time=.89)
            self.record(f"amber-reference-{nm}","emission standard",second,pump=nm,monitor=.95-.04*i,time=1.06)
            gap=(73,78,9,21) if i==1 else None
            self.record(f"paper-fit-{nm}","sample",mixture+empty,pump=nm,monitor=.88+.08*i,time=.80+.06*i,gap=gap)
            self.record(f"paper-held-{nm}","holdout",mixture*1.014+empty,pump=nm,monitor=1.07-.06*i,time=1.09)
            if i==0:
                self.record(f"paper-repeat-{nm}","holdout",mixture*1.004+empty,pump=nm,monitor=1.06,time=1.03)
        missing=1.2*peak(540,13.)+.25*peak(604,10.)+.1*peak(405,3.4)
        self.record("fiber-window-hold","holdout",missing,pump=405,monitor=.96,time=1.0,gap=(78,96,4,28))
        swapped=.43*peak(527,11.)+.64*peak(602,17.)+.3*peak(405,3.1)
        self.record("fiber-shifted-repeat","holdout",swapped,pump=405,monitor=.88,time=1.09)

    def interference(self):
        for i,(kind,direct,leak) in enumerate(ORDERS):
            response=peak(760,10.)
            orange=peak(603,9.)
            dark_background=self.pedestal*.68
            uniform=dark_background+.00015*peak(820,15)
            name=kind.lower()
            orange_response=(.82,.02,.85)[i]
            self.record(f"{name}-direct","emission standard",.83*(direct*response+orange_response*.5*orange)+uniform,
                        path="Cassette station",filter_=kind)
            self.record(f"{name}-order","order standard",.63*leak*response+uniform,
                        path="Cassette station",filter_=kind)
            gap=(168,175,10,15) if i==2 else None
            sample=.299*direct*response+.552*leak*response+orange_response*.68*orange+uniform
            for j,tag in enumerate(("sample","holdout")):
                self.record(f"{name}-layer-{j+1}",tag,sample*(1.+.006*j),path="Cassette station",filter_=kind,
                            pump=380,monitor=.94+.04*j,time=.97+.14*j,gap=gap)

    def path_views(self):
        continuum=.22+.02*np.cos((AXIS-620)/23)
        green=np.exp(-.5*((AXIS-524)/24)**2)
        red=np.exp(-.5*((AXIS-614)/24)**2)
        for i,(name,gt,rt) in enumerate((("front",.47,.95),("through",.84,.88),("reverse",.90,.94))):
            trans=.98-(1-gt)*green-(1-rt)*red
            self.record(f"{name}-empty","transmission",continuum,path=name)
            self.record(f"{name}-occupied","transmission",continuum*trans,path=name)
            effective_green=.91*peak(526,12.)*trans
            effective_red=peak(612,13.)*trans*(.26+.39*(1-gt))
            self.record(f"{name}-dye","sample" if i<2 else "holdout",effective_green+effective_red+self.pedestal,
                        pump=405,path=name,monitor=.85+.05*i,time=1.1)
        self.record("front-dye-held","holdout",effective_green*.51+effective_red*1.45,pump=405,path="front",monitor=.95,time=1.09)

    def bundle(self):
        raw={"schema":"emission-atlas-native/1","title":self.title,"module":"Inert teaching optics",
             "program_originals":True,"native_dimensions":[WIDTH,HEIGHT],"spectral_axis_nm":AXIS.tolist(),
             "default_window":[0,5,WIDTH,29],"calibration_flat_known":.32,"captures":self.frames}
        out=BytesIO()
        with ZipFile(out,"w") as archived:
            write_member(archived,"manifest.json",canonical(raw))
            for key,blob in self.originals.items():
                write_member(archived,key,blob)
        return out.getvalue()


def detector_recipe():
    return {"dark_model":"exposure fit","minimum_flats_covering":2}


def optical_marks():
    rows=[]
    for group,numbers in (("fit",(342.5,455.,575.,755.,887.5)),("held",(510.,670.,820.))):
        for certified in numbers:
            center=round((certified-AXIS[0])/2.5)
            rows.append({"source":f"lamp-{group}","use":group,"wavelength_nm":certified,
                         "window":[center-6,5,center+7,29]})
    return {"line_marks":rows,"dispersion_degree":1,"maximum_held_error_nm":.6,"minimum_line_row_support":.72}


def order_setups():
    options=[]
    for tag,_,_ in ORDERS:
        name=tag.lower()
        use=tag in ("Clear","Longpass")
        options.append({"id":name,"recorded_filter":tag,"release_band_nm":[582.,625.],
                        "emission_standard":{"source":f"{name}-direct","physical_band_nm":MIX_BAND,"reference_intensity":.83},
                        "order_standard":{"source":f"{name}-order","physical_band_nm":[MIX_BAND[0]/2,MIX_BAND[1]/2],
                                          "order":2,"reference_intensity":.63},
                        **({"fit":[f"{name}-layer-1"]} if use else {}),"held":[f"{name}-layer-2"]})
    return options


def recipe_library():
    pumps=(365,405,455)
    row_ids=[f"paper-fit-{nm}" for nm in pumps]
    certified=detector_recipe()
    band=BAND
    ref=[]
    for name in ("mint","amber"):
        ref.append({"label":name.title()+" reference","calibrated_source_strength":1.,
                    "exposures":[f"{name}-reference-{nm}" for nm in pumps]})
    quotes=[
        {"source":f"{path}-dye","transmission":[f"{path}-occupied",f"{path}-empty"],
         "path_label":path,"use":"held" if path=="reverse" else "fit"}
        for path in ("front","through","reverse")
    ]
    tools={
        "native":{"capture":"fiber-window-hold","x":86,"y":16,"radius":4},
        "detector":{"capture":"paper-fit-405","calibration":certified},
        "dispersion":{"dispersion":optical_marks(),"calibration":certified,"slit_audit":{}},
        "spectrum":{"exposures":["paper-fit-405","paper-held-405"],"band_nm":band,"calibration":certified,
                    "peak_analysis":{"peaks_nm":[[510,551],[588,638]],"measure_local_continuum":False}},
        "matrix":{"exposures":[*row_ids,"paper-repeat-365"],"band_nm":band,"at_cell_nm":[405.,527.],"calibration":certified,
                  "repeat_weighting":"recorded monitor exposure","repeat_audit":{"verification_band_nm":band}},
        "pump":{"capture":"paper-fit-405","blank":"clear-holder-405","band_nm":band,"calibration":certified},
        "orders":{"band_nm":MIX_BAND,"setups":order_setups(),"calibration":certified,"shape_analysis":{}},
        "transport":{"band_nm":[589.,647.],"donor_band_nm":band,"path_observations":quotes,
                     "fit_absolute_tolerance":.002,"calibration":certified},
        "mixture":{"band_nm":[486,654],"exposures":row_ids,"held":[f"paper-held-{nm}" for nm in pumps],
                   "references":ref,"calibration":certified,"absolute_source_pattern_tolerance":.001},
        "visit":{"initial":{"capture":"paper-fit-405"},"repeat":{"capture":"paper-held-405"},"bands_nm":[band,[585.,633.]],
                 "calibration":certified,"review_label":"Paper tile return verification",
                 "display_axis":{"edges_nm":list(range(494,661,4))}},
    }
    return tools


class DemoLibrary:
    def catalog(self):
        return [{"id":"paper-and-cassettes","label":"Paper fluorescence and optical cassettes",
                 "notes":"Program-generated 16-bit camera originals and separate coverage. Contains recorded examples for every operation."}]

    @lru_cache(maxsize=1)
    def read(self,key):
        if key!="paper-and-cassettes":
            from ..contracts import Error
            raise Error("The optical training original is not available.",status=404)
        sample=LabSample("Paper fluorescence and optical cassettes",31173)
        sample.calibration()
        sample.mixtures()
        sample.interference()
        sample.path_views()
        return {"original":sample.bundle(),"archive_name":"paper-fluorescence-native.zip",
                "notes":"Synthetic optical training acquisition.","settings":recipe_library()}
