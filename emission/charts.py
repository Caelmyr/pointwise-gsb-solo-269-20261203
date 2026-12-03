"""Render calibrated figures with native wavelength scales and explicit missing support."""

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .contracts import Error


PAPER="#151d22"
GRID="#304149"
AXIS="#789299"
TEXT="#e6ece7"
SECONDARY="#a7bab9"
WARM="#f0c17b"
COOL="#7bcbb5"
VIOLET="#b5a8ff"
SKY="#85bfff"
PEACH="#ffa18e"
PEN=(COOL,WARM,VIOLET,SKY,PEACH)


@lru_cache(maxsize=24)
def font(size):
    available=(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
    )
    for candidate in available:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate,size)
    return ImageFont.load_default(size=size)


@dataclass(frozen=True)
class Canvas:
    picture: Image.Image
    area: tuple
    draw: ImageDraw.ImageDraw
    width: int
    height: int

    @classmethod
    def sized(cls,width,height):
        art=Image.new("RGB",(width,height),PAPER)
        draw=ImageDraw.Draw(art)
        return cls(art,(80,90,width-35,height-82),draw,width,height)

    def label(self,pos,label, *, size=15, color=TEXT,anchor=None):
        self.draw.text(pos,str(label),font=font(size),fill=color,anchor=anchor)

    def render(self):
        result=BytesIO()
        self.picture.save(result,format="PNG")
        return result.getvalue()


def _endpoints(values,default=(0.,1.)):
    finite=np.asarray(values)
    finite=finite[np.isfinite(finite)]
    if not finite.size:
        return default
    lo=float(finite.min())
    hi=float(finite.max())
    if hi-lo<1e-12:
        margin=max(.05,abs(lo)*.05)
        return lo-margin,hi+margin
    gap=(hi-lo)*.035
    return lo-gap,hi+gap


def _tick_values(low,high,target=5):
    linear=(high-low)/target
    decade=10**np.floor(np.log10(linear))
    count=linear/decade
    steps=np.array([1.,2.,2.5,5.,10.])
    use=steps[np.abs(np.log(steps)-np.log(count)).argmin()]*decade
    first=np.ceil(low/use)*use
    cap=min(18,1+int(np.floor((high-first)/use+1e-9)))
    return first+np.arange(cap)*use


def tick_str(value,step):
    if abs(value)<max(abs(step)*1e-6,1e-14):
        value=0.
    if abs(value)>=1e4 or 0<abs(value)<1e-4:
        return f"{value:.2g}"
    decade=max(0,-int(np.floor(np.log10(max(step,1e-14)))))
    return f"{value:.{min(6,decade+1)}f}".rstrip("0").rstrip(".") if decade else f"{value:.0f}"


def _header(canvas,label,description):
    canvas.label((24,18),label.replace("–","-"),size=23)
    canvas.label((25,49),description,size=13,color=SECONDARY)


def _axes(canvas,x_bounds,y_bounds,x_label,y_label,recorded_y=None):
    x0,y0,x1,y1=canvas.area
    xl,xh=x_bounds
    yl,yh=y_bounds
    abscissa=lambda value: x0+(value-xl)/(xh-xl)*(x1-x0)
    ordinate=lambda value: y1-(value-yl)/(yh-yl)*(y1-y0)
    scale_x=_tick_values(xl,xh)
    scale_y=_tick_values(yl,yh) if recorded_y is None else recorded_y
    step_x=abs(scale_x[1]-scale_x[0]) if len(scale_x)>1 else xh-xl
    step_y=abs(scale_y[1]-scale_y[0]) if len(scale_y)>1 else yh-yl
    for tick in scale_x:
        pos=abscissa(tick)
        canvas.draw.line((pos,y0,pos,y1),fill=GRID)
        canvas.label((pos,y1+21),tick_str(tick,step_x),size=13,color=SECONDARY,anchor="mm")
    for tick in scale_y:
        pos=ordinate(tick)
        canvas.draw.line((x0,pos,x1,pos),fill=GRID)
        canvas.label((x0-10,pos),tick_str(tick,step_y),size=13,color=SECONDARY,anchor="rm")
    canvas.draw.rectangle(canvas.area,outline=AXIS)
    canvas.label(((x0+x1)/2,y1+50),x_label,color=SECONDARY,size=13,anchor="mm")
    canvas.label((x0,y0-5),y_label,color=SECONDARY,size=12,anchor="ld")
    return abscissa,ordinate


def _separate(validity):
    mask=np.r_[False,validity,False]
    start=np.flatnonzero(~mask[:-1]&mask[1:])
    end=np.flatnonzero(mask[:-1]&~mask[1:])
    return zip(start,end)


def _sample_data(x,y,low,high,maximum):
    good=np.isfinite(x)&np.isfinite(y)&(x>=low)&(x<=high)
    segmented=[]
    for first,last in _separate(good):
        use=np.arange(first,last)
        if len(use)>maximum:
            stride=max(1,len(use)//maximum)
            use=np.unique(np.r_[use[::stride],use[-1]])
        segmented.append(use)
    return segmented


def _draw_curve(canvas,project,series,color,bounds):
    name,x,y=series
    lo,hi=bounds
    px,py=project
    for selected in _sample_data(x,y,lo,hi,2*canvas.width):
        if len(selected)==1:
            at_x,at_y=px(x[selected[0]]),py(y[selected[0]])
            canvas.draw.ellipse((at_x-3,at_y-3,at_x+3,at_y+3),fill=color)
            continue
        points=list(zip(px(x[selected]),py(y[selected])))
        canvas.draw.line(points,fill=color,width=2,joint="curve")
    return name


def _list_legend(canvas,names):
    cursor=25
    y=canvas.height-12
    for i,label in enumerate(names):
        color=PEN[i%len(PEN)]
        extend=font(13).getlength(label)
        if cursor+extend+23>canvas.width-10:
            break
        canvas.draw.line((cursor,y,cursor+14,y),fill=color,width=2)
        canvas.label((cursor+20,y),label,size=13,anchor="lm")
        cursor+=extend+42


def _line_table(output):
    values=output.arrays
    key=output.method.key
    if key=="spectrum":
        traces=[]
        for i in range(1,4):
            prefix=f"trace_{i}_"
            if prefix+"radiance" in values:
                name=output.summary["spectra"][i-1]["source"]["id"]
                traces.append((name,values[prefix+"physical_wavelength_nm"],values[prefix+"radiance"]))
        return traces,("Emission wavelength (nm)","Measured radiance")
    if key=="dispersion":
        axis=values["wavelength_nm"]
        truth=values["calibrated_columns"]
        columns=np.arange(axis.size)
        return [("qualified native axis",columns,np.where(truth,axis,np.nan)),
                ("outside qualified wavelength fit",columns,np.where(truth,np.nan,axis))],("Native detector column","Apparent wavelength (nm)")
    if key=="pump":
        wave=values["emission_nm"]
        return [("sample",wave,values["sample_native"]),("empty holder",wave,values["holder_blank"]),
                ("qualified nonelastic",wave,values["qualified_nonelastic_radiance"])],("Emission wavelength (nm)","Measured radiance")
    if key=="transport" and "measured_transmission" in values:
        axis=values["wavelength_nm"]
        return [("measured transmission",axis,values["measured_transmission"])],("Wavelength (nm)","Fraction transmitted")
    if key=="visit":
        return [("initial",values["initial_emission_nm"],values["initial_radiance"]),
                ("independent repeat",values["repeat_emission_nm"],values["repeat_radiance"])],("Emission wavelength (nm)","Measured radiance")
    primary={
        "orders":("measured_overlap_radiance","predicted_overlap_radiance"),
        "transport":("fit_observed_radiance","fit_predicted_radiance"),
    }
    if key=="slit_readout":
        weights=values["signed_weight_values"]
        rows=values["weight_native_rows"]
        index=np.arange(1,len(weights)+1)
        return [("signed sheet weights by native cell",index,weights),
                ("weight native rows",index,rows)],("Weighted native cell order","Signed weight / native row")
    if key in primary:
        one,two=(values[name] for name in primary[key])
        index=np.arange(1,len(one)+1)
        return [("observed wavelength-band reading",index,one),("modeled response",index,two)],("Native acquisition order in fit","Band radiance")
    return [],("Native measurement","Radiance")


def _line_chart(output,width,height,x_limits=None):
    series,(x_name,y_name)=_line_table(output)
    canvas=Canvas.sized(width,height)
    _header(canvas,output.method.title,"Qualified measurements use original independent support.")
    if not series:
        canvas.label((width/2,height/2),"No line plot for this measurement.",anchor="mm")
        return canvas.render()
    plot_x=np.concatenate([np.asarray(p[1],dtype=float) for p in series])
    x_bounds=_endpoints(plot_x) if x_limits is None else x_limits
    use=[np.asarray(y)[(x>=x_bounds[0])&(x<=x_bounds[1])] for _,x,y in series]
    y_bounds=_endpoints(np.concatenate(use))
    axes=_axes(canvas,x_bounds,y_bounds,x_name,y_name)
    labels=[]
    for i,curve in enumerate(series):
        label=_draw_curve(canvas,axes,curve,PEN[i%len(PEN)],x_bounds)
        labels.append(label)
    _list_legend(canvas,labels)
    return canvas.render()


def _thermal(values,valid):
    points=values[valid]
    if not len(points):
        return np.zeros([*values.shape,3],dtype=np.uint8),0.,1.
    low=float(np.quantile(points,.04))
    high=float(np.quantile(points,.98))
    if high-low<1e-8:
        high=low+1e-6
    normalized=np.clip(np.where(valid,values-low,0.)/(high-low),0.,1.)
    cuts=np.array([0,.25,.54,.78,1.])
    colors=np.array([[26,54,67],[40,97,104],[92,150,130],[213,183,115],[247,232,180]])
    pixels=np.stack([np.interp(normalized,cuts,colors[:,idx]) for idx in range(3)],axis=-1)
    row,col=np.indices(valid.shape)
    pixels[~valid&((row+col)%2==0)]=[42,36,58]
    pixels[~valid&((row+col)%2==1)]=[54,48,70]
    return np.rint(pixels).astype(np.uint8),low,high


def _physical_edges(centers, nominal):
    if len(centers)==1:
        return np.array([centers[0]-nominal/2,centers[0]+nominal/2])
    cuts=(centers[1:]+centers[:-1])/2
    return np.r_[centers[0]-(cuts[0]-centers[0]),cuts,centers[-1]+(centers[-1]-cuts[-1])]


def _matrix_elements(output):
    arrays=output.arrays
    if output.method.key=="matrix":
        x=arrays["emission_nm"]
        y=arrays["excitation_nm"]
        edges=arrays["emission_native_edges_nm"]
        return x,y,edges,arrays["intensity"],arrays["valid"],("Emission wavelength (nm)","Excitation (nm)")
    if output.method.key=="mixture":
        x=arrays["first_order_wavelength_nm"]
        y=arrays["actual_excitation_nm"]
        native=arrays["signed_prediction_residual"]
        enough=arrays["qualified_source_mix_cells"]
        return x,y,_physical_edges(x,1.),native,enough,("Emission wavelength (nm)","Excitation (nm)")
    if output.method.key=="detector":
        if "radiance" in arrays:
            code,mark="radiance","valid"
        elif "last_held_error" in arrays:
            code,mark="last_held_error","supported_fit"
        elif "flat_qualified" in arrays:
            code,mark="flat_median_residual_adc","flat_observed_native_sites"
        else:
            code,mark="dark_median_residual_adc","dark_observed_native_sites"
        values=arrays[code]
        h,w=values.shape
        x=np.arange(w)
        y=np.arange(h)
        return x,y,_physical_edges(x,1),values,arrays[mark]&np.isfinite(values),("Detector column (px)","Detector row (px)")
    if output.method.key=="native":
        raw=arrays["original_native_adc"]
        records=arrays["original_measured_support"]
        h,w=raw.shape
        x=np.arange(w)
        y=np.arange(h)
        return x,y,_physical_edges(x,1),raw,records,("Detector column (px)","Detector row (px)")
    raise Error("This operation does not have a native grid plot.",status=404)


def _paint_matrix(canvas,rgb,edges,y_edges):
    h,w=rgb.shape[:2]
    x0,y0,x1,y1=canvas.area
    x_pixels=np.linspace(edges[0],edges[-1],x1-x0+1)
    y_pixels=np.linspace(y_edges[-1],y_edges[0],y1-y0+1)
    map_x=np.clip(np.searchsorted(edges,x_pixels,"right")-1,0,w-1)
    map_y=np.clip(np.searchsorted(y_edges,y_pixels,"right")-1,0,h-1)
    area=Image.fromarray(rgb[map_y[:,None],map_x[None,:]],"RGB")
    canvas.picture.paste(area,(x0,y0))
    canvas.draw.rectangle(canvas.area,outline=AXIS)
    return x0,y0,x1,y1


def _matrix_chart(output,width,height):
    x,y,edges,values,mask,labels=_matrix_elements(output)
    if np.any(np.diff(y)<=0):
        raise Error("An image plot needs one physical row for each excitation. Select a single collection path.")
    canvas=Canvas.sized(width,height)
    _header(canvas,output.method.title,"Hatched cells have no qualified native reading.")
    pix,low,high=_thermal(values,mask)
    y_edges=_physical_edges(y,1.)
    xp=(float(edges[0]),float(edges[-1]))
    yp=(float(y_edges[0]),float(y_edges[-1]))
    rows=y if output.method.key in ("matrix","mixture") and len(y)<=14 else None
    _axes(canvas,xp,yp,*labels,recorded_y=rows)
    _paint_matrix(canvas,pix,edges,y_edges)
    canvas.label((25,height-10),f"Displayed measured range  {low:.5g}  to  {high:.5g}",color=SECONDARY,size=13,anchor="lm")
    return canvas.render()


def chart(output,width=920,height=375,x_span=None):
    if not 340<=width<=1920 or not 250<=height<=1100:
        raise Error("Plots need a width of 340–1920 and height of 250–1100.")
    if output.method.key in ("matrix","mixture","native","detector"):
        if x_span is not None:
            raise Error("Use physical regions in the measurement recipe to crop a native image chart.")
        return _matrix_chart(output,width,height)
    return _line_chart(output,width,height,x_span)
