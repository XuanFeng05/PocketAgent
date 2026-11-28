"""Extract only displayed line coordinates from the supplied 1212x2616 image. Requires Pillow."""
import sys
from PIL import Image
import numpy as np

def main(source,destination):
    im=np.asarray(Image.open(source).convert("RGB"),dtype=int)
    if im.shape!=(2616,1212,3):raise ValueError("The screenshot geometry differs")
    red,green,blue=im.transpose(2,0,1);ys=np.arange(342,608);rows=[]
    for i in range(242):
        x=round(40+1131*i/241)
        r=(red[ys,x]>140)&(red[ys,x]>green[ys,x]+65)&(red[ys,x]>blue[ys,x]+65)
        b=(blue[ys,x]>130)&(blue[ys,x]>red[ys,x]+30)&(green[ys,x]>red[ys,x]+15)
        if 571<=x<=978:b[ys<422]=False
        rows.append([x,np.median(ys[r]) if r.any() else np.nan,np.median(ys[b]) if b.any() else np.nan])
    np.savetxt(destination,np.asarray(rows),delimiter=",",header="x,red_y,blue_y",comments="")

if __name__=="__main__":main(*sys.argv[1:])
