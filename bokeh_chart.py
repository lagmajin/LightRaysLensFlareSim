"""Equal-flux point-source study. Pillow and Japanese fonts are optional for the renderer."""
from pathlib import Path
import argparse

import cv2 as cv
import numpy as np

from pupil_rays import Prescription,pupil


CASES=[
    ('理想レンズ','IDEAL',Prescription()),
    ('球面収差 ＋','S  +1200 µm',Prescription(1200)),
    ('球面収差 −','S  −1200 µm',Prescription(-1200)),
    ('軸上色収差','A  +260 µm',Prescription(axial=260)),
    ('同心円のうねり','0.42 µm  /  5',Prescription(ripple=.42,rings=5)),
    ('複合','S +620   A +135',Prescription(620,135,.24,5)),
]


def spot(points,model,defocus,fstop=1.2):
    """Project a centred point. Keep the same integrated flux for each sample set."""
    size,scale=384,4
    planes=[]
    for c in range(3):
        offset=(defocus+model.error(points,fstop,c))*scale
        xy=points.T*offset+size/2-.5
        x,y=np.floor(xy).astype(int)
        if min(x.min(),y.min())<0 or max(x.max(),y.max())>=size-1:
            raise ValueError('Point spread exceeds chart area')
        fx,fy=xy[0]-x,xy[1]-y
        img=np.zeros(size*size)
        for i,wx in enumerate((1-fx,fx)):
            for j,wy in enumerate((1-fy,fy)):
                img+=np.bincount((y+j)*size+x+i,weights=wx*wy,minlength=size*size)
        img=img.reshape(size,size)
        planes.append(img.astype('f')*(scale**2/len(points)))
    return cv.GaussianBlur(cv.merge(planes),(0,0),.72*scale)


def chart(output,fonts):
    from PIL import Image, ImageDraw, ImageFont
    cv.setNumThreads(1)
    points=pupil(524288)
    canvas=Image.new('RGB',(1664,794),(13,16,21))
    draw=ImageDraw.Draw(canvas)
    def label(x,y,text,size,color,bold=False,anchor='lm'):
        path=fonts/('NotoSansCJK-Bold.ttc' if bold else 'NotoSansCJK-Regular.ttc')
        font=ImageFont.truetype(str(path),size,index=0)
        draw.text((x,y),text,font=font,anchor=anchor,fill=color)
    ivory='#f2f1eb'
    dim='#a6b3bf'
    gold='#f2be79'
    label(46,51,'LUMA   /   BOKEH     01',21,gold,True)
    label(46,108,'前ボケと後ボケの光量分布',38,ivory,True)
    label(1616,108,'35 mm    ·    F1.2    /    円形絞り    /    同一光量の白色点光源',20,dim,anchor='rm')
    for y in (160,489,729):
        draw.line((46,y,1618,y),fill='#343942',width=2)
    for j,(title,value,model) in enumerate(CASES):
        x=312+235*j
        label(x,200,title,23,ivory,True,'mm')
        label(x,235,value,17,dim,anchor='mm')
        for k,defocus in enumerate((-30,30)):
            y=376+232*k
            light=spot(points,model,defocus)*1550
            code=(light/(1+light))**(1/2.2)
            base=np.array([13,16,21])
            tile=np.uint8(np.rint(base+(255-base)*code))
            canvas.paste(Image.fromarray(tile).resize((222,222),Image.Resampling.LANCZOS),(x-111,y-111))
    for y,caption,number in [(376,'前ボケ','−30 px'),(608,'後ボケ','+30 px')]:
        label(46,y-18,caption,24,gold,True)
        label(46,y+19,number,20,dim)
    label(46,760,'S   球面収差（F1 基準）      A   緑と赤の焦点差      /      数値は仮想レンズの設定値',18,dim)
    canvas.save(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--fonts',type=Path,default=Path('/usr/share/fonts/opentype/noto'))
    args=parser.parse_args()
    chart(**vars(args))
