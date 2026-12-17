"""Matched, twofold crops of encoded comparison shots for visual review."""
import argparse
from pathlib import Path

import cv2 as cv
from PIL import Image, ImageDraw, ImageFont


# shot, frame, x, y, aperture, caption
CROPS=[
    (1,6,500,196,'円形','後ボケの同心円'),
    (2,140,412,208,'六角形','後ボケの輪郭'),
    (3,140,132,150,'九角形','前ボケの色づき'),
]


def read_crop(path,frame,x,y):
    video=cv.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError(f'Cannot open {path}')
        for _ in range(frame+1):
            ok,image=video.read()
            if not ok or image.shape!=(540,960,3):
                raise ValueError(f'Expected 960x540 and frame {frame} in {path}')
        crop=Image.fromarray(cv.cvtColor(image[y:y+156,x:x+330],cv.COLOR_BGR2RGB))
        return crop.resize((660,312),Image.Resampling.LANCZOS)
    finally:
        video.release()


def review(folder,output,fonts):
    cv.setNumThreads(1)
    canvas=Image.new('RGB',(1664,1260),'#0d1015')
    draw=ImageDraw.Draw(canvas)
    ivory,gold,dim='#f2f1eb','#f2be79','#a6b3bf'

    def label(x,y,text,size,color,bold=False):
        path=fonts/('NotoSansCJK-Bold.ttc' if bold else 'NotoSansCJK-Regular.ttc')
        draw.text((x,y),text,font=ImageFont.truetype(str(path),size,index=0),anchor='lm',fill=color)

    label(46,50,'LUMA   /   BOKEH     02',21,gold,True)
    label(46,112,'夜景の玉ボケ',38,ivory,True)
    label(282,184,'収差なし',24,ivory,True)
    label(958,184,'収差あり',24,ivory,True)
    for shot,frame,x,y,stop,caption in CROPS:
        top=218+(shot-1)*328
        label(46,top+96,f'0{shot}   /   F{frame:03d}',19,gold,True)
        label(46,top+148,stop,26,ivory,True)
        label(46,top+192,caption,20,dim)
        for i,mode in enumerate(('ideal','detail')):
            canvas.paste(read_crop(folder/f'{mode}{shot}.mp4',frame,x,y),(282+676*i,top))
    label(46,1219,'同じフレームの同じ領域を 2 倍に拡大    /    35 mm    /    絞り・口径食・露出は左右共通',18,dim)
    canvas.save(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--fonts',type=Path,default=Path('/usr/share/fonts/opentype/noto'))
    review(**vars(parser.parse_args()))
