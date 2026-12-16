"""Offline 1080p loop. Requires Chromium, Python Playwright and FFmpeg."""
import argparse
import base64
from pathlib import Path
import json
import shutil
import subprocess

from playwright.sync_api import sync_playwright

parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
parser.add_argument('--settings', type=Path)
parser.add_argument('--background', type=Path)
parser.add_argument('--frames', type=Path)
parser.add_argument('--samples', type=int)
parser.add_argument('--shutter', type=float)
args = parser.parse_args()
if args.output.exists():
    parser.error("Output already exists")
if args.frames:
    args.frames.mkdir(parents=True)
with sync_playwright() as api:
    browser = api.chromium.launch(executable_path=shutil.which('chromium'))
    page = browser.new_page()
    root = Path(__file__).resolve().parent
    page.route('http://luma.test/**', lambda route: route.fulfill(path=root / ('studio.js' if route.request.url.endswith('/studio.js') else 'index.html')))
    page.goto('http://luma.test/')
    if args.background:
        page.set_input_files('#file', args.background)
        page.wait_for_selector('#clear', timeout=10000)
    state = json.loads(args.settings.read_text()) if args.settings else page.evaluate('settings()')
    samples = args.samples if args.samples is not None else state.get('samples', 8)
    angle = args.shutter if args.shutter is not None else state.get('shutter', 180)
    if (type(samples) is not int or not 1 <= samples <= 128
            or not isinstance(angle, (float, int)) or not 0 <= angle <= 360):
        parser.error('Use 1–128 samples and a shutter angle of 0–360 degrees')
    page.evaluate("""([state,samples,angle])=>{
        const canvas=document.createElement('canvas')
        canvas.width=1920;canvas.height=1080
        const expose=createExposure(canvas)
        window.sample=i=>{
            expose(i,state,photo,samples,angle)
            return canvas.toDataURL().split(',')[1]
        }
    }""", [state,samples,angle])
    command = ['ffmpeg','-n','-loglevel','error','-f','image2pipe','-framerate','30',
               '-vcodec','png','-i','-','-c:v','libx264','-threads','4','-crf','15',
               '-pix_fmt','yuv420p','-movflags','+faststart',str(args.output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for i in range(120):
            data = base64.b64decode(page.evaluate('sample', i))
            if i == 0:
                first = data
            if args.frames:
                (args.frames / f'{i:04}.png').write_bytes(data)
            proc.stdin.write(data)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Encoding failed")
    if first != base64.b64decode(page.evaluate('sample', 120)):
        raise RuntimeError("Loop boundary mismatch")
    browser.close()
