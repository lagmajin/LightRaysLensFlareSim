"""Run with python -m unittest test_exposure."""
from pathlib import Path
import shutil
import unittest

from playwright.sync_api import sync_playwright


class ExposureTest(unittest.TestCase):
    def test_shutter(self):
        with sync_playwright() as api:
            browser = api.chromium.launch(executable_path=shutil.which('chromium'))
            page = browser.new_page()
            root = Path(__file__).resolve().parent
            page.route('http://luma.test/', lambda r: r.fulfill(path=root / 'index.html'))
            page.route('http://luma.test/studio.js', lambda r: r.fulfill(path=root / 'studio.js'))
            page.goto('http://luma.test/')
            page.wait_for_function("document.querySelector('#time').textContent.length>0")
            page.evaluate("""()=>{
                const canvas=document.createElement('canvas')
                canvas.width=480
                canvas.height=270
                const expose=createExposure(canvas)
                window.sample=(frame,n,angle)=>{
                    expose(frame,settings(),null,n,angle)
                    return canvas.toDataURL()
                }
            }""")
            raw = page.evaluate('sample(0,1,180)')
            self.assertTrue(raw == page.evaluate('sample(0,8,0)'))
            blurred = page.evaluate('sample(0,8,180)')
            self.assertTrue(blurred != raw)
            self.assertTrue(blurred != page.evaluate('sample(1,8,180)'))
            self.assertTrue(blurred == page.evaluate('sample(120,8,180)'))
            page.select_option('#angle', '90')
            page.select_option('#samples', '4')
            page.click('#expose')
            self.assertIn('90° / 4', page.inner_text('#mode'))
            self.assertEqual(page.evaluate('settings().shutter'), 90)
            self.assertEqual(page.evaluate('settings().samples'), 4)
            page.locator('#f12').fill('80')
            dust = page.evaluate('sample(0,1,180)')
            self.assertTrue(dust != raw)
            page.locator('#f13').fill('95')
            both = page.evaluate('sample(0,1,180)')
            self.assertTrue(both != dust)
            self.assertTrue(both == page.evaluate('sample(120,1,180)'))
            self.assertEqual(page.evaluate('settings().values.slice(12,14)'),[80,95])
            page.click('#reset')
            self.assertTrue(raw == page.evaluate('sample(0,1,180)'))
            for j in range(14,19):
                slider = page.locator(f'#f{j}')
                slider.fill('100')
                current = page.evaluate('sample(0,1,180)')
                self.assertTrue(current != raw)
                self.assertTrue(current == page.evaluate('sample(120,1,180)'))
                slider.fill('0')
            browser.close()
