"""Inspect the proposed header only; never launch the backtest application."""
import asyncio
import base64
import json
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request

from tornado.websocket import websocket_connect
from check_editor_browser import CDP, EDGE, ROOT


async def check():
    folder = ROOT/'runtime/backtester/browser-check'
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder, ignore_cleanup_errors=True) as temporary:
        page = Path(temporary)/'preview.html'
        fragment = Path(__file__).with_name('design').joinpath('pinned-backtest-header.html').read_text(encoding='utf-8')
        assert not any(tag in fragment.lower() for tag in ('<!doctype', '<html', '<body'))
        page.write_text('<!doctype html><html><meta charset="utf-8"><body style="margin:0">'+fragment+'</body></html>', encoding='utf-8')
        browser = subprocess.Popen([str(EDGE), '--headless=new', '--disable-gpu', '--no-first-run',
            '--no-default-browser-check', '--disable-extensions', '--disable-background-networking',
            '--remote-debugging-port=19226', '--window-size=1024,1100',
            '--user-data-dir='+str(Path(temporary)/'profile'), 'about:blank'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        cdp = None
        try:
            for _ in range(100):
                try:
                    with urllib.request.urlopen('http://127.0.0.1:19226/json', timeout=1) as response:
                        target = next(item for item in json.load(response) if item['type'] == 'page')
                    break
                except (OSError, StopIteration):
                    await asyncio.sleep(.1)
            cdp = CDP(await websocket_connect(target['webSocketDebuggerUrl']))
            await cdp.call('Page.navigate', url=page.as_uri())
            await cdp.call('Emulation.setDeviceMetricsOverride', width=1024, height=1000, deviceScaleFactor=1, mobile=False)
            await cdp.wait_for('document.querySelectorAll("[data-run]").length===5')
            assert await cdp.evaluate('!document.querySelector("aside") && document.querySelector(".pb-appbar .pb-nav") !== null')
            assert await cdp.evaluate('(()=>{const b=document.querySelector(".pb-brand").getBoundingClientRect(),n=document.querySelector(".pb-nav").getBoundingClientRect();return n.left>b.right && Math.abs((n.top+n.bottom)/2-(b.top+b.bottom)/2)<3})()')
            assert await cdp.evaluate('new Set(Array.from(document.querySelectorAll("[data-run]")).map(button=>button.offsetTop)).size') == 1
            assert await cdp.evaluate('document.querySelector(".pb-dock").getBoundingClientRect().height') <= 150
            assert await cdp.evaluate('document.documentElement.scrollWidth<=innerWidth')
            for theme in ['light', 'dark']:
                await cdp.evaluate('(()=>{const s=document.querySelector("[data-pb-theme]");s.value='+json.dumps(theme)+';s.dispatchEvent(new Event("change"))})()')
                result = await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=True)
                (folder/f'pinned-header-{theme}.png').write_bytes(base64.b64decode(result['data']))
                await cdp.click('[data-pb-settings-toggle]')
                assert await cdp.evaluate('!document.querySelector(".pb-settings").hidden')
                assert await cdp.evaluate('document.querySelectorAll(".pb-settings input").length') == 2
                assert await cdp.evaluate('(()=>{const r=document.querySelector(".pb-settings").getBoundingClientRect();return r.left>=0 && r.right<=innerWidth})()')
                result = await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=True)
                (folder/f'pinned-settings-{theme}.png').write_bytes(base64.b64decode(result['data']))
                await cdp.click('[data-pb-settings-action=reload]')
                assert await cdp.evaluate('document.querySelector("[data-pb-settings-note]").textContent.includes("指定")')
                await cdp.call('Input.dispatchKeyEvent', type='keyDown', key='Escape', code='Escape', windowsVirtualKeyCode=27)
                await cdp.call('Input.dispatchKeyEvent', type='keyUp', key='Escape', code='Escape', windowsVirtualKeyCode=27)
                assert await cdp.evaluate('document.querySelector(".pb-settings").hidden')
            await cdp.evaluate('(()=>{const s=document.querySelector("[data-pb-count]");s.value="10";s.dispatchEvent(new Event("change"))})()')
            assert await cdp.evaluate('new Set(Array.from(document.querySelectorAll("[data-run]")).map(button=>button.offsetTop)).size') == 2
            assert await cdp.evaluate('document.querySelector(".pb-dock").getBoundingClientRect().height') <= 210
            print('Compact dock height (10 records):',await cdp.evaluate('document.querySelector(".pb-dock").getBoundingClientRect().height'))
            await cdp.click('[data-run="3"]')
            assert await cdp.evaluate('document.querySelector("[data-pb-metric=profit]").textContent') == '431,300'
            before = await cdp.evaluate('document.querySelector(".pb-dock").getBoundingClientRect().top')
            await cdp.evaluate('document.querySelector(".pb-scroll").scrollTop=250')
            assert await cdp.evaluate('document.querySelector(".pb-dock").getBoundingClientRect().top') == before
            await cdp.click('[data-pb-topic=trades]')
            assert await cdp.evaluate('document.querySelector("[data-run=\\"3\\"]").getAttribute("aria-pressed")') == 'true'
            assert await cdp.evaluate('document.querySelector(".pb-dock").getBoundingClientRect().top') == before
            await cdp.evaluate('(()=>{const s=document.querySelector("[data-pb-count]");s.value="20";s.dispatchEvent(new Event("change"))})()')
            assert await cdp.evaluate('new Set(Array.from(document.querySelectorAll("[data-run]")).map(button=>button.offsetTop)).size') == 4
            await cdp.call('Emulation.setDeviceMetricsOverride', width=360, height=1000, deviceScaleFactor=1, mobile=False)
            assert await cdp.evaluate('document.documentElement.scrollWidth<=innerWidth')
            await cdp.click('[data-pb-settings-toggle]')
            assert await cdp.evaluate('(()=>{const r=document.querySelector(".pb-settings").getBoundingClientRect();return r.left>=0 && r.right<=innerWidth})()')
            print('Pinned design: five per row; 10 / 20 count layouts; scroll and topic selection preserved; light / OLED; mobile width passed')
        finally:
            if cdp:
                await cdp.call('Browser.close')
            if browser.poll() is None:
                browser.terminate()
            browser.wait(timeout=10)


if __name__ == '__main__':
    asyncio.run(check())
