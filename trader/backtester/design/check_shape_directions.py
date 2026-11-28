"""Read-only browser check of the five geometry design proposals."""
import asyncio
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_editor_browser import CDP, EDGE, websocket_connect


async def main():
    folder = Path(__file__).resolve().parent
    output = folder/'previews'
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        process = subprocess.Popen([str(EDGE), '--headless=new', '--disable-gpu', '--no-first-run', '--disable-site-isolation-trials',
            '--no-default-browser-check', '--disable-extensions', '--remote-debugging-port=19227',
            '--user-data-dir='+profile, 'about:blank'], creationflags=subprocess.CREATE_NO_WINDOW,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    pages = json.load(urllib.request.urlopen('http://127.0.0.1:19227/json', timeout=1))
                    page = next(p for p in pages if p['type'] == 'page')
                    break
                except (OSError, StopIteration):
                    await asyncio.sleep(.1)
            cdp = CDP(await websocket_connect(page['webSocketDebuggerUrl']))
            await cdp.call('Page.enable')
            await cdp.call('Emulation.setDeviceMetricsOverride', width=1280, height=1350, deviceScaleFactor=1, mobile=False)
            await cdp.call('Page.navigate', url=(folder/'shape-directions-preview.html').as_uri())
            await asyncio.sleep(1)
            child = None
            for _ in range(100):
                tree = await cdp.call('Page.getFrameTree')
                children = tree['frameTree'].get('childFrames', [])
                if children:
                    child = children[0]['frame']['id']
                    break
                await asyncio.sleep(.1)
            world = await cdp.call('Page.createIsolatedWorld', frameId=child, worldName='design-review')
            async def evaluate(expression):
                result = await cdp.call('Runtime.evaluate', expression=expression, contextId=world['executionContextId'], returnByValue=True, awaitPromise=True)
                if result.get('exceptionDetails'):
                    raise AssertionError(result['exceptionDetails'])
                return result.get('result', {}).get('value')
            for _ in range(100):
                if await evaluate('document.querySelectorAll(".bt-product .bt-code").length===5'):
                    break
                await asyncio.sleep(.1)
            assert await evaluate('document.querySelectorAll(".bt-product .bt-code").length===5')
            for index, name in enumerate(['crisp', 'floating', 'inset', 'open', 'dock']):
                await evaluate(f'Array.from(document.querySelectorAll("#backtest-shape-directions>section")).forEach((s,i)=>s.hidden=i!=={index})')
                for theme in ['light', 'oled']:
                    await evaluate(f'(()=>{{const p=document.querySelectorAll(".bt-product")[{index}],s=p.querySelector(".bt-theme");s.value="{theme}";s.dispatchEvent(new Event("change",{{bubbles:true}}));}})()')
                    await asyncio.sleep(.2)
                    assert await evaluate(f'document.querySelectorAll(".bt-product")[{index}].dataset.theme==="{theme}"')
                    assert await evaluate(f'document.querySelectorAll(".bt-product")[{index}].querySelectorAll(".bt-chart svg").length===3')
                    assert await evaluate('document.documentElement.scrollWidth<=innerWidth')
                    image = await cdp.call('Page.captureScreenshot', format='png', captureBeyondViewport=False)
                    (output/f'shape-{name}-{theme}.png').write_bytes(base64.b64decode(image['data']))
                for topic in [1, 2, 0]:
                    await evaluate(f'document.querySelectorAll(".bt-product")[{index}].querySelector("[data-view=\\"{topic}\\"]").click()')
                    await asyncio.sleep(.1)
                    assert await evaluate(f'document.querySelectorAll(".bt-product")[{index}].querySelector(".bt-main").textContent.length>100')
            await cdp.call('Emulation.setDeviceMetricsOverride', width=375, height=1400, deviceScaleFactor=1, mobile=False)
            await asyncio.sleep(.2)
            assert await evaluate('document.documentElement.scrollWidth<=innerWidth')
            print('Five shape variants: light / OLED, all three topics, responsive charts and narrow-width overflow passed')
        finally:
            process.terminate()
            process.wait(timeout=10)


if __name__ == '__main__':
    asyncio.run(main())
