"""Real browser checks of research controls using generated bars, never account data."""
import asyncio
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request

from tornado.websocket import websocket_connect
from check_editor_browser import CDP, EDGE, ROOT
from research_ui import TOOLS


async def check():
    output = ROOT/'runtime/backtester/research-check'
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='research-check-', ignore_cleanup_errors=True) as directory:
        directory = Path(directory)
        fixture = directory/'research_fixture.py'
        fixture.write_text(f'import sys\nsys.path.insert(0,{str(Path(__file__).resolve().parent)!r})\n'+'''
import numpy as np, pandas as pd, streamlit as st
from views import render_kbars
from ui import inject_theme
st.set_page_config(layout='wide')
appearance=st.radio('Appearance',['light','oled'],horizontal=True)
st.session_state['studio_appearance']=appearance
inject_theme(appearance)
times=pd.date_range('2026-01-01 09:00',periods=1200,freq='min')
x=np.arange(len(times)); close=16000+x*.1+10*np.sin(x/12)
bars=pd.DataFrame({'Time':times,'tTime':times+pd.Timedelta(minutes=1),
    'Open':close-1,'Close':close,'High':close+5,'Low':close-4,
    'Volume':100+x%50,'ATR':10+3*np.sin(x/20),'sma360':close+2*np.cos(x/15),'name':'TX'})
records=pd.DataFrame({'open_Time':times[[5,70,200,400,800]],'close_Time':times[[40,120,300,500,900]],
    'entry_price':close[[5,70,200,400,800]],'exit_price':close[[40,120,300,500,900]],
    'profit':[20,-10,5,-3,14], 'trade_type':['long','short','long','long','short'],'name':'TX'})
data={'created_at':'synthetic','mode':'short','Records':records,'KBars_short':{'1T':bars},'KBars_long':{'1T':bars}}
render_kbars(data,None)
st.session_state['_qa_runs']=st.session_state.get('_qa_runs',0)+1
st.markdown(f'<span data-qa-runs="{st.session_state["_qa_runs"]}" hidden></span>',unsafe_allow_html=True)
''', encoding='utf-8')
        server = subprocess.Popen([sys.executable,'-m','streamlit','run',str(fixture),
            '--server.headless=true','--server.port=18503','--server.address=127.0.0.1','--browser.gatherUsageStats=false'],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        browser = subprocess.Popen([str(EDGE),'--headless=new','--disable-gpu','--no-first-run','--no-default-browser-check',
            '--remote-debugging-port=19227','--user-data-dir='+str(directory/'profile'),'about:blank'],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        cdp = None
        try:
            deadline = time.monotonic()+20
            while time.monotonic() < deadline:
                try:
                    pages=json.load(urllib.request.urlopen('http://127.0.0.1:19227/json',timeout=1))
                    page=next(p for p in pages if p['type']=='page')
                    break
                except (OSError,StopIteration):
                    await asyncio.sleep(.2)
            else:
                raise RuntimeError('Isolated preview browser did not start')
            cdp=CDP(await websocket_connect(page['webSocketDebuggerUrl']))
            await cdp.call('Page.enable')
            await cdp.call('Emulation.setDeviceMetricsOverride',width=1440,height=1200,deviceScaleFactor=1,mobile=False)
            await cdp.call('Page.navigate',url='http://127.0.0.1:18503')
            await cdp.wait_for('!!document.querySelector(".js-plotly-plot")?._fullLayout')
            async def radio(label):
                target='Array.from(document.querySelectorAll("label[data-baseweb=radio]")).find(el=>el.textContent.trim()==='+json.dumps(label)+')'
                await cdp.evaluate(target+'.scrollIntoView({block:"center"})')
                await asyncio.sleep(.3)
                await cdp.click_element(target)
            async def choose(label,value):
                prior=await cdp.evaluate('Number(document.querySelector("[data-qa-runs]").dataset.qaRuns)')
                await cdp.click_element('Array.from(document.querySelectorAll("[data-testid=stSelectbox]")).find(el=>el.querySelector("[data-testid=stWidgetLabel]")?.textContent.trim()==='+json.dumps(label)+').querySelector("[data-baseweb=select]")')
                await cdp.click_element('Array.from(document.querySelectorAll("[role=option]")).find(el=>el.textContent.trim()==='+json.dumps(value)+')')
                await cdp.wait_for('Number(document.querySelector("[data-qa-runs]")?.dataset.qaRuns)>'+str(prior)+' && document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
            async def apply():
                prior=await cdp.evaluate('Number(document.querySelector("[data-qa-runs]").dataset.qaRuns)')
                await cdp.click_element('Array.from(document.querySelectorAll("button")).find(el=>el.textContent.trim()==='+json.dumps('套用區間並分析')+')')
                await cdp.wait_for('Number(document.querySelector("[data-qa-runs]")?.dataset.qaRuns)>'+str(prior))
                await cdp.wait_for('!!document.querySelector(".st-key-research_timeline .js-plotly-plot")?._fullLayout && document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
                assert not await cdp.evaluate('!!document.querySelector("[data-testid=stException]")')
            await radio('欄位研究')
            await cdp.wait_for('document.querySelectorAll(".js-plotly-plot").length===3')
            box='document.querySelector(".st-key-research_plot_1 .js-plotly-plot")'
            assert await cdp.evaluate(box+'.querySelectorAll(".boxlayer path").length>0')
            await radio('ECDF')
            await cdp.wait_for('!!document.querySelector(".st-key-research_plot_2 .js-plotly-plot")?._fullLayout')
            await cdp.evaluate('document.querySelector("[data-testid=stMain]").scrollTop=0')
            image=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
            (output/'ecdf-light.png').write_bytes(base64.b64decode(image['data']))
            await radio('總覽')
            await cdp.wait_for('!!document.querySelector(".st-key-research_plot_0 .js-plotly-plot")?._fullLayout')
            timeline='document.querySelector(".st-key-research_timeline .js-plotly-plot")'
            await cdp.evaluate(timeline+'.scrollIntoView({block:"center"})')
            rect=await cdp.evaluate('(()=>{const p='+timeline+',r=p.getBoundingClientRect(),l=p._fullLayout;return {x:r.x+l.xaxis._offset,y:r.y+l.yaxis._offset+30,width:l.xaxis._length}})()')
            await cdp.call('Input.dispatchMouseEvent',type='mousePressed',button='left',buttons=1,clickCount=1,x=rect['x']+rect['width']*.25,y=rect['y'])
            for step in range(1,6):
                await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',buttons=1,x=rect['x']+rect['width']*(.25+step*.06),y=rect['y']+30)
            await cdp.call('Input.dispatchMouseEvent',type='mouseReleased',button='left',buttons=0,clickCount=1,x=rect['x']+rect['width']*.55,y=rect['y']+30)
            await cdp.wait_for('Array.from(document.querySelectorAll("button")).some(b=>b.textContent.trim()==='+json.dumps('以框選區間更新統計')+')')
            await cdp.click_element('Array.from(document.querySelectorAll("button")).find(b=>b.textContent.trim()==='+json.dumps('以框選區間更新統計')+')')
            await cdp.wait_for('!!document.querySelector(".st-key-research_timeline .js-plotly-plot")?._fullLayout && document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
            assert not await cdp.evaluate('!!document.querySelector("[data-testid=stException]")')
            print('Research: real box plot, ECDF, mouse brush and precise-range application passed')
            # Restore the complete interval before validating the remaining tools.
            for tool in TOOLS[1:]:
                await choose('分析工具',tool)
                await apply()
                print('Research tool:',tool.encode('ascii','backslashreplace').decode(),'rendered')
            await radio('oled')
            await cdp.wait_for('!!document.querySelector("[data-studio-appearance=oled]") && document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
            await cdp.wait_for('document.querySelector(".st-key-research_timeline .js-plotly-plot")?._fullLayout.paper_bgcolor==="#0d0c09"')
            assert await cdp.evaluate('document.querySelector(".st-key-research_timeline .js-plotly-plot")._fullLayout.paper_bgcolor')=='#0d0c09'
            image=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
            (output/'walk-forward-oled.png').write_bytes(base64.b64decode(image['data']))
            await cdp.call('Emulation.setDeviceMetricsOverride',width=360,height=1000,deviceScaleFactor=1,mobile=False)
            assert await cdp.evaluate('document.documentElement.scrollWidth<=innerWidth')
            print('Research: seven tools, light/OLED, and mobile overflow passed')
        except BaseException:
            if cdp:
                print('Research diagnostic:',json.dumps(await cdp.evaluate('({text:document.body.innerText.slice(-1800)})'),ensure_ascii=True))
                image=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=True)
                (output/'failure.png').write_bytes(base64.b64decode(image['data']))
            raise
        finally:
            if cdp:
                try:
                    await cdp.call('Browser.close')
                except RuntimeError:
                    pass
            for process in (browser,server):
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()


if __name__ == '__main__':
    asyncio.run(check())
