"""Real browser checks of research controls using generated bars, never account data."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import module_paths  # noqa: E402,F401  flat module names over the grouped folders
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
        fixture.write_text(f'import sys\nsys.path.insert(0,{str(Path(__file__).resolve().parents[1])!r})\nimport module_paths\n'+'''
import numpy as np, pandas as pd, streamlit as st
from pathlib import Path
import preferences
preferences.FILTERS_PATH=Path(__file__).with_name('filters.json')
from views import render_kbars
from ui import inject_theme
from layout_shell import pinned_header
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
pinned_header(snapshot_context='research-fixture')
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
            await cdp.click_element('Array.from(document.querySelectorAll("[data-testid=stExpander] summary")).find(e=>e.textContent.includes("圖表設定"))')
            chart_row=await cdp.evaluate('(()=>{const root=document.querySelector(".st-key-chart_range_controls"),radio=root.querySelector("[role=radiogroup]").getBoundingClientRect(),date=root.querySelector("[data-testid=stDateInput] input").getBoundingClientRect();return {radio:radio.top+radio.height/2,date:date.top+date.height/2}})()')
            assert abs(chart_row['radio']-chart_row['date'])<1,chart_row
            print('Chart period/calendar centers:',chart_row)
            await radio('欄位研究')
            await cdp.wait_for('document.querySelectorAll(".js-plotly-plot").length===3')
            await cdp.wait_for('document.querySelectorAll("[class*=st-key-datetime_study_] input[type=datetime-local]").length===2')
            controls=await cdp.evaluate('''(()=>{
              const start=document.querySelector('input[aria-label="起始時間"]'),end=document.querySelector('input[aria-label="結束時間"]'),
                scope=Array.from(document.querySelectorAll('[data-testid=stSelectbox]')).find(e=>e.textContent.includes('統計母體')),
                help=document.querySelector('[data-testid=stTooltipHoverTarget]:has(>svg)'),
                boxes=[start,end].map(e=>e.closest('[data-testid=stTextInputRootElement]')).concat(scope.querySelector('[data-baseweb=select]>div')),
                values=[start,end,scope.querySelector('[data-baseweb=select] div[value]')];
              return {start:start.value,end:end.value,row:boxes.map(e=>e.getBoundingClientRect().bottom),
                ratios:values.map((e,i)=>parseFloat(getComputedStyle(e).fontSize)/boxes[i].getBoundingClientRect().height),
                help:help?getComputedStyle(help,'::after').content:'missing',dates:document.querySelectorAll('[data-testid=stDateInput],[data-testid=stTimeInput]').length};
            })()''')
            assert controls['dates']==0 and len(controls['start'])==19 and len(controls['end'])==19,controls
            assert max(controls['row'])-min(controls['row'])<3 and controls['help']=='"?"',controls
            assert all(abs(ratio-.3)<.01 for ratio in controls['ratios']),controls
            await cdp.evaluate('(()=>{const picker=document.querySelector("[class*=st-key-datetime_study_] input[type=datetime-local]");picker.value="2026-01-01T09:12:34";picker.dispatchEvent(new Event("change",{bubbles:true}))})()')
            await cdp.wait_for('document.querySelector("input[aria-label=起始時間]").value==="2026/01/01 09:12:34"')
            await apply()
            assert await cdp.evaluate('document.body.innerText.includes("2026/01/01 09:12:34")')
            print('Research datetime: one row, second precision, inline calendar commits to the same text field; help icons display question marks')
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
                if tool == TOOLS[1]:
                    horizon_input='Array.from(document.querySelectorAll("[data-testid=stMultiSelect]")).find(e=>e.textContent.includes("後續 K 棒數")).querySelector("input")'
                    await cdp.click_element(horizon_input)
                    await cdp.call('Input.insertText',text='360')
                    await cdp.wait_for('Array.from(document.querySelectorAll("[role=option]")).some(e=>e.textContent.includes("360"))')
                    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Enter',code='Enter',windowsVirtualKeyCode=13)
                    await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Enter',code='Enter',windowsVirtualKeyCode=13)
                    await cdp.wait_for('Array.from(document.querySelectorAll("[data-testid=stMultiSelect]")).some(e=>e.textContent.includes("後續 K 棒數")&&e.textContent.includes("360")&&e.querySelector("input").value==="")')
                    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
                    await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Escape',code='Escape',windowsVirtualKeyCode=27)
                if tool == TOOLS[7]:
                    await cdp.click_element('Array.from(document.querySelectorAll("[data-testid=stExpander] summary")).find(e=>e.textContent.includes("欄位條件篩選"))')
                    spacing=await cdp.evaluate('(()=>{const group=document.querySelector("[class*=st-key-filter_actions_]"),row=group.closest("[class*=st-key-filter_row_]"),buttons=Array.from(group.querySelectorAll("button")).filter(e=>e.getBoundingClientRect().height>0),a=buttons[0].getBoundingClientRect(),b=buttons[1].getBoundingClientRect(),input=row.querySelector("[data-baseweb=select]>div").getBoundingClientRect();return {gap:b.left-a.right,vertical:b.top-a.top,inputCenter:input.top+input.height/2,buttonCenter:a.top+a.height/2}})()')
                    assert 4<=spacing['gap']<=8 and abs(spacing['vertical'])<1 and abs(spacing['inputCenter']-spacing['buttonCenter'])<1,spacing
                    print('Grouped filter actions:',spacing)
                    await choose('條件 1 欄位','ATR')
                    await choose('運算子','大於')
                    await cdp.evaluate('(()=>{const input=document.querySelector("input[aria-label=條件值]");input.focus();Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(input,"10");input.dispatchEvent(new Event("input",{bubbles:true}));input.blur()})()')
                    await cdp.wait_for('document.body.innerText.includes("1 個條件")')
                    await cdp.click_element('Array.from(document.querySelectorAll("button")).find(e=>e.textContent.trim()==="＋")')
                    await cdp.wait_for('document.body.innerText.includes("條件 2 欄位")')
                    await choose('條件 2 欄位','name')
                    await choose('條件值','TX')
                await apply()
                print('Research tool:',tool.encode('ascii','backslashreplace').decode(),'rendered')
            # Research selections must outlive conditional rendering and a new
            # Streamlit connection; no account or strategy modules are loaded.
            expected_start = await cdp.evaluate('document.querySelector("input[aria-label=起始時間]").value')
            async def verify_research_settings():
                await cdp.wait_for('!!document.querySelector("input[aria-label=起始時間]") && !document.querySelector(".st-key-kbar_figure") && document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
                await cdp.wait_for('Array.from(document.querySelectorAll("[data-testid=stSelectbox]")).some(e=>e.textContent.includes('+json.dumps(TOOLS[7])+'))')
                assert await cdp.evaluate('Array.from(document.querySelectorAll("[data-testid=stMultiSelect]")).some(e=>e.textContent.includes("後續 K 棒數")&&e.textContent.includes("360"))')
                assert await cdp.evaluate('document.querySelector("input[aria-label=起始時間]").value') == expected_start
                assert await cdp.evaluate('document.querySelectorAll("[class*=st-key-filter_row_]").length===2')
                assert await cdp.evaluate('Array.from(document.querySelectorAll("[data-testid=stExpander] details")).find(e=>e.textContent.includes("欄位條件篩選")).open')
            await radio('走勢與進出場')
            await cdp.wait_for('!!document.querySelector(".st-key-kbar_figure .js-plotly-plot")')
            await radio('欄位研究')
            await verify_research_settings()
            await cdp.call('Page.reload')
            await verify_research_settings()
            old_target=(await cdp.call('Target.getTargetInfo'))['targetInfo']['targetId']
            new_target=(await cdp.call('Target.createTarget',url='about:blank'))['targetId']
            pages=json.load(urllib.request.urlopen('http://127.0.0.1:19227/json',timeout=2))
            fresh=CDP(await websocket_connect(next(p for p in pages if p['id']==new_target)['webSocketDebuggerUrl']))
            await fresh.call('Page.enable')
            await fresh.call('Target.closeTarget',targetId=old_target)
            cdp.socket.close();cdp.socket=fresh.socket;cdp.number=fresh.number
            await cdp.call('Emulation.setDeviceMetricsOverride',width=1440,height=1200,deviceScaleFactor=1,mobile=False)
            await cdp.call('Page.navigate',url='http://127.0.0.1:18503')
            await verify_research_settings()
            await apply()
            print('Research persistence: tool, dates, custom 360-bar horizon, combined conditions and section expansion survive navigation, F5 and a genuinely new browser tab')
            await radio('oled')
            await cdp.wait_for('!!document.querySelector("[data-studio-appearance=oled]") && document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
            await cdp.wait_for('document.querySelector(".st-key-research_timeline .js-plotly-plot")?._fullLayout.paper_bgcolor==="#0d0c09"')
            assert await cdp.evaluate('document.querySelector(".st-key-research_timeline .js-plotly-plot")._fullLayout.paper_bgcolor')=='#0d0c09'
            image=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
            (output/'walk-forward-oled.png').write_bytes(base64.b64decode(image['data']))
            await cdp.call('Emulation.setDeviceMetricsOverride',width=360,height=1000,deviceScaleFactor=1,mobile=False)
            assert await cdp.evaluate('document.documentElement.scrollWidth<=innerWidth')
            print('Research: eight tools, numeric+categorical AND conditions, light/OLED, and mobile overflow passed')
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
