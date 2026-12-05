"""Headless Edge checks for the actual editor bridge and the design preview."""
import asyncio
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from statistics import median
import urllib.request
import textwrap
from types import SimpleNamespace

from tornado.websocket import websocket_connect

ROOT = Path(__file__).resolve().parents[2]
EDGE = Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')


class CDP:
    def __init__(self, socket):
        self.socket = socket
        self.number = 0

    async def call(self, method, **params):
        self.number += 1
        request_id = self.number
        await self.socket.write_message(json.dumps(dict(id=request_id, method=method, params=params)))
        while True:
            message = await self.socket.read_message()
            if message is None:
                raise RuntimeError('Browser connection closed')
            response = json.loads(message)
            if response.get('id') == request_id:
                if 'error' in response:
                    raise RuntimeError(response['error'])
                return response.get('result', {})

    async def evaluate(self, expression):
        result = await self.call('Runtime.evaluate', expression=expression,
                                 returnByValue=True, awaitPromise=True, userGesture=True)
        if 'exceptionDetails' in result:
            raise RuntimeError(result['exceptionDetails'])
        return result.get('result', {}).get('value')

    async def wait_for(self, expression, timeout=15):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            try:
                if await self.evaluate(expression):
                    return
            except RuntimeError:
                pass
            await asyncio.sleep(.1)
        raise AssertionError('Browser condition did not become true: '+expression)

    async def click(self, selector):
        await self.click_element('document.querySelector('+json.dumps(selector)+')')

    async def click_editor_tab(self, name):
        frame='Array.from(document.querySelectorAll("iframe")).find(f=>f.getBoundingClientRect().width>0&&f.contentWindow.__backtestEditorId)'
        expression='Array.from('+frame+'.contentDocument.querySelectorAll("[data-inline-editor-tab]")).find(b=>b.textContent==='+json.dumps(name)+')'
        await self.evaluate('('+expression+').scrollIntoView({block:"nearest",inline:"nearest"})')
        point=await self.evaluate('(()=>{const f='+frame+',e='+expression+',r=e.getBoundingClientRect(),p=f.getBoundingClientRect();return {x:p.left+r.left+r.width/2,y:p.top+r.top+r.height/2}})()')
        await self.call('Input.dispatchMouseEvent',type='mousePressed',button='left',clickCount=1,**point)
        await self.call('Input.dispatchMouseEvent',type='mouseReleased',button='left',clickCount=1,**point)

    async def delete_history_card(self):
        await self.evaluate('document.querySelector("[data-history-delete]").scrollIntoView({block:"nearest"})')
        point=await self.evaluate('(()=>{const r=document.querySelector("[data-history-delete]").getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2}})()')
        await self.call('Input.dispatchMouseEvent',type='mouseMoved',**point)
        await self.wait_for('getComputedStyle(document.querySelector("[data-history-delete]")).opacity==="1"')
        await self.click('[data-history-delete]')

    async def mark_history_card(self, index=0):
        target='document.querySelectorAll("[data-history-mark]")['+str(index)+']'
        await self.evaluate(target+'.scrollIntoView({block:"nearest"})')
        point=await self.evaluate('(()=>{const r='+target+'.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2}})()')
        await self.call('Input.dispatchMouseEvent',type='mouseMoved',**point)
        await self.wait_for('getComputedStyle('+target+').opacity==="1"')
        await self.click_element(target)

    async def choose_appearance(self, label):
        await self.click('.st-key-appearance_control [data-baseweb=select]')
        await self.click_element('Array.from(document.querySelectorAll("[role=option]")).find(option=>option.textContent.trim()==='+json.dumps(label)+')')

    async def click_element(self, expression):
        await self.evaluate('('+expression+').scrollIntoView({block:"nearest",inline:"nearest"})')
        await self.wait_for('(()=>{const el='+expression+';if(!el)return false;const r=el.getBoundingClientRect();return !el.disabled && el.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2))})()')
        point = await self.evaluate('(()=>{const el='+expression+';const r=el.getBoundingClientRect();const x=r.x+r.width/2,y=r.y+r.height/2;return {x,y,reachable:el.contains(document.elementFromPoint(x,y))}})()')
        if not point.pop('reachable'):
            raise AssertionError('A page overlay is blocking the real mouse target: '+expression)
        await self.call('Input.dispatchMouseEvent', type='mousePressed', button='left', clickCount=1, **point)
        await self.call('Input.dispatchMouseEvent', type='mouseReleased', button='left', clickCount=1, **point)

    async def drag(self, selector, delta):
        point=await self.evaluate('(()=>{const r=document.querySelector('+json.dumps(selector)+').getBoundingClientRect();return {x:r.x+r.width/2,y:Math.max(100,Math.min(r.y+35,innerHeight-60))}})()')
        await self.call('Input.dispatchMouseEvent',type='mouseMoved',**point)
        await self.call('Input.dispatchMouseEvent',type='mousePressed',button='left',buttons=1,clickCount=1,**point)
        for step in range(1,7):
            await self.call('Input.dispatchMouseEvent',type='mouseMoved',x=point['x']+delta*step/6,y=point['y'],button='left',buttons=1)
            await asyncio.sleep(.025)
        await self.call('Input.dispatchMouseEvent',type='mouseReleased',button='left',buttons=0,clickCount=1,x=point['x']+delta,y=point['y'])
        await asyncio.sleep(.15)

    async def resize_box(self, expression, width, height):
        rect=await self.evaluate('('+expression+').getBoundingClientRect().toJSON()')
        x,y=rect['right']-4,rect['bottom']-4
        await self.call('Input.dispatchMouseEvent',type='mouseMoved',x=x,y=y)
        await self.call('Input.dispatchMouseEvent',type='mousePressed',button='left',buttons=1,clickCount=1,x=x,y=y)
        for step in range(1,9):
            await self.call('Input.dispatchMouseEvent',type='mouseMoved',buttons=1,x=x+(width-rect['width'])*step/8,y=y+(height-rect['height'])*step/8)
            await asyncio.sleep(.03)
        await self.call('Input.dispatchMouseEvent',type='mouseReleased',button='left',buttons=0,clickCount=1,x=rect['left']+width-4,y=rect['top']+height-4)
        await asyncio.sleep(.3)

    async def resize_edge(self, selector, dx=0, dy=0):
        rect=await self.evaluate('Array.from(document.querySelectorAll('+json.dumps(selector)+')).find(e=>e.getBoundingClientRect().width>0&&e.getBoundingClientRect().height>0).getBoundingClientRect().toJSON()')
        point=dict(x=rect['left']+rect['width']/2,y=rect['top']+rect['height']/2)
        await self.call('Input.dispatchMouseEvent',type='mouseMoved',**point)
        await self.call('Input.dispatchMouseEvent',type='mousePressed',button='left',buttons=1,clickCount=1,**point)
        await self.call('Input.dispatchMouseEvent',type='mouseMoved',buttons=1,x=point['x']+dx,y=point['y']+dy)
        await self.call('Input.dispatchMouseEvent',type='mouseReleased',button='left',buttons=0,clickCount=1,x=point['x']+dx,y=point['y']+dy)
        await asyncio.sleep(.2)

    async def check_chart_controls(self, key, rows=3):
        card='document.querySelector(".st-key-'+key+'")'
        plot=card+'.querySelector(".js-plotly-plot")'
        button='[data-chart-expand='+key+']'
        await self.wait_for('!!document.querySelector('+json.dumps(button)+')')
        padding_check='(()=>{const g='+plot+',v=g._fullData.flatMap(trace=>Array.from(trace.x||[])).map(value=>typeof value==="number"?value:Date.parse(value)).filter(Number.isFinite),r=g._fullLayout.xaxis.range.map(Date.parse);return r[0]<Math.min(...v) && r[1]>Math.max(...v)})()'
        await self.wait_for(padding_check)
        await self.evaluate(card+'.scrollIntoView({block:"start"})')
        point=await self.evaluate('(()=>{const g='+plot+',r=g.getBoundingClientRect(),a=g._fullLayout;return {x:r.x+a.xaxis._offset+a.xaxis._length*.45,y:r.y+a.yaxis._offset+Math.min(60,a.yaxis._length/2)}})()')
        await self.call('Input.dispatchMouseEvent',type='mouseMoved',**point)
        await self.wait_for(plot+'.querySelectorAll(".studio-chart-crosshair line").length>='+str(rows))
        assert await self.evaluate('(()=>{const lines=Array.from('+plot+'.querySelectorAll(".studio-chart-crosshair line"));return new Set(lines.map(line=>line.getAttribute("x1"))).size===1 && lines.every(line=>line.getAttribute("stroke-dasharray")==="5 4")})()')
        date_range=['2025-06-01','2026-01-02'] if key.startswith('performance_') else ['2026-01-01 09:10:00','2026-01-01 09:50:00']
        await self.evaluate('Plotly.relayout('+plot+','+json.dumps({('xaxis2' if rows > 1 else 'xaxis')+'.range':date_range})+').then(()=>true)')
        await self.wait_for('(()=>{const a='+plot+'._fullLayout;return Date.parse(a.xaxis.range[0])===Date.parse('+json.dumps(date_range[0])+') && Date.parse(a.xaxis.range[1])===Date.parse('+json.dumps(date_range[1])+')})()')
        if rows > 1:
            await self.wait_for('(()=>{const a='+plot+'._fullLayout;return JSON.stringify(a.xaxis.range)===JSON.stringify(a.xaxis2.range) && JSON.stringify(a.xaxis.range)===JSON.stringify(a.xaxis3.range)})()')
        zoomed=await self.evaluate('JSON.stringify('+plot+'._fullLayout.xaxis.range)')
        assert await self.evaluate('(()=>{const p='+plot+'.closest(".stPlotlyChart").getBoundingClientRect(),b=document.querySelector('+json.dumps(button)+').getBoundingClientRect(),c='+card+'.getBoundingClientRect();return b.top-p.bottom>=13 && b.top-p.bottom<=27 && b.bottom<=c.bottom-4})()')
        await self.click(button)
        await self.wait_for(card+'.dataset.chartExpanded === "true"')
        assert await self.evaluate('(()=>{const r='+card+'.getBoundingClientRect();return r.left<25 && r.top<25 && r.width>innerWidth-50})()')
        await self.wait_for(plot+'.getBoundingClientRect().width > innerWidth-100')
        await self.wait_for(plot+'._fullLayout.height > '+card+'.clientHeight*.75')
        assert await self.evaluate(plot+'.getBoundingClientRect().bottom <= '+card+'.getBoundingClientRect().bottom+2')
        await self.resize_box(card, 1000, 850)
        assert abs(await self.evaluate(card+'.getBoundingClientRect().width')-1000)<12
        assert abs(await self.evaluate(card+'.getBoundingClientRect().height')-850)<12
        await self.wait_for(plot+'._fullLayout.height > '+card+'.clientHeight*.7')
        await self.evaluate('document.querySelector("[data-chart-maximize='+key+']").click()')
        await self.wait_for(plot+'._fullLayout.height > '+card+'.clientHeight*.75')
        await self.evaluate('document.querySelector("[data-chart-maximize='+key+']").click()')
        await self.wait_for('Math.abs('+card+'.getBoundingClientRect().width-1000)<12 && '+plot+'._fullLayout.height > '+card+'.clientHeight*.7')
        for edge,dx,dy,dimension,delta in [('w',20,0,'width',-20),('e',-20,0,'width',-20),('n',0,15,'height',-15),('s',0,-15,'height',-15)]:
            before=await self.evaluate(card+'.getBoundingClientRect().'+dimension)
            await self.resize_edge('.st-key-'+key+' [data-chart-resize-edge='+edge+']',dx,dy)
            after = await self.evaluate(card+'.getBoundingClientRect().'+dimension)
            assert abs(after-before-delta)<3, (edge, dimension, before, after, delta)
        await self.drag('.st-key-'+key+' .studio-chart-toolbar',40)
        # Fullscreen changes both pane geometry and Plotly height; wait until
        # those resize events settle before sending a physical pointer move.
        await asyncio.sleep(.4)
        point=await self.evaluate('(()=>{const g='+plot+',r=g.getBoundingClientRect(),a=g._fullLayout;return {x:r.x+a.xaxis._offset+a.xaxis._length*.45,y:r.y+a.yaxis._offset+Math.min(60,a.yaxis._length/2)}})()')
        await self.call('Input.dispatchMouseEvent',type='mouseMoved',**point)
        await self.wait_for(plot+'.querySelector(".studio-chart-crosshair").style.display === "block"')
        image=await self.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
        (ROOT/'runtime/backtester/browser-check'/f'chart-{key}-expanded.png').write_bytes(base64.b64decode(image['data']))
        await self.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
        await self.call('Input.dispatchKeyEvent',type='keyUp',key='Escape',code='Escape',windowsVirtualKeyCode=27)
        await self.wait_for(card+'.dataset.chartExpanded === "false"')
        assert await self.evaluate('JSON.stringify('+plot+'._fullLayout.xaxis.range)') == zoomed
        reset = {('xaxis'+(str(index) if index>1 else ''))+'.autorange': True for index in range(1, rows+1)}
        await self.evaluate('Plotly.relayout('+plot+','+json.dumps(reset)+').then(()=>true)')
        await self.wait_for(padding_check)
        await self.evaluate('document.querySelector("[data-testid=stMain]").scrollTop=0')
        print('Linked chart:',key,'crosshair / shared zoom / expanded overlay / Esc / retained date range passed')

    async def check_independent_scroll(self, layout):
        group='document.querySelector("[data-resizable-layout='+layout+']")'
        cols=group+'.querySelectorAll(":scope > [data-testid=stColumn]")'
        await self.evaluate('(()=>{const cols='+cols+';for(const c of cols){c.scrollTop=0;if(c.scrollHeight<=c.clientHeight+350){const spacer=document.createElement("div");spacer.dataset.qaScrollSpacer="true";spacer.style.height="1200px";c.append(spacer)}}})()')
        initial=await self.evaluate('({main:document.querySelector("[data-testid=stMain]").scrollTop,header:document.querySelector(".st-key-global_header").getBoundingClientRect().top})')
        async def wheel(index, delta):
            point=await self.evaluate('(()=>{const r='+cols+'['+str(index)+'].getBoundingClientRect();return {x:r.left+6,y:r.top+80}})()')
            await self.call('Input.dispatchMouseEvent',type='mouseWheel',deltaX=0,deltaY=delta,**point)
        await wheel(0,250)
        await self.wait_for(cols+'[0].scrollTop>100')
        assert await self.evaluate(cols+'[1].scrollTop') == 0
        left=await self.evaluate(cols+'[0].scrollTop')
        await wheel(1,250)
        await self.wait_for(cols+'[1].scrollTop>100')
        assert abs(await self.evaluate(cols+'[0].scrollTop')-left)<1
        right=await self.evaluate(cols+'[1].scrollTop')
        await self.evaluate(cols+'[0].scrollTop='+cols+'[0].scrollHeight')
        await wheel(0,500)
        await asyncio.sleep(.15)
        assert abs(await self.evaluate(cols+'[1].scrollTop')-right)<1
        assert await self.evaluate('document.querySelector("[data-testid=stMain]").scrollTop') == initial['main']
        assert abs(await self.evaluate('document.querySelector(".st-key-global_header").getBoundingClientRect().top')-initial['header'])<1
        await self.evaluate('(()=>{for(const c of '+cols+'){c.querySelectorAll("[data-qa-scroll-spacer]").forEach(e=>e.remove());c.scrollTop=0}})()')
        print('Independent wheel scrolling:',layout,'left / right / boundary containment passed')


async def check_ui_presentation_memory(cdp):
    await cdp.call('Page.navigate',url='http://127.0.0.1:18502/?table_rows=260')
    table='document.querySelector("iframe").contentDocument'
    await cdp.wait_for('!!'+table+'?.querySelector("tbody tr")')
    await cdp.evaluate('(()=>{const d='+table+';d.querySelector("th button").click();d.querySelector("th button").click();const s=d.getElementById("page-size");s.value="100";s.dispatchEvent(new Event("change"));d.getElementById("last").click()})()')
    await cdp.wait_for(table+'.getElementById("page").textContent==="3 / 3"')
    expected = await cdp.evaluate(table+'.querySelector("tbody td").textContent')
    await cdp.call('Page.reload')
    await cdp.wait_for('!!'+table+'?.querySelector("tbody tr") && '+table+'.getElementById("page").textContent==="3 / 3"')
    assert await cdp.evaluate(table+'.getElementById("page-size").value') == '100'
    assert await cdp.evaluate(table+'.querySelector("tbody td").textContent') == expected
    await cdp.call('Page.navigate',url='http://127.0.0.1:18502/?studio=1&view=trades')
    graph='document.querySelector(".st-key-kbar_figure .js-plotly-plot")'
    details='Array.from(document.querySelectorAll("[data-testid=stExpander] details")).find(e=>e.querySelector("summary")?.textContent.includes("圖表設定"))'
    await cdp.wait_for('!!'+graph+'?._fullLayout && !!'+details)
    await cdp.evaluate('(()=>{const d='+details+';if(!d.open)d.querySelector("summary").click()})()')
    await cdp.wait_for(details+'.open')
    await cdp.wait_for('!!document.querySelector(".st-key-kbar_figure [data-chart-reorder]")')
    await cdp.evaluate('(async()=>{await Plotly.relayout('+graph+',{"xaxis.range":["2026-01-01 09:20:00","2026-01-01 10:10:00"],"xaxis.autorange":false});return true})()')
    await cdp.call('Page.reload')
    await cdp.wait_for('!!'+graph+'?._fullLayout && !!'+details+'?.open')
    await cdp.wait_for(graph+'._fullLayout.xaxis.autorange===false && '+graph+'._fullLayout.xaxis.range[0].includes("09:20")')
    print('Presentation persistence: table sort/page size/page and expander/chart date zoom survive F5 without replaying actions')


async def check_independent_kbar_panels(cdp, output):
    await cdp.wait_for('Array.from(document.querySelectorAll(".st-key-top_navigation label")).some(e=>e.textContent.trim()==="回測交易分析") && document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
    await cdp.evaluate('Array.from(document.querySelectorAll(".st-key-top_navigation label")).find(e=>e.textContent.trim()==="回測交易分析").click()')
    root='document.querySelector(".st-key-kbar_panel")'
    price='document.querySelector(".st-key-kbar_figure .js-plotly-plot")'
    await cdp.wait_for('!!document.querySelector(".st-key-kbar_line_indicators [data-baseweb=select]") && document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
    await cdp.click('.st-key-kbar_line_indicators [data-baseweb=select]')
    await cdp.click_element('Array.from(document.querySelectorAll("[role=option]")).find(e=>e.textContent.trim()==="ATR")')
    await cdp.wait_for('!!document.querySelector("[class*=st-key-kbar_toggle_kbar_indicator_] button")')
    assert await cdp.evaluate('!'+root+'.querySelector(".js-plotly-plot")')
    toggle = 'document.querySelector(".st-key-kbar_toggle_kbar_figure button")'
    arrow_geometry = """(()=>{const button="""+toggle+""", style=getComputedStyle(button,'::after'),
        rect=button.getBoundingClientRect(), row=button.closest('.st-key-kbar_disclosure_kbar_figure').getBoundingClientRect(),
        matrix=new DOMMatrix(style.transform);
        return {direction:matrix.d, offset:rect.top+parseFloat(style.top)+matrix.f+parseFloat(style.height)/2-(row.top+row.height/2)};
    })()"""
    await cdp.wait_for(toggle+'?.getAttribute("aria-expanded")==="false"')
    closed_arrow = await cdp.evaluate(arrow_geometry)
    await cdp.click('.st-key-kbar_bulk_action button')
    await cdp.wait_for('!!'+price+'?._fullLayout')
    indicator=root+'.querySelector("[class*=st-key-kbar_indicator_] .js-plotly-plot")'
    await cdp.wait_for('!!'+indicator+'?._fullLayout && Array.from(window.__backtestLinkedChartGroups?.values()||[]).some(group=>group.size===2)')
    await cdp.wait_for(toggle+'?.getAttribute("aria-expanded")==="true"')
    open_arrow = await cdp.evaluate(arrow_geometry)
    assert closed_arrow['direction'] == 1 and open_arrow['direction'] == -1, (closed_arrow, open_arrow)
    assert all(abs(state['offset']) < 1 for state in (closed_arrow, open_arrow)), (closed_arrow, open_arrow)
    await verify_chart_headings(cdp, 'kbar')
    await cdp.evaluate("""Array.from(document.querySelectorAll('.st-key-kbar_panel details')).find(d=>d.querySelector('summary').textContent.includes('圖表設定')).open=true""")
    await verify_control_alignment(cdp, {
        'KBar selectors': ['.st-key-kbar_source [data-baseweb=select]', '[class*=st-key-kbar_scale-] [data-baseweb=select]', '[class*=st-key-kbar_product-] [data-baseweb=select]'],
        'KBar dates': ['.st-key-chart_range_controls [role=radiogroup] label:first-child', '.st-key-chart_range_controls [data-testid=stDateInput] [data-baseweb=input]:not([data-baseweb=input] [data-baseweb=input])'],
        'KBar chart limits': ['[class*=st-key-kbar_chart_]:not(.st-key-kbar_sma_controls *) [data-testid=stNumberInput] [data-baseweb=input]:not([data-baseweb=input] [data-baseweb=input])'],
        'SMA periods': ['.st-key-kbar_sma_controls [data-testid=stNumberInput] [data-baseweb=input]:not([data-baseweb=input] [data-baseweb=input])'],
        'KBar indicator actions': ['.st-key-line_indicator_heading p', '.st-key-clear_line_indicators button'],
    })
    assert await cdp.evaluate('!'+root+'.querySelector("[data-chart-expand]")')
    assert await cdp.evaluate(price+'._fullData[0].type==="candlestick" && '+price+'._fullData[1].type==="bar"')
    assert await cdp.evaluate(price+'.data.filter(t=>t.showlegend).map(t=>t.name).join(",")==="SMA 120,SMA 360,SMA 7200"')
    sma_input = 'document.querySelector(".st-key-kbar_sma_controls [data-testid=stNumberInput] input")'
    await cdp.click_element(sma_input)
    await cdp.call('Input.dispatchKeyEvent', type='keyDown', key='a', code='KeyA', modifiers=2, windowsVirtualKeyCode=65)
    await cdp.call('Input.dispatchKeyEvent', type='keyUp', key='a', code='KeyA', modifiers=2, windowsVirtualKeyCode=65)
    await cdp.call('Input.insertText', text='5')
    assert await cdp.evaluate(sma_input+'.value==="5"')
    await cdp.call('Input.dispatchKeyEvent', type='keyDown', key='Enter', code='Enter', windowsVirtualKeyCode=13)
    await cdp.call('Input.dispatchKeyEvent', type='keyUp', key='Enter', code='Enter', windowsVirtualKeyCode=13)
    await cdp.call('Input.dispatchKeyEvent', type='keyDown', key='Tab', code='Tab', windowsVirtualKeyCode=9)
    await cdp.call('Input.dispatchKeyEvent', type='keyUp', key='Tab', code='Tab', windowsVirtualKeyCode=9)
    sma_redrawn = price+"""?._fullData?.some(t=>t.name==="SMA 5" && t.y[4]===Array.from("""+price+"""._fullData[0].close)
        .slice(0,5).reduce((a,b)=>a+b,0)/5)"""
    await cdp.wait_for(price+'?._fullData?.some(t=>t.name==="SMA 5")')
    await cdp.wait_for(sma_redrawn)
    await cdp.evaluate('(async()=>{await Plotly.relayout('+indicator+',{"xaxis.range":["2026-01-01 09:20:00","2026-01-01 10:10:00"],"xaxis.autorange":false});return true})()')
    await cdp.wait_for(price+'._fullLayout.xaxis.range[0].includes("09:20")')
    await cdp.wait_for('['+price+','+indicator+'].every(g=>Array.from(g.querySelectorAll(".xtick text")).some(t=>/^\\d{2}:\\d{2}$/.test((t.querySelector("tspan")||t).textContent)))')
    await cdp.evaluate('('+indicator+').scrollIntoView({block:"center",behavior:"instant"})')
    location='(()=>{const g='+indicator+',r=g.getBoundingClientRect(),l=g._fullLayout;return {x:r.left+l.xaxis._offset+l.xaxis._length*.5,y:r.top+l.yaxis._offset+30}})()'
    await cdp.wait_for('(()=>{const p='+location+';return '+indicator+'.contains(document.elementFromPoint(p.x,p.y))})()')
    point=await cdp.evaluate(location)
    await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',**point)
    await cdp.wait_for('Array.from('+root+'.querySelectorAll(".studio-chart-crosshair")).filter(e=>e.style.display==="block").length===2')
    for graph in (price, indicator):
        geometry=await cdp.evaluate('(()=>{const g='+graph+',p=g.closest("[data-testid=stPlotlyChart]"),c=p.closest("[data-chart-reorderable]"),r=c.querySelector(".studio-chart-grip-zone").getBoundingClientRect(),b=p.getBoundingClientRect(),m=g.querySelector(".modebar").getBoundingClientRect();return {gap:g.getBoundingClientRect().top+g._fullLayout.yaxis._offset-m.bottom,toolbar:m.height,top:r.top-b.top,bottom:r.bottom-b.bottom,clip:getComputedStyle(p).overflow}})()')
        assert geometry['gap']>=geometry['toolbar']-2 and abs(geometry['top'])<2 and abs(geometry['bottom'])<2 and geometry['clip']=='hidden',geometry
    await cdp.evaluate('const b='+root+'.querySelector("[class*=st-key-kbar_indicator_] [data-chart-reorder]");b.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowUp",bubbles:true}))')
    first=root+'.querySelector("[data-chart-reorderable]")'
    await cdp.wait_for(first+'.className.includes("st-key-kbar_indicator_")')
    await cdp.call('Page.reload')
    await cdp.wait_for('!!'+first+' && '+first+'.className.includes("st-key-kbar_indicator_") && !!'+indicator+'?._fullLayout')
    await cdp.wait_for(sma_redrawn)
    details='Array.from('+root+'.querySelectorAll("details")).find(d=>d.querySelector("summary")?.textContent.includes("KBar 原始欄位"))'
    await cdp.evaluate('(()=>{const d='+details+';if(!d.open)d.querySelector("summary").click()})()')
    await cdp.wait_for('!!'+details+'.querySelector("iframe") && '+details+'.open')
    assert await cdp.evaluate('!'+details+'.querySelector("[data-testid=stCheckbox]")')
    fullscreen='Array.from(('+indicator+').closest("[data-chart-reorderable]").querySelectorAll("a,button")).find(e=>/full.?screen/i.test(e.getAttribute("data-title")||e.title||e.getAttribute("aria-label")||""))'
    assert await cdp.evaluate('!!('+fullscreen+')')
    await cdp.evaluate('('+fullscreen+').click()')
    await cdp.wait_for('('+indicator+').getBoundingClientRect().width>innerWidth*.75 && ('+indicator+').getBoundingClientRect().height>innerHeight*.65')
    assert await cdp.evaluate('('+price+').getBoundingClientRect().width<innerWidth*.75')
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.wait_for('('+indicator+').getBoundingClientRect().width<innerWidth*.75')
    screenshot=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
    (output/'independent-kbar-panels.png').write_bytes(base64.b64decode(screenshot['data']))
    print('KBar independent panels: price/volume, indicators, linked zoom, toolbar clearance, aligned drag rails, saved order and immediate raw preview passed')


async def check_background_save(cdp, snapshot):
    from data import load_snapshot
    from ui import format_summary_value

    def saved():
        return load_snapshot(snapshot, include_bars=False)
    initial = saved()['Summary']['TotalProfit']
    initial_records = saved()['Records']
    gate = snapshot.with_suffix('.write-gate')
    dispatch = snapshot.with_suffix('.dispatch-gate')
    reasons = 'document.querySelector(".st-key-statistics_right iframe")?.contentDocument?.querySelector("tbody")'
    balance = 'document.querySelector(".st-key-performance_balance .js-plotly-plot")'
    frame = 'Array.from(document.querySelectorAll("iframe")).find(f=>f.getBoundingClientRect().width>0 && f.contentWindow.__backtestEditorId)'

    async def run_shortcut():
        await cdp.call('Input.dispatchKeyEvent', type='keyDown', key='Enter', code='Enter', modifiers=2, windowsVirtualKeyCode=13)
        await cdp.call('Input.dispatchKeyEvent', type='keyUp', key='Enter', code='Enter', modifiers=2, windowsVirtualKeyCode=13)

    ready = '!!window.__backtestLatestSummary && document.querySelector(".stApp")?.getAttribute("data-test-script-state")!=="running"'
    await cdp.wait_for(ready)
    # Exercise the versioned script URLs after a normal reload in an existing session.
    await cdp.call('Page.reload')
    await cdp.wait_for(ready)
    await cdp.wait_for('!!'+frame)
    assert await cdp.evaluate('document.querySelector("iframe[src*=backtest_layout_shell]").contentDocument'
                              '.querySelector("script[src^=shell]").src.includes("shell.js?v=")')
    assert await cdp.evaluate(frame+'.contentDocument.querySelector("script[src^=editor]").src.includes("editor.js?v=")')
    await cdp.click('.st-key-performance_toggle_balance button')
    await cdp.wait_for('!!'+balance+'?._fullData?.[0]')
    await cdp.click('.st-key-editor_run button')
    newest = json.dumps(format_summary_value(initial+4))
    newest_reasons = reasons+'?.textContent.includes("建倉 - c84")'
    newest_balance = f'{balance}?._fullData?.[0]?.y?.at(-1)==={int(initial_records.profit.sum())+4000}'
    try:
        progress = 'document.querySelector(".st-key-backtest_progress")?.textContent'
        active = progress+'?.includes("策略模擬")'
        await cdp.wait_for(active)
        history_menu = '.st-key-history_more [data-testid=stPopoverButton]'
        await cdp.click(history_menu)
        await cdp.wait_for('document.querySelector(".st-key-clear_backtest_history button")?.disabled===false && '+active)
        await cdp.click(history_menu)
        await cdp.wait_for('!document.querySelector("[data-testid=stPopoverBody] .st-key-history_more_records")')
        card = 'document.querySelector(".st-key-history_records [data-history-card]")'
        point = await cdp.evaluate('(()=>{const r='+card+'.getBoundingClientRect();return {x:r.left+24,y:r.top+r.height/2};})()')
        await cdp.call('Input.dispatchMouseEvent', type='mouseMoved', **point)
        await cdp.wait_for('!!document.querySelector(".studio-summary-preview") && '+active)
        pane = 'document.querySelector(".st-key-workspace_right").closest("[data-testid=stColumn]")'
        await cdp.wait_for(pane+'.scrollHeight>'+pane+'.clientHeight+80')
        await cdp.evaluate(pane+'.scrollTop=0')
        before_scroll = await cdp.evaluate(pane+'.scrollTop')
        point = await cdp.evaluate('(()=>{const r='+pane+'.getBoundingClientRect();return {x:r.left+5,y:r.top+r.height*.55};})()')
        await cdp.call('Input.dispatchMouseEvent', type='mouseWheel', deltaX=0, deltaY=390, **point)
        await cdp.wait_for(pane+'.scrollTop>'+str(before_scroll+20))
        await asyncio.sleep(.5)
        assert await cdp.evaluate(pane+'.scrollTop>'+str(before_scroll+20)+' && '+active)
        await cdp.evaluate(frame+'.contentWindow.__backtestEditorUI.focus()')
        await run_shortcut()
        await run_shortcut()
        await cdp.wait_for(progress+'?.includes("2 筆")')
        await cdp.evaluate(frame+'.contentDocument.getElementById("expand").click()')
        await cdp.wait_for('!!window.__backtestFloatingEditor')
        assert await cdp.evaluate('(()=>{const style=getComputedStyle(document.querySelector("[data-strategy-editor-backdrop]"));'
                                  'return style.pointerEvents==="none" && style.backgroundColor==="rgba(0, 0, 0, 0)"})()')
        await cdp.evaluate('window.__backtestFloatingEditor.frame.contentWindow.__backtestEditorUI.focus()')
        await run_shortcut()
        await cdp.wait_for('document.querySelector("[data-editor-progress]")?.textContent.includes("3 筆")')
        await cdp.call('Input.dispatchKeyEvent', type='keyDown', key='Escape', code='Escape', windowsVirtualKeyCode=27)
        await cdp.call('Input.dispatchKeyEvent', type='keyUp', key='Escape', code='Escape', windowsVirtualKeyCode=27)
        await cdp.wait_for('!document.querySelector("[data-editor-window]")')

        async def navigate(label, view):
            await cdp.click_element('Array.from(document.querySelectorAll(".st-key-top_navigation label"))'
                                    '.find(e=>e.textContent.trim()==='+json.dumps(label)+')')
            await cdp.wait_for('new URLSearchParams(location.search).get("view")==='+json.dumps(view))

        await navigate('回測交易分析', 'trades')
        table = 'document.querySelector(".st-key-trade_panel iframe")?.contentDocument'
        rows = table+'?.querySelectorAll("tbody tr")'
        selected = table+'?.querySelectorAll("tbody tr[aria-selected=true]")'
        await cdp.wait_for(rows+'?.length>2 && '+active)
        await cdp.click_element('Array.from(document.querySelectorAll(".st-key-trade_profit_filter label"))'
                                '.find(e=>e.textContent.trim()==="獲利")')
        await cdp.wait_for('Array.from(document.querySelectorAll(".st-key-trade_profit_filter label"))'
                           '.some(e=>e.textContent.trim()==="獲利"&&e.querySelector("input").checked)')
        await cdp.evaluate(rows+'[0].querySelector("input").click()')
        await cdp.wait_for(selected+'?.length===1')
        await cdp.evaluate(rows+'[1].querySelector("input").click()')
        await cdp.wait_for(selected+'?.length===2')
        await cdp.evaluate(rows+'[2].querySelector("td:nth-child(2)").click()')
        await cdp.wait_for(selected+'?.length===1 && '+rows+'[2].getAttribute("aria-selected")==="true"')
        await cdp.wait_for('document.querySelector(".st-key-trade_panel")?.textContent.includes("已選取 1 筆交易")')
        await cdp.call('Page.reload')
        await cdp.wait_for(active+' && '+selected+'?.length===1')
        await navigate('回測工作區與績效', 'workspace')
        assert saved()['Summary']['TotalProfit'] == initial
        dispatch.touch()
        await cdp.wait_for('window.__backtestLatestSummary?.items.some(item=>item.key==="TotalProfit" && item.value==='+newest+' && item.delta==="(+1)")')
        await cdp.wait_for('document.querySelector(".st-key-metric_TotalProfit [data-testid=stMetricValue]")?.textContent.trim()==='
                           +newest+' && document.querySelector(".st-key-metric_TotalProfit [data-testid=stMetricDelta]")'
                           '?.textContent.trim()==="(+1)"')
        await cdp.wait_for('document.querySelector(".st-key-history_records")?.textContent.includes('+newest+')')
        assert saved()['Summary']['TotalProfit'] == initial
        await cdp.wait_for(newest_reasons+' && '+newest_balance)
        assert saved()['Summary']['TotalProfit'] == initial
        await cdp.call('Page.reload')
        await cdp.wait_for(newest_reasons+' && '+newest_balance)
        await cdp.call('Page.navigate', url='about:blank')
        await cdp.wait_for('location.href==="about:blank"')
        await cdp.call('Page.navigate', url='http://127.0.0.1:18502/?studio=1&view=workspace')
        await cdp.wait_for(newest_reasons+' && '+newest_balance)
        assert saved()['Summary']['TotalProfit'] == initial
        await cdp.click(history_menu)
        await cdp.wait_for('document.querySelector(".st-key-clear_backtest_history button")?.disabled===false')
        await cdp.click('.st-key-clear_backtest_history button')
        cards = 'document.querySelectorAll(".st-key-history_records [data-history-card]")'
        await cdp.wait_for(cards+'.length===1 && '+cards+'[0].textContent.includes('+newest+')')
        assert saved()['Summary']['TotalProfit'] == initial
    finally:
        dispatch.touch()
        gate.touch()
    expected = [initial+4]
    deadline = time.monotonic()+10
    while time.monotonic() < deadline:
        if [item['Summary']['TotalProfit'] for item in saved()['history'][:4]] == expected:
            break
        await asyncio.sleep(.05)
    else:
        raise AssertionError('Background cleanup did not retain only the visible Benchmark')
    await cdp.wait_for('!!document.querySelector(".st-key-history_records [data-history-delete]:not(:disabled)")')
    assert await cdp.evaluate(newest_reasons+' && '+newest_balance)
    assert await cdp.evaluate(cards+'.length===1')
    print('Clear updates the list before writes finish and retains the visible Benchmark after the queued writes')


async def check_result_preview(cdp, snapshot):
    from data import load_snapshot
    from ui import format_summary_value

    saved = lambda: load_snapshot(snapshot, include_bars=False)['Summary']['TotalProfit']
    initial = saved()
    idle_ready = ('!!document.querySelector(".st-key-metric_TotalProfit [data-testid=stMetricValue]")'
                  ' && !!window.__backtestLatestSummary && window.__previewDocumentScans===0'
                  ' && document.querySelector(".stApp")?.getAttribute("data-test-script-state")!=="running"'
                  ' && !document.querySelector(".st-key-preview_metric_TotalProfit")')
    await cdp.wait_for(idle_ready)
    for name, view in [('回測交易分析', 'trades'), ('回測工作區與績效', 'workspace')]:
        await cdp.click_element('Array.from(document.querySelectorAll(".st-key-top_navigation label")).find(e=>e.textContent.trim()==='+json.dumps(name)+')')
        await cdp.wait_for('location.search.includes("view='+view+'") && '+idle_ready)
    await cdp.call('Page.reload')
    await cdp.wait_for(idle_ready)
    await cdp.call('Page.navigate', url='about:blank')
    await cdp.wait_for('location.href==="about:blank"')
    await cdp.call('Page.navigate', url='http://127.0.0.1:18502/?studio=1&view=workspace')
    await cdp.wait_for(idle_ready)
    def metrics(prefix):
        return ('Array.from(document.querySelectorAll("[class*=st-key-'+prefix+'] [data-testid=stMetric]"),'
                ' e=>[e.querySelector("[data-testid=stMetricValue]").textContent.trim(),'
                ' e.querySelector("[data-testid=stMetricDelta]")?.textContent.trim()])')
    for index in (1, 2):
        await cdp.wait_for(idle_ready)
        await cdp.click('.st-key-editor_run button')
        shown = json.dumps(format_summary_value(initial + index))
        await cdp.wait_for('document.querySelector(".st-key-preview_metric_TotalProfit [data-testid=stMetricValue]")?.textContent.trim()==='+shown)
        await cdp.wait_for('document.querySelector(".st-key-preview_metric_TotalProfit [data-testid=stMetricDelta]")?.textContent.trim()==="(+1)"')
        expected = await cdp.evaluate(metrics('preview_metric_'))
        assert len(expected) == 6, expected
        assert await cdp.evaluate('!document.querySelector(".st-key-metric_TotalProfit")?.getClientRects().length')
        assert saved() == initial+index-1
        await cdp.wait_for('window.__backtestLatestSummary?.items.some(item=>item.key==="TotalProfit" && item.delta==="(+1)" && item.value==='+shown+')')
        await cdp.wait_for('!document.querySelector(".st-key-backtest_progress")?.querySelector("[data-studio-backtest-preview]") && document.querySelector(".st-key-metric_TotalProfit [data-testid=stMetricValue]")?.textContent.trim()==='+shown)
        assert saved() == initial+index
        assert await cdp.evaluate(metrics('metric_')) == expected
    print('Idle navigation, refresh and reopen avoid document-wide preview checks; two consecutive runs show results before each write')


async def check_mode_refresh(cdp):
    history = '.st-key-history_mode input[type=checkbox]'
    execution = '.st-key-execution_mode input[type=checkbox]'
    frame = 'Array.from(document.querySelectorAll("iframe")).find(f=>f.getBoundingClientRect().width>0 && f.contentWindow.__backtestEditorId)'
    for mode in ('long', 'short'):
        checked = str(mode == 'long').lower()
        label = json.dumps(mode)
        matching = f'document.querySelector("{history}")?.checked==={checked}'
        if not await cdp.evaluate(matching):
            if mode == 'long':
                await cdp.click('.st-key-history_mode label[data-baseweb=checkbox]')
            else:
                await cdp.evaluate(f'({frame}).contentDocument.getElementById("inline-mode-switch").click()')
        await cdp.wait_for(matching+' && window.__backtestHistoryMode==='+label)
        await cdp.wait_for('!window.__backtestModeChanging')
        await cdp.call('Page.reload')
        await cdp.wait_for(matching+' && window.__backtestHistoryMode==='+label)
        await cdp.wait_for(f'document.querySelector("{execution}")?.checked==={checked} && '
                           f'({frame})?.contentDocument.getElementById("inline-mode-label")?.textContent==={label}')
        await cdp.evaluate(f'({frame}).contentDocument.getElementById("expand-top").click()')
        await cdp.wait_for(f'document.querySelector("[data-editor-mode-label]")?.textContent==={label}')
        await cdp.evaluate('window.__backtestFloatingEditor.close()')
        profit = '9,001' if mode == 'long' else '1,001'
        assert await cdp.evaluate('document.querySelector(".st-key-metric_TotalProfit [data-testid=stMetricValue]")?.textContent.trim()==='+json.dumps(profit))
        assert await cdp.evaluate('document.querySelector("[data-qa-executions]").dataset.qaExecutions') == '0'
    print('Both modes remain synchronized across refresh, including the expanded editor')


async def check_holding_duration(cdp):
    table = 'document.querySelector(".st-key-statistics_right iframe")'
    await cdp.wait_for('!!'+table+'?.contentDocument?.querySelector("tbody tr")')
    assert await cdp.evaluate(table+'.contentDocument.querySelector("thead").textContent.includes("median_duration")')
    geometry = '(()=>{const f='+table+''', pane=f.closest('[data-resizable-layout] > [data-testid=stColumn]'),
        sticky=pane.querySelector('.studio-analysis-jumps').getBoundingClientRect().bottom,
        header=f.contentDocument.querySelector('th').getBoundingClientRect();
        return {top:f.getBoundingClientRect().top+header.top, bottom:f.getBoundingClientRect().top+header.bottom, sticky};})()'''
    await cdp.evaluate('(()=>{const f='+table+''', pane=f.closest('[data-resizable-layout] > [data-testid=stColumn]'),
        nav=pane.querySelector('.studio-analysis-jumps');
        pane.scrollTop+=f.getBoundingClientRect().top-nav.getBoundingClientRect().bottom+16;})()''')
    await cdp.wait_for('Math.abs(('+geometry+').top-('+geometry+').sticky)<2')
    assert await cdp.evaluate('!document.querySelector(".st-key-performance_duration_all .js-plotly-plot")')
    order = await cdp.evaluate('Array.from(document.querySelectorAll("[class*=st-key-performance_disclosure_]"),e=>e.className)')
    position = next(i for i, row in enumerate(order) if 'st-key-performance_disclosure_position_distribution ' in row)
    assert 'st-key-performance_disclosure_duration_all ' in order[position+1], order
    assert 'st-key-performance_disclosure_duration_reason ' in order[position+2], order
    assert not any('st-key-performance_disclosure_duration_profit ' in row for row in order), order
    charts = 'document.querySelectorAll(".st-key-performance_duration_all .js-plotly-plot")'
    distributions = '.st-key-performance_toggle_duration_all button'
    await cdp.click(distributions)
    await cdp.wait_for(charts+'.length===2 && !!'+charts+'[1]._fullLayout')
    assert await cdp.evaluate('(()=>{const [a,b]='+charts+'.values(),l=a.getBoundingClientRect(),r=b.getBoundingClientRect();return l.right<r.left && Math.abs(l.top-r.top)<2;})()')
    await cdp.click(distributions)
    await cdp.wait_for(charts+'.length===0')
    await cdp.click(distributions)
    await cdp.wait_for(charts+'.length===2 && !!'+charts+'[1]._fullLayout')
    await cdp.wait_for('document.querySelector(".stApp")?.getAttribute("data-test-script-state")!=="running"')
    await cdp.evaluate('document.querySelector(".st-key-performance_toggle_duration_reason button").scrollIntoView({block:"center",behavior:"instant"})')
    await cdp.click('.st-key-performance_toggle_duration_reason button')
    await cdp.wait_for('!!document.querySelector(".st-key-performance_duration_reason .js-plotly-plot")?._fullLayout')
    await cdp.wait_for('('+geometry+').bottom<('+geometry+').sticky')
    all_chart = charts+'[0]'
    comparison = charts+'[1]'
    reason = 'document.querySelector(".st-key-performance_duration_reason .js-plotly-plot")'
    assert await cdp.evaluate(all_chart+'._fullData[0].x.length===4')
    assert await cdp.evaluate(comparison+'._fullData.map(t=>t.x.length).join(",")==="3,1"')
    assert await cdp.evaluate(comparison+'._fullData[0].xbins.size==='+comparison+'._fullData[1].xbins.size')
    await verify_control_alignment(cdp, {
        'Duration statistic, entry and outcome': [
            '.st-key-performance_duration_statistic [data-baseweb=select]',
            '.st-key-duration_reason_controls label[data-baseweb=checkbox]',
        ],
    })
    assert await cdp.evaluate(reason+'._fullData[0].y[0]===25')
    await cdp.click('.st-key-performance_duration_statistic [data-baseweb=select]')
    await cdp.click_element('Array.from(document.querySelectorAll("[role=option]")).find(e=>e.textContent.trim()==="最大值")')
    await cdp.wait_for(reason+'?._fullData?.[0].y[0]===30')
    await cdp.click('.st-key-duration_reason_loss label[data-baseweb=checkbox]')
    await cdp.wait_for(reason+'?._fullData?.[0].y[0]===20')
    await cdp.click('.st-key-duration_reason_add label[data-baseweb=checkbox]')
    await cdp.wait_for('!'+reason)
    await cdp.click('.st-key-duration_reason_loss label[data-baseweb=checkbox]')
    await cdp.wait_for(reason+'?._fullData?.[0].y[0]===60')
    await cdp.call('Page.reload')
    await cdp.wait_for(reason+'?._fullData?.[0].y[0]===60')
    grip = 'document.querySelector(".st-key-performance_duration_all [data-chart-reorder]")'
    await cdp.wait_for('!!'+grip)
    await cdp.evaluate(grip+'.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowDown",bubbles:true}))')
    await cdp.wait_for('''!!(document.querySelector(".st-key-performance_duration_reason")
        .compareDocumentPosition(document.querySelector(".st-key-performance_duration_all")) & Node.DOCUMENT_POSITION_FOLLOWING)''')
    print('Holding duration: sticky reasons header, side-by-side distributions, aligned filters and persisted selections passed')


async def check_advanced_performance(cdp, strategy, snapshot):
    from data import load_snapshot
    await cdp.wait_for('!!document.querySelector(".st-key-performance_toggle_balance button")')
    assert await cdp.evaluate('document.querySelectorAll(".st-key-performance_switches input").length===1 && document.querySelector(".st-key-performance_compare_benchmark input").checked')
    assert await cdp.evaluate('!document.querySelector(".st-key-performance_section .js-plotly-plot")')
    await cdp.evaluate('document.querySelector(".st-key-performance_chart_bulk").scrollIntoView({block:"center"})')
    balance_bar = 'document.querySelector(".st-key-performance_disclosure_balance")'
    await cdp.evaluate(balance_bar+'.scrollIntoView({block:"center"})')
    point = await cdp.evaluate('(()=>{const r='+balance_bar+'.getBoundingClientRect();return {x:r.left+r.width*.25,y:r.top+r.height/2};})()')
    await cdp.call('Input.dispatchMouseEvent', type='mousePressed', button='left', clickCount=1, **point)
    await cdp.call('Input.dispatchMouseEvent', type='mouseReleased', button='left', clickCount=1, **point)
    await cdp.wait_for('!!document.querySelector(".st-key-performance_balance .js-plotly-plot")')
    await cdp.click('.st-key-performance_bulk_action button')
    await cdp.wait_for('document.querySelector(".st-key-performance_bulk_action button")?.textContent.trim()==="關閉全部"')
    await cdp.wait_for('!!document.querySelector(".st-key-performance_exposure_settings .st-key-performance_exposure_csv button")')
    names = 'key=>document.querySelector(".st-key-performance_"+key+" .js-plotly-plot")?.data.map(t=>t.name)'
    await cdp.wait_for('('+names+')("balance")?.some(name=>name.includes("Benchmark"))')
    await cdp.wait_for('('+names+')("positions")?.some(name=>name.includes("Benchmark")) && ('+names+')("positions").includes("max_qty") && ('+names+')("positions").includes("月內最高持倉")')
    assert await cdp.evaluate('document.querySelector(".st-key-performance_positions .js-plotly-plot").data[0].type==="bar"')
    await cdp.wait_for('('+names+')("equity")?.includes("扣成本權益") && ('+names+')("equity").includes("零成本權益")')
    await cdp.click_element('Array.from(document.querySelectorAll(".st-key-exposure_session label")).find(e=>e.textContent.includes("夜盤"))')
    await cdp.wait_for('('+names+')("positions")?.includes("月均時段末持倉")')
    await cdp.click_element('Array.from(document.querySelectorAll(".st-key-exposure_granularity label")).find(e=>e.textContent.includes("逐日明細"))')
    await cdp.wait_for('('+names+')("positions")?.includes("時段末持倉")')
    assert await cdp.evaluate('document.querySelector(".st-key-performance_positions .js-plotly-plot").data[1].mode==="markers"')
    await cdp.click_element('Array.from(document.querySelectorAll(".st-key-exposure_session label")).find(e=>e.textContent.includes("整日"))')
    await cdp.wait_for('('+names+')("positions")?.includes("日終持倉")')
    traces = await cdp.evaluate('document.querySelector(".st-key-performance_positions .js-plotly-plot")._fullData.slice(0,2).map(t=>Array.from(t.y))')
    assert traces[0] == [1] and traces[1] == [None], traces
    await cdp.wait_for('('+names+')("position_distribution")?.includes("日終持倉")')
    await verify_chart_headings(cdp, 'performance')
    await verify_control_alignment(cdp, {
        'Workspace mode and operations': ['.st-key-editor_toolbar [data-testid=stPopoverButton]', '.st-key-execution_mode label[data-baseweb=checkbox]'],
        'Workspace save and run': ['.st-key-editor_toolbar [data-testid=stFormSubmitButton] button'],
        'Holding product and session': ['.st-key-exposure_product [data-baseweb=select]', '.st-key-exposure_session [role=radiogroup] label'],
        'Navigation': ['.st-key-topbar .studio-brand-inline', '.st-key-top_navigation label', '.st-key-topbar [data-baseweb=select]', '.st-key-open_settings_dialog button'],
    })
    assert await cdp.evaluate('!!document.querySelector(".st-key-performance_position_distribution [data-testid=stTooltipHoverTarget]")')
    controls_order = '(()=>{const header=document.querySelector(".st-key-performance_disclosure_exposure_settings"),controls=document.querySelector(".st-key-performance_exposure_controls");return header.compareDocumentPosition(controls)&Node.DOCUMENT_POSITION_FOLLOWING;})()'
    assert await cdp.evaluate(controls_order)
    await cdp.click('.st-key-performance_toggle_exposure_settings button')
    await cdp.wait_for('!!document.querySelector(".st-key-performance_positions .st-key-performance_exposure_controls")')
    assert await cdp.evaluate('(()=>{const header=document.querySelector(".st-key-performance_disclosure_positions"),controls=document.querySelector(".st-key-performance_exposure_controls");return !!(header.compareDocumentPosition(controls)&Node.DOCUMENT_POSITION_FOLLOWING);})()')
    await cdp.click('.st-key-performance_toggle_exposure_settings button')
    counts = await cdp.evaluate('document.querySelector(".st-key-performance_position_distribution .js-plotly-plot")._fullData.map(t=>({x:Array.from(t.x),y:Array.from(t.y)}))')
    assert counts == [{'x':['0','1'], 'y':[1,0]}, {'x':['0','1'], 'y':[0,1]}], counts
    distribution = 'document.querySelector(".st-key-performance_position_distribution .js-plotly-plot")'
    cumulative = 'document.querySelectorAll(".st-key-performance_position_distribution .js-plotly-plot")[1]'
    await cdp.wait_for(cumulative+'?._fullLayout?.yaxis.tickformat===",.0f"')
    accumulated = await cdp.evaluate(cumulative+'._fullData.map(t=>Array.from(t.y))')
    assert accumulated == [[1, 1], [0, 1]], accumulated
    assert await cdp.evaluate('(()=>{const a='+distribution+'.getBoundingClientRect(),b='+cumulative+
                              '.getBoundingClientRect();return a.right<=b.left && Math.abs(a.top-b.top)<2;})()')
    for source, target in [(distribution, cumulative), (cumulative, distribution)]:
        await cdp.evaluate(source+'.scrollIntoView({block:"center",inline:"nearest"})')
        await cdp.wait_for('window.__backtestChartControllers?.has("performance_position_distribution")')
        point = await cdp.evaluate('(()=>{const p='+source+',r=p.getBoundingClientRect(),a=p._fullLayout.xaxis,'
                                   'y=p._fullLayout.yaxis;return {x:r.left+a._offset+a.d2p("1"),y:r.top+y._offset+y.d2p(1)}})()')
        await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',**point)
        await cdp.wait_for('!!'+target+'?.querySelector(".studio-linked-lot")')
        await cdp.wait_for(target+'?.querySelector(".hoverlayer")?.textContent.includes("1 天")')
        await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',x=0,y=0)
        await cdp.wait_for('!'+target+'?.querySelector(".studio-linked-lot")')
    percent_toggle = '.st-key-position_distribution_percent label'
    await cdp.click(percent_toggle)
    await cdp.wait_for(distribution+'?._fullLayout?.yaxis.tickformat===".2~%"')
    await cdp.wait_for(cumulative+'?._fullLayout?.yaxis.tickformat===".2~%"')
    assert await cdp.evaluate(distribution+'._fullData[0].customdata[0].join(",")==="1,1"')
    await cdp.click(percent_toggle)
    await cdp.wait_for(distribution+'?._fullLayout?.yaxis.tickformat===",.0f"')
    await cdp.wait_for(cumulative+'?._fullLayout?.yaxis.tickformat===",.0f"')
    await cdp.click_element('Array.from(document.querySelectorAll(".st-key-exposure_granularity label")).find(e=>e.textContent.includes("月概覽"))')
    await cdp.wait_for('('+names+')("positions")?.includes("月內最高持倉")')
    slider = 'document.querySelector(".st-key-position_filter_qty [role=slider]")'
    await cdp.wait_for(slider+'?.getAttribute("aria-valuetext")==="全部"')
    for key in ('exposure_product', 'position_filter_field'):
        field = f'.st-key-{key} [data-baseweb=select]'
        combo = f'document.querySelector("{field} [role=combobox]")'
        await cdp.click(field)
        await cdp.wait_for(combo+'?.getAttribute("aria-expanded")==="true"')
        await cdp.click(field)
        await cdp.wait_for(combo+'?.getAttribute("aria-expanded")==="false"')
        await cdp.click(field)
        await cdp.wait_for(combo+'?.getAttribute("aria-expanded")==="true"')
        await cdp.click(field+' [role=combobox]')
        await cdp.wait_for(combo+'?.getAttribute("aria-expanded")==="false"')
    aligned = await cdp.evaluate('(()=>{const c=e=>{const r=e.getBoundingClientRect();return r.top+r.height/2};return [c('+slider+'),c(document.querySelector(".st-key-position_qty_more button")),c(document.querySelector(".st-key-position_filter_field [data-baseweb=select]"))];})()')
    assert max(aligned)-min(aligned)<3, aligned
    assert await cdp.evaluate('Array.from(document.querySelectorAll(".st-key-position_qty_adjust [data-testid=stSliderTickBar]")).every(e=>getComputedStyle(e).display==="none")')
    await cdp.click('.st-key-position_qty_more button')
    await cdp.wait_for(slider+'?.getAttribute("aria-valuetext")==="0"')
    await cdp.click('.st-key-position_qty_more button')
    await cdp.wait_for(slider+'?.getAttribute("aria-valuetext")==="1"')
    await cdp.wait_for('('+names+')("positions")?.includes("最高持倉") && !!document.querySelector(".st-key-position_filter_dates iframe")')
    await cdp.wait_for('document.querySelector(".st-key-position_filter_dates iframe")?.contentDocument.body.textContent.includes("2026-01-01")')
    assert await cdp.evaluate('('+names+')("position_distribution")?.includes("日終持倉")')
    await cdp.click_element('Array.from(document.querySelectorAll("summary")).find(e=>e.textContent.includes("本次策略版本"))')
    original = strategy.read_bytes()
    await cdp.click('.st-key-strategy_version_draft button')
    await cdp.wait_for('Array.from(document.querySelectorAll("iframe")).some(f=>f.contentWindow.__backtestEditorId && f.contentWindow.ace.edit("editor").getValue().includes("value = 5"))')
    assert strategy.read_bytes() == original
    await cdp.click_element('Array.from(document.querySelectorAll("summary")).find(e=>e.textContent.includes("完整策略樣本外驗證"))')
    before = load_snapshot(snapshot, include_bars=False)['created_at']
    await cdp.click_element('Array.from(document.querySelectorAll("button")).find(e=>e.textContent.includes("執行 short 樣本外驗證"))')
    await cdp.wait_for('!!document.querySelector(".st-key-validation_result_table iframe")')
    assert load_snapshot(snapshot, include_bars=False)['created_at'] == before
    print('Advanced performance: Benchmark overlays, position cap, equity, night scope, historical draft without writing, isolated validation display passed')
    await cdp.evaluate('document.querySelector(".st-key-performance_chart_bulk").scrollIntoView({block:"center"})')
    await cdp.click('.st-key-performance_bulk_action button')
    await cdp.wait_for('!document.querySelector(".st-key-performance_section .js-plotly-plot")')
    await check_workspace_drill(cdp)
    await check_formula_resize(cdp)
    await verify_control_alignment(cdp, {
        'Research selectors': ['[class*=st-key-study-field-] [data-baseweb=select]', '[class*=st-key-study-tool-] [data-baseweb=select]'],
        'Research sample and dates': ['[class*=st-key-study-scope-] [data-baseweb=select]', '[class*=st-key-datetime_study_] [data-testid=stTextInputRootElement]'],
    })
    await cdp.click('.st-key-open_settings_dialog button')
    await cdp.wait_for('!!document.querySelector(".st-key-roundness_adjust [role=slider]")')
    await verify_control_alignment(cdp, {
        'Appearance selectors and roundness': ['.st-key-design_settings_row [data-baseweb=select]', '.st-key-roundness_adjust [role=slider]', '.st-key-roundness_adjust button'],
    })


async def verify_control_alignment(cdp, groups):
    geometry = await cdp.evaluate('Object.fromEntries(Object.entries('+json.dumps(groups)+''').map(([name, selectors])=>[
      name, selectors.flatMap(s=>Array.from(document.querySelectorAll(s), e=>e.getBoundingClientRect())
        .filter(r=>r.width && r.height).map(r=>Math.round((r.top+r.height/2)*100)/100))
    ]))''')
    for name, centers in geometry.items():
        assert len(centers) >= 2 and max(centers)-min(centers) < 3, (name, centers)
    print('Aligned controls:', ', '.join(geometry))


async def check_workspace_drill(cdp):
    workspace_pane = 'document.querySelector(".st-key-workspace_right")?.closest("[data-testid=stColumn]")'
    selector = '.st-key-statistics_right'
    annual = 'Array.from(document.querySelector(".st-key-statistics_left iframe")?.contentDocument?.querySelectorAll("tbody tr")||[]).find(r=>Array.from(r.cells).some(c=>c.textContent.trim()==="2026"))'
    await cdp.wait_for('!!('+annual+')')
    await cdp.evaluate('('+annual+').click()')
    await cdp.wait_for('document.querySelector(".st-key-statistics_period_heading")?.textContent.includes("2026 年每月統計")')
    for key in ('period', 'reasons'):
        title = await cdp.evaluate(f"""(()=>{{const head=document.querySelector('.st-key-statistics_{key}_heading'),
            a=head.querySelector('h3').getBoundingClientRect(),b=head.querySelector('[data-testid=stTooltipHoverTarget]').getBoundingClientRect(),
            c=head.querySelector('[data-testid=stCaptionContainer]').getBoundingClientRect();
            const middle=r=>(r.top+r.bottom)/2;
            const next=head.closest('[data-testid=stVerticalBlockBorderWrapper]').nextElementSibling;
            return {{gap:c.left-b.right, offset:middle(c)-middle(a), helpOffset:middle(b)-middle(a),
                contentGap:next?.getBoundingClientRect().top-Math.max(a.bottom,b.bottom,c.bottom)}};}})()""")
        assert title['gap']>=0 and abs(title['offset'])<2 and abs(title['helpOffset'])<2 and title['contentGap']>=20/3, title
    await cdp.click('[data-analysis-section=statistics_right]')
    await cdp.wait_for(workspace_pane+'?.scrollTop>70')
    direction = '.st-key-reason_show_exit label'
    alignment = await cdp.evaluate('(()=>{const a=document.querySelector(".st-key-reason_show_exit label").getBoundingClientRect(),b=document.querySelector(".st-key-reason_controls [role=radiogroup] label").getBoundingClientRect();return {gap:b.left-a.right,offset:a.top+a.height/2-b.top-b.height/2};})()')
    assert alignment['gap']>0 and abs(alignment['offset'])<4, alignment
    note = await cdp.evaluate('(()=>{const root=document.querySelector(".st-key-reason_controls"),p=root.querySelector(".st-key-reason_guidance p"),c=root.querySelector("[role=radiogroup]"),r=p.getBoundingClientRect(),v=c.getBoundingClientRect();return {right:root.getBoundingClientRect().right-r.right,y:r.y+r.height/2-v.y-v.height/2,align:getComputedStyle(p).textAlign};})()')
    assert abs(note['right'])<3 and abs(note['y'])<5 and note['align']=='right', note
    await cdp.click(direction)
    await cdp.wait_for('document.querySelector(".st-key-reason_controls [role=radiogroup]")?.textContent.includes("全部出場")')
    await cdp.click(direction)
    await cdp.wait_for('document.querySelector(".st-key-reason_controls [role=radiogroup]")?.textContent.includes("全部進場")')
    await cdp.evaluate(workspace_pane+'.dispatchEvent(new Event("scroll"))')
    previous_scroll = await cdp.evaluate(workspace_pane+'.scrollTop')
    reason = f'document.querySelector("{selector} iframe")?.contentDocument?.querySelector("tbody tr")'
    await cdp.wait_for('!!'+reason)
    await cdp.evaluate(reason+'.click()')
    await cdp.wait_for('location.search.includes("view=trades") && !!document.querySelector(".st-key-return_to_trade_condition button")')
    assert await cdp.evaluate('(()=>{const b=document.querySelector(".st-key-return_to_trade_condition button"),c=b.closest("[data-testid=stColumn]");return Math.abs(c.getBoundingClientRect().right-b.getBoundingClientRect().right)<3;})()')
    await cdp.wait_for('!!document.querySelector(".st-key-kbar_toggle_kbar_figure button")')
    assert await cdp.evaluate('!document.querySelector(".st-key-kbar_panel .js-plotly-plot")')
    trade = 'document.querySelector(".st-key-trade_panel iframe")?.contentDocument?.querySelector("tbody tr")'
    await cdp.wait_for('!!'+trade)
    await cdp.evaluate(trade+'.click()')
    plot = 'document.querySelector(".st-key-kbar_figure .js-plotly-plot")'
    await cdp.wait_for(plot+'?._fullData?.some(trace=>trace.name.includes("進場"))')
    await cdp.wait_for('document.querySelector(".st-key-kbar_bulk_action button")?.textContent.trim()==="關閉全部"')
    await cdp.click('.st-key-kbar_bulk_action button')
    await cdp.wait_for('!'+plot)
    await cdp.call('Page.reload')
    await cdp.wait_for('!!document.querySelector(".st-key-kbar_toggle_kbar_figure button") && !'+plot)
    assert await cdp.evaluate('!!document.querySelector(".st-key-return_to_trade_condition button")')
    await cdp.click('.st-key-return_to_trade_condition button')
    await cdp.wait_for('location.search.includes("view=workspace") && Math.abs('+workspace_pane+'?.scrollTop-'+str(previous_scroll)+')<35')
    print('Merged workspace: condition drill, first trade opens price, KBar disclosure survives refresh, and return restores scroll')


async def verify_chart_headings(cdp, group):
    rows = await cdp.evaluate("""Array.from(document.querySelectorAll('[class*="st-key-"""+group+"""_disclosure_"]')).map(row=>{
      const h=row.querySelector('h5'), b=row.querySelector('button'), range=document.createRange();
      range.selectNodeContents(h);
      const r=row.getBoundingClientRect(), text=range.getBoundingClientRect(), style=getComputedStyle(h);
      const help=row.querySelector('[data-testid=stTooltipHoverTarget]');
      return {width:r.width,height:r.height, centerOffset:(text.left+text.right-r.left-r.right)/2,
              verticalOffset:(text.top+text.bottom-r.top-r.bottom)/2,
              helpOffset:help?(help.getBoundingClientRect().top+help.getBoundingClientRect().bottom-text.top-text.bottom)/2:0,
              helpAfter:!help||help.getBoundingClientRect().left>=text.right-1, arrowInset:r.right-b.getBoundingClientRect().right,
              align:style.textAlign, font:style.font, arrow:getComputedStyle(b,'::after').right};
    })""")
    assert len(rows) > 1 and all(r['align']=='center' and abs(r['centerOffset'])<3 and r['helpAfter'] and abs(r['arrowInset'])<3 for r in rows), rows
    assert all(abs(r['verticalOffset'])<2 and abs(r['helpOffset'])<2 for r in rows), rows
    for field in ('width', 'height'):
        assert max(r[field] for r in rows)-min(r[field] for r in rows)<3, rows
    assert len({(r['font'],r['arrow']) for r in rows})==1, rows
    scope = '.st-key-performance_switches' if group == 'performance' else '.st-key-kbar_panel'
    bulk_inset = await cdp.evaluate(f'document.querySelector("{scope}").getBoundingClientRect().right-document.querySelector(".st-key-{group}_bulk_action button").getBoundingClientRect().right')
    assert abs(bulk_inset)<3, bulk_inset


async def check_formula_resize(cdp):
    async def click_when_ready(expression):
        await cdp.wait_for('!!('+expression+')')
        await cdp.click_element(expression)

    await cdp.click_element('Array.from(document.querySelectorAll(".st-key-top_navigation label")).find(e=>e.textContent.trim()==="回測交易分析")')
    await click_when_ready('Array.from(document.querySelectorAll(".st-key-kbar_view label")).find(e=>e.textContent.includes("欄位研究"))')
    await click_when_ready('Array.from(document.querySelectorAll(".st-key-kbar_panel .stSelectbox")).find(e=>e.textContent.includes("分析工具"))?.querySelector("[data-baseweb=select]")')
    await click_when_ready('Array.from(document.querySelectorAll("[role=option]")).find(e=>e.textContent.trim()==="多欄位條件與後續報酬")')
    formula = 'document.querySelector("[class*=st-key-research_filter_formula_]")'
    await cdp.wait_for('!!'+formula)
    summary = formula+'.closest("details").querySelector("summary")'
    await cdp.evaluate('(()=>{const s='+summary+';if(!s.parentElement.open)s.click();})()')
    scope = formula+'.closest("details")'
    row = scope+'.querySelector("[class*=st-key-filter_row_]")'
    toggle = 'Array.from('+scope+'.querySelectorAll("label")).find(e=>e.textContent.includes("使用下拉條件"))'
    await cdp.wait_for('!!'+row)
    await verify_control_alignment(cdp, {
        'Condition field, operator, value and actions': [
            'details:has([class*=st-key-research_filter_formula_]) [class*=st-key-filter_row_] [data-baseweb=select]',
            'details:has([class*=st-key-research_filter_formula_]) [class*=st-key-filter_row_] [data-testid=stTextInputRootElement]',
            'details:has([class*=st-key-research_filter_formula_]) [class*=st-key-filter_actions_] button',
        ],
    })
    await cdp.click_element(toggle)
    await cdp.wait_for('!'+row)
    box = 'document.querySelector("[data-studio-formula-box]")'
    await cdp.wait_for(box+'?.querySelectorAll("[data-formula-resize-edge]").length===8')
    frame = box+'.querySelector("iframe")'
    editor = frame+'.contentWindow.ace.edit("editor")'
    await cdp.wait_for(frame+'?.contentDocument?.body?.classList.contains("formula-editor")')
    assert await cdp.evaluate('!'+frame+'.contentWindow.__backtestEditorId')
    await cdp.evaluate(editor+'.focus();'+editor+'.insert("ATR < 8")')
    await cdp.call('Input.dispatchKeyEvent', type='keyDown', key='Enter', code='Enter', modifiers=2, windowsVirtualKeyCode=13)
    await cdp.call('Input.dispatchKeyEvent', type='keyUp', key='Enter', code='Enter', modifiers=2, windowsVirtualKeyCode=13)
    await cdp.wait_for('document.querySelector(".st-key-kbar_panel")?.textContent.includes("1 個條件")')
    await cdp.evaluate(editor+'.focus()')
    await cdp.call('Input.dispatchKeyEvent', type='keyDown', key='h', code='KeyH', modifiers=2, windowsVirtualKeyCode=72)
    await cdp.call('Input.dispatchKeyEvent', type='keyUp', key='h', code='KeyH', modifiers=2, windowsVirtualKeyCode=72)
    await cdp.wait_for(editor+'.searchBox?.active')
    await cdp.call('Input.dispatchKeyEvent', type='keyDown', key='Escape', code='Escape', windowsVirtualKeyCode=27)
    await cdp.call('Input.dispatchKeyEvent', type='keyUp', key='Escape', code='Escape', windowsVirtualKeyCode=27)
    await cdp.wait_for('!'+editor+'.searchBox?.active')
    await cdp.evaluate(frame+'.contentDocument.getElementById("expand-top").click()')
    await cdp.wait_for('!!document.querySelector(\'[data-editor-window][aria-label="手動條件算式"]\')')
    assert await cdp.evaluate('!document.querySelector("[data-editor-window] [data-editor-modes]")')
    await cdp.call('Input.dispatchKeyEvent', type='keyDown', key='Escape', code='Escape', windowsVirtualKeyCode=27)
    await cdp.call('Input.dispatchKeyEvent', type='keyUp', key='Escape', code='Escape', windowsVirtualKeyCode=27)
    await cdp.wait_for('!document.querySelector("[data-editor-window]")')
    await cdp.wait_for('document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
    await cdp.evaluate(box+'.scrollIntoView({block:"center",inline:"nearest"})')
    await asyncio.sleep(.5)
    await cdp.wait_for('(()=>{const h=document.querySelector("[data-formula-resize-edge=s]"),r=h.getBoundingClientRect();return document.elementFromPoint(r.x+r.width/2,r.y+r.height/2)===h;})()')
    bounds = box+'.getBoundingClientRect().toJSON()'
    original = await cdp.evaluate(bounds)
    await cdp.resize_edge('[data-formula-resize-edge=s]', dy=45)
    taller = await cdp.evaluate(bounds)
    assert taller['height'] >= original['height'] + 40, (original, taller)
    await cdp.wait_for('(()=>{const h=document.querySelector("[data-formula-resize-edge=nw]"),r=h.getBoundingClientRect();return document.elementFromPoint(r.x+r.width/2,r.y+r.height/2)===h;})()')
    await cdp.resize_edge('[data-formula-resize-edge=nw]', dx=55, dy=-30)
    resized = await cdp.evaluate(bounds)
    assert resized['width'] <= taller['width'] - 50 and resized['height'] >= taller['height'] + 25, (taller, resized)
    await cdp.call('Page.reload')
    await cdp.wait_for('!!'+formula+' && !!'+box)
    await cdp.evaluate('(()=>{const s='+summary+';if(!s.parentElement.open)s.click();})()')
    await cdp.wait_for(box+'.getBoundingClientRect().height>='+str(resized['height']-1))
    await cdp.wait_for(frame+'?.contentDocument?.body?.classList.contains("formula-editor") && '+editor+'.getValue()==="ATR < 8"')
    assert await cdp.evaluate(editor+'.session.getUndoManager().hasUndo()')
    assert await cdp.evaluate('!'+row)
    await cdp.click_element(toggle)
    await cdp.wait_for('!!'+row)
    await cdp.click_element('Array.from(('+scope+').querySelectorAll("button")).find(b=>b.textContent.trim()==="清除條件")')
    await cdp.wait_for(editor+'.getValue()===""')
    await cdp.call('Page.reload')
    await cdp.wait_for(frame+'?.contentDocument?.body?.classList.contains("formula-editor") && '+editor+'.getValue()===""')
    print('Research formula: apply shortcut, replace, editor window, undo history, saved size and durable clear')


async def check_custom_appearance(cdp, output):
    button = '.st-key-open_settings_dialog button'
    await cdp.wait_for('!!document.querySelector("'+button+'") && !!document.querySelector(".st-key-history_records [data-history-card]")')
    await cdp.click(button)
    frame = 'document.querySelector("iframe[title*=backtest_appearance]")'
    lookup = 'id=>'+frame+'.contentDocument.getElementById(id)'
    await cdp.wait_for('!!'+frame+'?.contentDocument.querySelector("[data-role=accent]")')
    await cdp.evaluate(frame+'.contentDocument.querySelector("[data-mode=light]").click()')
    await cdp.evaluate(frame+'.contentDocument.querySelector("[data-role=surface]").click()')
    await cdp.evaluate('(()=>{const dialog=document.querySelector("[role=dialog]"),f='+frame+'.getBoundingClientRect(),r=('+lookup+')("plane").getBoundingClientRect(),d=dialog.getBoundingClientRect();dialog.scrollTop+=f.top+r.top-d.top-d.height/3;})()')
    bounds = await cdp.evaluate('(()=>{const f='+frame+'.getBoundingClientRect(),r=('+lookup+')("plane").getBoundingClientRect();return {x:f.left+r.left,y:f.top+r.top,w:r.width,h:r.height};})()')
    before = await cdp.evaluate('getComputedStyle(document.documentElement).getPropertyValue("--studio-surface").trim()')
    point = {'x':bounds['x']+.3*bounds['w'], 'y':bounds['y']+.25*bounds['h']}
    assert await cdp.evaluate('document.elementFromPoint('+str(point['x'])+','+str(point['y'])+')==='+frame), (bounds, point)
    await cdp.call('Input.dispatchMouseEvent', type='mouseMoved', **point)
    await cdp.call('Input.dispatchMouseEvent', type='mousePressed', button='left', buttons=1, clickCount=1, **point)
    point['x'] += bounds['w']*.2
    await cdp.call('Input.dispatchMouseEvent', type='mouseMoved', buttons=1, **point)
    picked = (await cdp.evaluate('('+lookup+')("hex").value')).lower()
    assert picked != before
    assert await cdp.evaluate('getComputedStyle(document.documentElement).getPropertyValue("--studio-surface").trim()') == before
    await cdp.call('Input.dispatchMouseEvent', type='mouseReleased', button='left', clickCount=1, **point)
    try:
        await cdp.wait_for('getComputedStyle(document.documentElement).getPropertyValue("--studio-surface").trim()==='+json.dumps(picked))
    except AssertionError:
        print('Color after release:', await cdp.evaluate('getComputedStyle(document.documentElement).getPropertyValue("--studio-surface").trim()'), await cdp.evaluate('('+lookup+')("hex")?.value'), flush=True)
        raise
    await cdp.wait_for('('+lookup+')("hex")?.value.toLowerCase()==='+json.dumps(picked))
    async def change(control, val):
        await cdp.evaluate('(()=>{const e=('+lookup+')('+json.dumps(control)+');e.value='+json.dumps(val)+';e.dispatchEvent(new Event("input",{bubbles:true}));e.dispatchEvent(new Event("change",{bubbles:true}));})()')
    await change('hex', '#eeddcc')
    await cdp.wait_for('getComputedStyle(document.documentElement).getPropertyValue("--studio-surface").trim()==="#eeddcc"')
    await cdp.wait_for('!!'+frame+'?.contentDocument.querySelector("[data-role=surface]")')
    initial_scale = await cdp.evaluate('Number(getComputedStyle(document.documentElement).getPropertyValue("--studio-ui-scale"))')
    await change('scale', '120')
    await cdp.wait_for('Math.abs(Number(getComputedStyle(document.documentElement).getPropertyValue("--studio-ui-scale"))-'+str(initial_scale*1.2)+')<.00001')
    await cdp.wait_for('!!('+lookup+')("density")')
    await change('density', 'compact')
    await cdp.wait_for('('+lookup+')("density")?.value==="compact" && document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
    await change('editor_font', '19')
    await cdp.wait_for('Array.from(document.querySelectorAll("iframe")).some(f=>f.contentWindow.__backtestEditorId && parseFloat(f.contentWindow.getComputedStyle(f.contentDocument.getElementById("editor")).fontSize)===19)')
    await cdp.wait_for('!!'+frame+'?.contentDocument.querySelector("[data-mode=oled]")')
    await cdp.evaluate(frame+'.contentDocument.querySelector("[data-mode=oled]").click()')
    await cdp.evaluate(frame+'.contentDocument.querySelector("[data-role=accent]").click()')
    await change('hex', '#77bb99')
    await cdp.wait_for('('+lookup+')("hex")?.value==="#77BB99"')
    await cdp.evaluate('('+lookup+')("save").click()')
    await cdp.wait_for('document.querySelector("[role=dialog]")?.textContent.includes("外觀已儲存")')
    await cdp.call('Page.reload')
    await cdp.wait_for('getComputedStyle(document.documentElement).getPropertyValue("--studio-surface").trim()==="#eeddcc" && !!document.querySelector("'+button+'")')
    await cdp.click_element('Array.from(document.querySelectorAll(".st-key-top_navigation label")).find(e=>e.textContent.includes("年度"))')
    await cdp.wait_for('Array.from(document.querySelectorAll("iframe")).some(f=>f.contentDocument?.documentElement.dataset.density==="compact")')
    await cdp.choose_appearance('OLED 深色')
    await cdp.wait_for('getComputedStyle(document.documentElement).getPropertyValue("--studio-accent").trim()==="#77bb99"')
    await cdp.click(button)
    await cdp.wait_for('!!'+frame+'?.contentDocument.querySelector("[data-role=accent]")')
    await cdp.evaluate('('+lookup+')("reset").click()')
    await cdp.wait_for('getComputedStyle(document.documentElement).getPropertyValue("--studio-accent").trim()!=="#77bb99"')
    await cdp.wait_for('!!('+lookup+')("save")')
    await cdp.evaluate('('+lookup+')("save").click()')
    await cdp.wait_for('document.querySelector("[role=dialog]")?.textContent.includes("外觀已儲存")')
    print('Custom appearance: mode-specific colors, live apply, scale, table density, editor font, save/reload and single-mode reset passed')


async def check_roundness_repeat(cdp, output):
    await cdp.wait_for('!!document.querySelector(".st-key-open_settings_dialog button") && !!document.querySelector(".st-key-history_records [data-history-card]")')
    await cdp.click('.st-key-open_settings_dialog button')
    slider='document.querySelector(".st-key-roundness_draft [role=slider]")'
    value='Number('+slider+'?.getAttribute("aria-valuenow"))'
    await cdp.wait_for('!!'+slider)
    async def press(key):
        point=await cdp.evaluate('(()=>{const r=document.querySelector(".st-key-roundness_'+key+' button").getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2}})()')
        await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',**point)
        await cdp.call('Input.dispatchMouseEvent',type='mousePressed',button='left',buttons=1,clickCount=1,**point)
        return point
    start=await cdp.evaluate(value)
    point=await press('more')
    await cdp.wait_for(value+'==='+str(start+1))
    await asyncio.sleep(1)
    increased=await cdp.evaluate(value)
    assert increased>=start+6,(start,increased)
    await cdp.call('Input.dispatchMouseEvent',type='mouseReleased',button='left',clickCount=1,**point)
    await cdp.wait_for('getComputedStyle(document.documentElement).getPropertyValue("--studio-button-radius").trim()!=="24.2px" && document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
    await asyncio.sleep(.3)
    assert await cdp.evaluate(value)==increased, 'Release must stop repetition without an extra click'
    await cdp.call('Page.reload')
    await cdp.wait_for('!!document.querySelector(".st-key-open_settings_dialog button") && !!document.querySelector(".st-key-history_records [data-history-card]")')
    await cdp.click('.st-key-open_settings_dialog button')
    await cdp.wait_for(value+'==='+str(increased))
    await press('less')
    await asyncio.sleep(.75)
    await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',buttons=1,x=10,y=10)
    await asyncio.sleep(.3)
    decreased=await cdp.evaluate(value)
    assert decreased<increased-2,(decreased,increased)
    await asyncio.sleep(.4)
    assert await cdp.evaluate(value)==decreased, 'Moving away must stop repeating'
    await cdp.call('Input.dispatchMouseEvent',type='mouseReleased',button='left',clickCount=1,x=10,y=10)
    await asyncio.sleep(.2)
    await cdp.wait_for('!!'+slider)
    point=await press('more')
    await cdp.wait_for(value+'===100',timeout=8)
    await cdp.call('Input.dispatchMouseEvent',type='mouseReleased',button='left',clickCount=1,**point)
    await cdp.wait_for('document.querySelector(".st-key-roundness_more button")?.disabled===true')
    await asyncio.sleep(.3)
    assert await cdp.evaluate(value)==100
    print('Roundness hold: initial single step, continuous +/- repeat, release/move-out cancellation, persistence and upper boundary passed')


async def check_roundness(cdp, output):
    """Changing only geometry must persist and update native + iframe controls."""
    await cdp.wait_for('!!document.querySelector(".st-key-open_settings_dialog button") && !!document.querySelector(".st-key-history_records [data-history-card]")')
    await cdp.click('.st-key-open_settings_dialog button')
    slider='.st-key-roundness_draft [role=slider]'
    await cdp.wait_for('!!document.querySelector('+json.dumps(slider)+')')
    assert await cdp.evaluate('document.querySelector(".st-key-roundness_more button p")?.textContent.trim()==="+" && document.querySelector(".st-key-roundness_less button p")?.textContent.trim()==="−"'), 'Both step labels must visibly render as text'
    for number in [0,100]:
        await cdp.wait_for('!!document.querySelector('+json.dumps(slider)+')')
        await cdp.wait_for('document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
        await asyncio.sleep(.2)
        points=await cdp.evaluate('(()=>{const r=document.querySelector('+json.dumps(slider)+').getBoundingClientRect(),rail=document.querySelector(".st-key-roundness_draft [data-baseweb=slider]").getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2,left:rail.left,right:rail.right}})()')
        await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',x=points['x'],y=points['y'])
        await cdp.call('Input.dispatchMouseEvent',type='mousePressed',button='left',buttons=1,clickCount=1,x=points['x'],y=points['y'])
        await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',buttons=1,x=points['left']-12 if number==0 else points['right']+12,y=points['y'])
        await cdp.call('Input.dispatchMouseEvent',type='mouseReleased',button='left',clickCount=1,x=points['left']-12 if number==0 else points['right']+12,y=points['y'])
        try:
            await cdp.wait_for('document.querySelector('+json.dumps(slider)+')?.getAttribute("aria-valuenow")==='+json.dumps(str(number)))
        except AssertionError:
            print('Roundness drag:',points,await cdp.evaluate('document.querySelector(".st-key-roundness_adjust")?.outerHTML'),flush=True)
            raise
        radius='0px' if number==0 else '1098.9px'
        await cdp.wait_for('getComputedStyle(document.querySelector(".st-key-history_records .stButton button")).borderTopLeftRadius==='+json.dumps(radius))
        block='0px' if number==0 else '52.8px'
        await cdp.wait_for('Array.from(document.querySelectorAll("iframe")).filter(f=>f.contentWindow.__backtestEditorId).length===5 && Array.from(document.querySelectorAll("iframe")).filter(f=>f.contentWindow.__backtestEditorId).every(f=>f.contentWindow.getComputedStyle(f.contentDocument.getElementById("shell")).borderTopLeftRadius==='+json.dumps(block)+')')
        values=await cdp.evaluate('(()=>{const css=e=>getComputedStyle(e).borderTopLeftRadius;return {button:css(document.querySelector(".st-key-history_records .stButton button")),input:css(document.querySelector(".st-key-workspace_path_draft [data-baseweb=input]")),number:css(document.querySelector("[data-testid=stNumberInputContainer]")),panel:css(document.querySelector("[data-testid=stExpander]")),editor:Array.from(document.querySelectorAll("iframe")).filter(f=>f.contentWindow.__backtestEditorId).map(f=>f.contentWindow.getComputedStyle(f.contentDocument.getElementById("shell")).borderTopLeftRadius)}})()')
        assert all(values[item]==radius for item in ['button','input','number']),values
        block='0px' if number==0 else '52.8px'
        assert values['panel']==block and values['editor'] and all(value==block for value in values['editor']),values
        assert await cdp.evaluate('document.querySelectorAll(".st-key-design_settings_row>[data-testid=stHorizontalBlock]>[data-testid=stColumn]").length===3')
        controls=await cdp.evaluate('(()=>{const l=document.querySelector(".st-key-roundness_less button"),r=document.querySelector(".st-key-roundness_more button"),s=document.querySelector(".st-key-roundness_draft [role=slider]").getBoundingClientRect(),track=document.querySelector(".st-key-roundness_draft").getBoundingClientRect(),a=l.getBoundingClientRect(),b=r.getBoundingClientRect();return {centers:[a.y+a.height/2,b.y+b.height/2,s.y+s.height/2],gaps:[track.left-a.right,b.left-track.right],borders:[getComputedStyle(l).borderWidth,getComputedStyle(r).borderWidth]}})()')
        assert max(controls['centers'])-min(controls['centers'])<2,controls
        assert all(abs(gap-20/3)<1 for gap in controls['gaps']) and controls['borders']==['0px','0px'],controls
        if number==0:
            assert await cdp.evaluate('document.querySelector(".st-key-roundness_less button").disabled')
            await cdp.click('.st-key-roundness_more button')
            await cdp.wait_for('document.querySelector('+json.dumps(slider)+')?.getAttribute("aria-valuenow")==="1" && !document.querySelector(".st-key-roundness_less button").disabled')
            await cdp.click('.st-key-roundness_less button')
            await cdp.wait_for('document.querySelector('+json.dumps(slider)+')?.getAttribute("aria-valuenow")==="0" && document.querySelector(".st-key-roundness_less button").disabled')
        # No Save click: geometry is committed on release, independently of form drafts.
        await cdp.call('Page.reload')
        await cdp.wait_for('!!document.querySelector(".st-key-history_records .stButton button") && getComputedStyle(document.querySelector(".st-key-history_records .stButton button")).borderTopLeftRadius==='+json.dumps(radius))
        await cdp.click('.st-key-open_settings_dialog button')
        await cdp.wait_for('document.querySelector('+json.dumps(slider)+')?.getAttribute("aria-valuenow")==='+json.dumps(str(number)))
    screenshot=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
    (output/'roundness-settings.png').write_bytes(base64.b64decode(screenshot['data']))
    # Observe native cards from their first DOM insertion, before shell JS annotates them.
    await cdp.call('Page.addScriptToEvaluateOnNewDocument',source='window.__historyFirstPaint=[];new MutationObserver(()=>{for(const e of document.querySelectorAll(".st-key-history_records .stButton button:not(.studio-history-action)")){const r=e.getBoundingClientRect();if(r.height)window.__historyFirstPaint.push({height:r.height,font:parseFloat(getComputedStyle(e.querySelector("p")||e).fontSize),bound:e.hasAttribute("data-history-card")});}}).observe(document,{subtree:true,childList:true,attributes:true});')
    await cdp.call('Page.reload')
    await cdp.wait_for('window.__historyFirstPaint?.some(i=>i.bound)')
    samples=await cdp.evaluate('window.__historyFirstPaint')
    assert any(not item['bound'] for item in samples), 'Must observe initial native cards'
    assert all(item['height']<41 and item['font']<14 for item in samples),samples[:25]
    print('Roundness: slider auto-save without Save, 0/100 applied to buttons/inputs/panels/editors, refresh retention, three settings on one row, compact cards from first insertion passed')


async def check_compact_history(cdp, output):
    main='document.querySelector(".st-key-history_records")'
    more='document.querySelector("[data-testid=stPopoverBody] .st-key-history_more_records")'
    await cdp.wait_for(main+'.querySelectorAll("[data-history-card]").length===5')
    assert await cdp.evaluate(main+'.querySelectorAll("[data-history-record=true]").length===1')
    row=await cdp.evaluate('(()=>{const h=document.querySelector(".studio-history-title").getBoundingClientRect(),cards=Array.from('+main+'.querySelectorAll("[data-history-card]")).map(e=>e.getBoundingClientRect()),arrow=document.querySelector(".st-key-history_more button").getBoundingClientRect();return {title:h.top+h.height/2,cards:cards.map(r=>r.top+r.height/2),arrow:arrow.top+arrow.height/2,height:document.querySelector(".st-key-global_history").getBoundingClientRect().height}})()')
    assert max([row['title'],row['arrow'],*row['cards']])-min([row['title'],row['arrow'],*row['cards']])<3,row
    assert row['height']<65,row
    assert await cdp.evaluate('document.querySelector(".studio-history-title").textContent==="回測紀錄"')
    geometry=await cdp.evaluate('(()=>{const a=document.querySelector(".st-key-history_more button"),s=a.querySelector(".studio-history-chevron"),r=a.getBoundingClientRect(),v=s.getBoundingClientRect(),mode=document.querySelector(".st-key-history_heading [role=switch]")?.getBoundingClientRect(),title=document.querySelector(".studio-history-title").getBoundingClientRect(),card='+main+'.querySelector("[data-history-card]").getBoundingClientRect();return {dx:Math.abs(r.left+r.width/2-v.left-v.width/2),dy:Math.abs(r.top+r.height/2-v.top-v.height/2),before:!mode||r.right<mode.left,gap:card.left-title.right}})()')
    assert geometry['dx']<1 and geometry['dy']<1 and geometry['before'] and geometry['gap']>=13,geometry
    for label in ['OLED 深色','淺色']:
        await cdp.choose_appearance(label)
        await cdp.wait_for(main+'.querySelectorAll(".studio-history-action svg").length>=3')
        icons=await cdp.evaluate('Array.from('+main+'.querySelectorAll(".studio-history-action")).map(e=>{const c=getComputedStyle(e),r=(e.querySelector("svg")||e).getBoundingClientRect();return {color:c.color,bg:c.backgroundColor,padding:c.padding,width:r.width,height:r.height}})')
        assert all(i['color']!=i['bg'] and i['width']>10 and i['height']>10 and i['padding']=='0px' for i in icons),icons
    await cdp.click('.st-key-history_more [data-testid=stPopoverButton]')
    await cdp.wait_for('!!'+more+' && '+more+'.querySelectorAll("[data-history-card]").length===95')
    await cdp.wait_for('!!'+more+'.querySelector(".st-key-history_clear_footer button")')
    assert await cdp.evaluate('!!'+more+'.querySelector(".st-key-history_clear_footer button") && !document.querySelector(".st-key-global_history .st-key-history_clear_footer")')
    navigation = 'label=>Array.from(document.querySelectorAll(".st-key-top_navigation label")).find(e=>e.textContent.includes(label))'
    await cdp.evaluate('('+navigation+')("年度").click()')
    history_closed='!'+more
    await cdp.wait_for('location.search.includes("view=statistics") && '+history_closed)
    await cdp.click('.st-key-history_more [data-testid=stPopoverButton]')
    await cdp.wait_for('!!'+more)
    await cdp.evaluate('('+navigation+')("回測工作區").click()')
    await cdp.wait_for('!!document.querySelector(".st-key-workspace_left") && '+history_closed)
    await cdp.click('.st-key-history_more [data-testid=stPopoverButton]')
    await cdp.wait_for('!!'+more+'?.querySelector("[data-history-card]")')
    editor = 'Array.from(document.querySelectorAll("iframe")).find(f=>f.getBoundingClientRect().width>0 && f.contentWindow.__backtestEditorId)'
    await cdp.wait_for('!!'+editor)
    await cdp.evaluate(editor+'.contentWindow.ace.edit("editor").focus()')
    await cdp.wait_for(history_closed)
    await cdp.click('.st-key-history_more [data-testid=stPopoverButton]')
    await cdp.wait_for('!!'+more+'?.querySelector("[data-history-card]")')
    chosen=await cdp.evaluate('(()=>{const card='+more+'.querySelectorAll("[data-history-card]")[1],item=card.__summaryItem;card.click();return {id:item.id,profit:item.rows.find(r=>r[0]==="TotalProfit")[1]}})()')
    await cdp.wait_for('document.querySelector(".st-key-metric_TotalProfit [data-testid=stMetricValue]").textContent.trim()==='+json.dumps(chosen['profit']))
    await cdp.call('Page.reload')
    await cdp.wait_for(main+'.querySelectorAll("[data-history-card]").length===5 && document.querySelector(".st-key-metric_TotalProfit [data-testid=stMetricValue]").textContent.trim()==='+json.dumps(chosen['profit']))
    await cdp.click('.st-key-history_more [data-testid=stPopoverButton]')
    await cdp.wait_for('!!'+more+'?.querySelector("[data-history-record-action]")')
    await cdp.evaluate('Array.from('+more+'.querySelectorAll("[data-history-card]")).find(c=>c.__summaryItem.id==='+json.dumps(chosen['id'])+').parentElement.querySelector("[data-history-record-action]").click()')
    await cdp.wait_for(main+'.querySelector("[data-history-record=true]")?.__summaryItem.id==='+json.dumps(chosen['id']))
    assert await cdp.evaluate(main+'.querySelectorAll("[data-history-card]").length===5')
    screenshot=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
    (output/'compact-history.png').write_bytes(base64.b64decode(screenshot['data']))
    if not await cdp.evaluate('!!'+more):
        await cdp.click('.st-key-history_more [data-testid=stPopoverButton]')
    await cdp.wait_for('!!'+more+'?.querySelector(".st-key-history_clear_footer button")')
    await cdp.evaluate(more+'.querySelector(".st-key-history_clear_footer button").click()')
    await cdp.wait_for('!'+more+' && '+main+'.querySelectorAll("[data-history-card]").length===1 && '+main+'.querySelector("[data-history-card]").__summaryItem.id==='+json.dumps(chosen['id']))
    await cdp.call('Emulation.setDeviceMetricsOverride',width=390,height=900,deviceScaleFactor=1,mobile=False)
    await cdp.wait_for('document.documentElement.scrollWidth<=innerWidth')
    print('Compact history: layout, selection/F5, manual Benchmark, and closing the menu on navigation, editor focus, and clear passed:',row)


async def self_check_editor_persistence(cdp, strategy):
    """A saved strategy plus local view state must survive a new browser tab."""
    body = ('    value = 88\n    def first(self):\n        if True:\n            for i in range(3):\n'
            '                marker = i\n        return 1\n\n    def second(self):\n' +
            ''.join(f'        marker_{i} = {i}\n' for i in range(180))+'        return marker_179\n')
    strategy.write_text(''.join('class '+name+':\n'+body+'\n' for name in
        ['ExamineOpen','RaisePosition','StopLoss','StopProfit','StrategyConfig']),encoding='utf-8')
    await cdp.call('Page.navigate',url='about:blank')
    await cdp.wait_for('location.href==="about:blank"')
    await cdp.call('Emulation.setDeviceMetricsOverride',width=1440,height=1200,deviceScaleFactor=1,mobile=False)
    await cdp.call('Page.navigate',url='http://127.0.0.1:18502/?studio=1')
    frame='Array.from(document.querySelectorAll("iframe")).find(f=>f.getBoundingClientRect().width>0 && f.contentWindow.__backtestEditorId)'
    editor=frame+'.contentWindow.ace.edit("editor")'
    active='document.querySelector(".st-key-strategy_tabs [role=tab][aria-selected=true]")?.textContent.trim()'
    async def select(name):
        await cdp.wait_for('!!document.querySelector(".st-key-strategy_tabs [role=tab]")')
        await cdp.wait_for('typeof window.__backtestExecutionMode==="string"')
        # Isolate tab restoration from scrolling up to the tab bar: with one
        # scrollbar, scrollIntoView intentionally changes the code viewport too.
        await cdp.evaluate('Array.from(document.querySelectorAll(".st-key-strategy_tabs [role=tab]")).find(b=>b.textContent.trim()==='+json.dumps(name)+').click()')
        await asyncio.sleep(.3)
        await cdp.wait_for(active+'==='+json.dumps(name)+' && '+editor+'.getValue().includes("marker_179")')
    async def snapshot():
        return await cdp.evaluate('(()=>{const e='+editor+';const fold=f=>({start:f.start,end:f.end,children:f.subFolds.map(fold)});return {folds:e.session.getAllFolds().map(fold),selection:e.selection.toJSON(),top:e.session.getScrollTop(),left:e.session.getScrollLeft()}})()')
    async def verify(expected):
        try:
            await cdp.wait_for('!!'+frame+' && '+editor+'.session.getScrollTop()>'+str(expected['top']-2))
        except AssertionError:
            print('Editor memory mismatch:',await snapshot(), 'expected:',expected, flush=True)
            raise
        current=await snapshot()
        assert current['folds']==expected['folds'], (current['folds'],expected['folds'])
        for key in ['start','end']:
            assert current['selection'][key]==expected['selection'][key], (current['selection'],expected['selection'])
        if expected['selection']['start']!=expected['selection']['end']:
            assert current['selection']['isBackwards']==expected['selection']['isBackwards']
        assert abs(current['top']-expected['top'])<2, (current['top'],expected['top'])
    await select('StopLoss')
    assert await cdp.evaluate('(()=>{const d='+frame+'.contentDocument;return ["expand-top","expand"].every(id=>d.getElementById(id).textContent.trim()==="⤢" && d.getElementById(id).hasAttribute("aria-label"))})()')
    await cdp.evaluate('(()=>{const e='+editor+';e.session.unfold();e.session.addFold(" … ",e.session.getFoldWidgetRange(4));e.session.addFold(" … ",e.session.getFoldWidgetRange(3));e.session.insert({row:e.session.getLength()-1,column:e.session.getLine(e.session.getLength()-1).length},"\\n    persisted_marker = 123\\n");e.gotoLine(130,8,true);e.session.setScrollTop(1000)})()')
    await asyncio.sleep(.25)
    expected=await snapshot()
    assert len(expected['folds'])==1 and len(expected['folds'][0]['children'])==1
    await cdp.call('Page.reload')
    await cdp.wait_for(active+'==="StopLoss" && '+editor+'.getValue().includes("persisted_marker")')
    await verify(expected)
    # Save the draft, then a genuinely new tab has no session undo/draft storage.
    await cdp.evaluate(editor+'.focus()')
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',modifiers=2,key='s',code='KeyS',windowsVirtualKeyCode=83)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',modifiers=2,key='s',code='KeyS',windowsVirtualKeyCode=83)
    await cdp.wait_for('document.querySelector(".studio-editor-status")?.textContent.includes("\u5df2\u5132\u5b58") && document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
    assert 'persisted_marker' in strategy.read_text(encoding='utf-8')
    await select('RaisePosition')
    await cdp.evaluate('(()=>{const s='+frame+'.contentDocument.getElementById("fold-level");s.value="2";s.dispatchEvent(new Event("change"));})()')
    await cdp.evaluate(editor+'.gotoLine(2,7,true)')
    await asyncio.sleep(.2)
    other=await snapshot()
    assert len(other['folds'])==2
    await select('StopLoss')
    await verify(expected)
    for button in ['expand-top','expand']:
        await cdp.evaluate(frame+'.contentDocument.getElementById('+json.dumps(button)+').click()')
        await cdp.wait_for('!!document.querySelector("[data-editor-window]")')
        assert await cdp.evaluate('document.querySelector("[data-editor-window-title]").textContent===""')
        assert await cdp.evaluate('getComputedStyle(document.querySelector("[data-floating-editor-tab][aria-selected=true]")).backgroundColor==="rgb(214, 166, 109)"')
        assert await cdp.evaluate('document.querySelectorAll("[data-floating-editor-tab]").length===5')
        if button=='expand-top':
            bounds=await cdp.evaluate('document.querySelector("[data-editor-window]").getBoundingClientRect().toJSON()')
            for name in ['ExamineOpen','RaisePosition','StopLoss','StopProfit','StrategyConfig']:
                await cdp.click('[data-floating-editor-tab='+name+']')
                await cdp.wait_for('document.querySelector("[data-floating-editor-tab='+name+']").getAttribute("aria-selected")==="true" && '+active+'==='+json.dumps(name)+' && '+frame+'.contentDocument.getElementById("label").textContent==='+json.dumps(name))
                assert await cdp.evaluate('document.querySelectorAll("[data-editor-window]").length===1')
                now=await cdp.evaluate('document.querySelector("[data-editor-window]").getBoundingClientRect().toJSON()')
                assert all(abs(now[key]-bounds[key])<2 for key in ['left','top','width','height'])
                if name=='ExamineOpen':
                    await cdp.evaluate(editor+'.session.markUndoGroup();'+editor+'.session.insert({row:1,column:'+editor+'.session.getLine(1).length}," # floating edit");'+editor+'.session.markUndoGroup()')
                elif name=='RaisePosition':
                    await verify(other)
                elif name=='StopLoss':
                    await verify(expected)
            await cdp.click('[data-floating-editor-tab=ExamineOpen]')
            await cdp.wait_for(frame+'.contentDocument.getElementById("label").textContent==="ExamineOpen"')
            assert await cdp.evaluate(editor+'.getValue().includes("floating edit")')
            await cdp.evaluate(editor+'.undo()')
            assert not await cdp.evaluate(editor+'.getValue().includes("floating edit")')
            await cdp.evaluate(editor+'.redo()')
            assert await cdp.evaluate(editor+'.getValue().includes("floating edit")')
            await cdp.evaluate(editor+'.focus()')
            await cdp.call('Input.dispatchKeyEvent',type='keyDown',modifiers=2,key='s',code='KeyS',windowsVirtualKeyCode=83)
            await cdp.call('Input.dispatchKeyEvent',type='keyUp',modifiers=2,key='s',code='KeyS',windowsVirtualKeyCode=83)
            await cdp.wait_for('document.querySelector(".studio-editor-status")?.textContent.includes("\u5df2\u5132\u5b58") && !!document.querySelector("[data-editor-window]")')
            assert 'floating edit' in strategy.read_text(encoding='utf-8')
            await cdp.click('[data-floating-editor-tab=StopLoss]')
            await cdp.wait_for(frame+'.contentDocument.getElementById("label").textContent==="StopLoss"')
        await cdp.evaluate(frame+'.contentDocument.dispatchEvent(new KeyboardEvent("keydown",{key:"Escape",bubbles:true}))')
        await cdp.wait_for('!document.querySelector("[data-editor-window]")')
    await cdp.evaluate(editor+'.session.insert({row:0,column:0},"# unsaved reopen draft\\n")')
    await asyncio.sleep(.2)
    expected=await snapshot()
    assert 'unsaved reopen draft' not in strategy.read_text(encoding='utf-8')
    old_target=(await cdp.call('Target.getTargetInfo'))['targetInfo']['targetId']
    new_target=(await cdp.call('Target.createTarget',url='about:blank'))['targetId']
    pages=json.load(urllib.request.urlopen('http://127.0.0.1:19225/json',timeout=2))
    page=next(p for p in pages if p['id']==new_target)
    fresh=CDP(await websocket_connect(page['webSocketDebuggerUrl']))
    await fresh.call('Page.enable')
    await fresh.call('Target.closeTarget',targetId=old_target)
    cdp.socket.close();cdp.socket=fresh.socket;cdp.number=fresh.number
    await cdp.call('Emulation.setDeviceMetricsOverride',width=1440,height=1200,deviceScaleFactor=1,mobile=False)
    await cdp.call('Page.navigate',url='http://127.0.0.1:18502/?studio=1')
    await cdp.wait_for(active+'==="StopLoss" && '+editor+'.getValue().includes("persisted_marker")')
    assert await cdp.evaluate(editor+'.getValue().includes("unsaved reopen draft")')
    await verify(expected)
    await select('RaisePosition')
    await verify(other)
    print('Editor persistence: five floating tabs retain independent drafts/undo/folds/cursor/scroll and geometry; both icons, Ctrl+S, Esc, F5 and reopening passed')


async def check_indicator_persistence(cdp, output):
    async def navigate(name):
        await cdp.evaluate('Array.from(document.querySelectorAll(".st-key-top_navigation label")).find(e=>e.textContent.trim()==='+json.dumps(name)+').click()')
        topic = 'trades' if 'KBar' in name else 'workspace'
        await cdp.wait_for('new URLSearchParams(location.search).get("view")==='+json.dumps(topic))
        old_panel = 'workspace_left' if topic == 'trades' else 'trade_panel'
        await cdp.wait_for('!document.querySelector(".st-key-'+old_panel+'")')
    field='document.querySelector(".st-key-kbar_line_indicators")'
    graph='document.querySelector(".st-key-kbar_figure .js-plotly-plot")'
    async def selected():
        await cdp.wait_for(field+'?.textContent.includes("ATR") && Array.from(document.querySelectorAll(".st-key-kbar_panel .js-plotly-plot")).some(g=>g._fullData?.some(t=>t.name==="ATR"))')
    await navigate('回測交易分析')
    await cdp.wait_for(graph+'?._fullData?.length>=2')
    assert await cdp.evaluate('!'+graph+'._fullData.some(t=>t.name==="ATR")')
    assert await cdp.evaluate('(()=>{const g='+graph+';return g._fullData[0].xaxis===g._fullData[1].xaxis&&g._fullLayout.yaxis2.overlaying==="y"})()')
    await cdp.click('.st-key-kbar_line_indicators [data-baseweb=select]')
    await cdp.click_element('Array.from(document.querySelectorAll("[role=option]")).find(e=>e.textContent.trim()==="ATR")')
    await selected()
    assert await cdp.evaluate('Array.from(document.querySelectorAll(".st-key-kbar_panel .js-plotly-plot")).every(g=>g._fullLayout.xaxis.showticklabels&&g.querySelectorAll(".xaxislayer-above .xtick").length>0)')
    await cdp.evaluate('document.querySelector(".st-key-kbar_panel h3").click()')
    table='document.querySelector(".st-key-trade_panel iframe").contentDocument'
    await cdp.wait_for(table+'.querySelectorAll("tbody tr").length>1')
    await cdp.evaluate(table+'.querySelector("tbody tr").click()')
    await cdp.wait_for(graph+'?._fullData?.some(t=>t.name.includes("進場"))')
    await selected()
    await cdp.click_element('Array.from(document.querySelectorAll(".st-key-trade_panel button")).find(e=>e.textContent.trim()==="顯示全部 K 線／清除選取")')
    await cdp.wait_for('!'+graph+'?._fullData?.some(t=>t.name.includes("進場"))')
    await selected()
    await cdp.wait_for(table+'.querySelectorAll("tbody tr").length>1')
    await cdp.evaluate(table+'.querySelectorAll("tbody tr")[1].click()')
    await cdp.wait_for('document.querySelector(".st-key-trade_panel").textContent.includes("已選取 1 筆交易：1")')
    await selected()
    await navigate('回測工作區與績效')
    await cdp.wait_for('!!document.querySelector(".st-key-workspace_left")')
    await navigate('回測交易分析')
    await selected()
    await cdp.wait_for(table+'.querySelectorAll("tbody tr").length>1')
    await cdp.wait_for(table+'.querySelectorAll("tbody tr[aria-selected=true]").length===1')
    await cdp.wait_for(graph+'?._fullData?.some(t=>t.name.includes("進場"))')
    assert await cdp.evaluate(table+'.querySelector("tbody tr[aria-selected=true]").dataset.row==="1"')
    await cdp.evaluate('window.__indicatorReloadGuard=true')
    await cdp.call('Page.reload')
    await cdp.wait_for('window.__indicatorReloadGuard===undefined')
    await selected()
    await cdp.wait_for(table+'.querySelectorAll("tbody tr[aria-selected=true]").length===1')
    await cdp.wait_for(graph+'?._fullData?.some(t=>t.name.includes("進場"))')
    await cdp.call('Page.navigate',url='about:blank')
    await cdp.wait_for('location.href==="about:blank"')
    await cdp.call('Page.navigate',url='http://127.0.0.1:18502/?studio=1')
    await selected()
    await cdp.wait_for(table+'.querySelector("tbody tr[aria-selected=true]")?.dataset.row==="1"')
    await cdp.wait_for(graph+'?._fullData?.some(t=>t.name.includes("進場"))')
    await cdp.click('.st-key-clear_line_indicators button')
    await cdp.wait_for('!!'+graph+'?._fullData && !'+graph+'._fullData.some(t=>t.name==="ATR")')
    await cdp.call('Page.reload')
    await cdp.wait_for('!!'+graph+'?._fullData && !'+graph+'._fullData.some(t=>t.name==="ATR")')
    for panel, column in [('trade_panel','close_Time'),('kbar_panel','Time')]:
        root='document.querySelector(".st-key-'+panel+'")'
        await cdp.evaluate('Array.from('+root+'.querySelectorAll("summary")).find(e=>e.textContent.includes("欄位條件篩選")).click()')
        select='Array.from('+root+'.querySelectorAll("[data-testid=stSelectbox]")).find(e=>e.textContent.includes("條件 1 欄位")).querySelector("[data-baseweb=select]")'
        await cdp.click_element(select)
        await cdp.click_element('Array.from(document.querySelectorAll("[role=option]")).find(e=>e.textContent.trim()==='+json.dumps(column)+')')
        await cdp.wait_for(root+'.querySelectorAll(".studio-filter-calendar-button").length===1')
        op='Array.from('+root+'.querySelectorAll("[data-testid=stSelectbox]")).find(e=>e.textContent.includes("運算子")).querySelector("[data-baseweb=select]")'
        await cdp.click_element(op)
        await cdp.click_element('Array.from(document.querySelectorAll("[role=option]")).find(e=>e.textContent.trim()==="介於")')
        await cdp.wait_for(root+'.querySelectorAll(".studio-filter-calendar-button").length===2')
        await cdp.wait_for(root+'.querySelectorAll("[class*=st-key-filter_row_] [data-testid=stTextInput] input:not([type=date])").length===2')
        dates=root+'.querySelectorAll("[class*=st-key-datetime_filter_] input:not([type=date])")'
        assert await cdp.evaluate('(()=>{const a='+dates+'[0].getBoundingClientRect(),b='+dates+'[1].getBoundingClientRect();return Math.abs(a.top-b.top)<2&&a.right<b.left})()')
        await cdp.click_element(root+'.querySelector(".studio-filter-calendar-button")')
        await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
        await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Escape',code='Escape',windowsVirtualKeyCode=27)
        for index, date in enumerate(['2026-01-01','2026-01-02']):
            runs=await cdp.evaluate('Number(document.querySelector("[data-qa-runs]").dataset.qaRuns)')
            await cdp.evaluate('(()=>{const p='+root+'.querySelectorAll(".studio-filter-calendar-native")['+str(index)+'];p.value='+json.dumps(date)+';p.dispatchEvent(new Event("change",{bubbles:true}));})()')
            await cdp.wait_for('Number(document.querySelector("[data-qa-runs]").dataset.qaRuns)>'+str(runs))
            await cdp.wait_for(dates+'['+str(index)+'].value==='+json.dumps(date))
        assert await cdp.evaluate(root+'.querySelectorAll("[class*=st-key-filter_row_] [data-testid=stDateInput]").length===0')
    print('Date filters: both panels use a single timestamp field with inline native calendar; picker changes commit to filters; selected trade and chart markers restored after topic switching')
    print('Indicators: empty default; OHLC/volume overlay; trade select/clear/reselect, topic changes, F5 and bare-URL reopening retain choices; explicit clear persists')


async def check_split_first_paint(cdp, output):
    await cdp.wait_for('!!document.querySelector("[data-layout=workspace][data-resize-kind=center]")')
    dimensions=await cdp.evaluate('(()=>{const g=document.querySelector("[data-resizable-layout=workspace]"),c=g.querySelector(":scope>[data-testid=stColumn]");return {width:g.clientWidth,left:c.getBoundingClientRect().width}})()')
    await cdp.drag('[data-layout=workspace][data-resize-kind=center]',(dimensions['width']-24)*.61-dimensions['left'])
    saved=await cdp.evaluate('JSON.parse(localStorage.getItem("backtester-panels-v2:workspace")).ratio')
    assert abs(saved-.61)<.005, saved
    await cdp.evaluate('localStorage.setItem("backtester-panels-v2:statistics",JSON.stringify({ratio:.44}));localStorage.setItem("backtester-panels-v2:trades",JSON.stringify({ratio:.57}))')
    script='''(()=>{window.__splitPaintFrames=[];const keys={workspace:'workspace_left',statistics:'statistics_left',trades:'trade_panel'};
      function sample(){for(const [id,key] of Object.entries(keys)){const node=document.querySelector('.st-key-'+key),left=node?.closest('[data-testid=stColumn]'),group=left?.parentElement;
        if(group&&getComputedStyle(group).visibility!=='hidden'&&innerWidth>=780&&group.querySelectorAll(':scope>[data-testid=stColumn]').length===2){const r=group.getBoundingClientRect(),c=left.getBoundingClientRect();if(r.width>24&&c.width>0)window.__splitPaintFrames.push({id,ratio:c.width/(r.width-24),t:performance.now()});}}
        if(window.__splitPaintFrames.length<2000)requestAnimationFrame(sample);}
      requestAnimationFrame(sample);})()'''
    await cdp.call('Page.addScriptToEvaluateOnNewDocument',source=script)
    results=[]
    async def verify(id,ratio):
        await cdp.wait_for('document.querySelectorAll("[data-resizable-layout='+id+']>.studio-panel-resizer").length===1&&!!document.querySelector("[data-qa-runs]")')
        await cdp.wait_for('window.__splitPaintFrames?.filter(f=>f.id==='+json.dumps(id)+').length>=5')
        values=await cdp.evaluate('window.__splitPaintFrames.filter(f=>f.id==='+json.dumps(id)+').map(f=>f.ratio)')
        assert all(abs(value-ratio)<.006 for value in values), (id,ratio,values[:20])
        results.append(dict(layout=id,first_ratio=values[0],min_ratio=min(values),max_ratio=max(values),samples=len(values)))
    for id,ratio in [('workspace',saved),('statistics',.44),('trades',.57)]:
        await cdp.call('Page.navigate',url='http://127.0.0.1:18502/?studio=1&view='+id)
        await verify(id,ratio)
        await cdp.evaluate('window.__splitReloadGuard=true')
        await cdp.call('Page.reload')
        await cdp.wait_for('window.__splitReloadGuard===undefined')
        await verify(id,ratio)
    old_target=(await cdp.call('Target.getTargetInfo'))['targetInfo']['targetId']
    new_target=(await cdp.call('Target.createTarget',url='about:blank'))['targetId']
    pages=json.load(urllib.request.urlopen('http://127.0.0.1:19225/json',timeout=2))
    fresh=CDP(await websocket_connect(next(p for p in pages if p['id']==new_target)['webSocketDebuggerUrl']))
    await fresh.call('Page.enable')
    await fresh.call('Target.closeTarget',targetId=old_target)
    cdp.socket.close();cdp.socket=fresh.socket;cdp.number=fresh.number
    await cdp.call('Page.addScriptToEvaluateOnNewDocument',source=script)
    await cdp.call('Emulation.setDeviceMetricsOverride',width=1440,height=1200,deviceScaleFactor=1,mobile=False)
    await cdp.call('Page.navigate',url='http://127.0.0.1:18502/?studio=1')
    await verify('trades',.57)
    await cdp.check_independent_scroll('trades')
    await cdp.call('Emulation.setDeviceMetricsOverride',width=360,height=1000,deviceScaleFactor=1,mobile=False)
    await cdp.wait_for('document.querySelector("[data-resizable-layout=trades]").dataset.splitStacked==="true"')
    assert await cdp.evaluate('document.documentElement.scrollWidth<=innerWidth')
    await cdp.call('Emulation.setDeviceMetricsOverride',width=1440,height=1200,deviceScaleFactor=1,mobile=False)
    await cdp.wait_for('document.querySelector("[data-resizable-layout=trades]").dataset.splitStacked==="false"')
    (output/'split-first-paint.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print('Split first paint:',json.dumps(results),'drag persistence, all topics, F5, actual tab reopening, independent scrolling and mobile passed')


async def check_drill_performance(cdp):
    samples=[]
    for _ in range(5 if '--repeat-drill' in sys.argv else 1):
        await cdp.evaluate('Array.from(document.querySelectorAll(".st-key-top_navigation label")).find(e=>e.textContent.trim()==="年度／月份與條件統計").click()')
        reason='document.querySelector(".st-key-statistics_right iframe").contentDocument'
        await cdp.wait_for(reason+'.querySelectorAll("tbody tr").length>0')
        await cdp.wait_for('!!document.querySelector("[data-qa-started]")&&document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
        before=await cdp.evaluate('Number(document.querySelector("[data-qa-started]").dataset.qaStarted)')
        started=time.perf_counter()
        await cdp.evaluate(reason+'.querySelector("tbody tr").click()')
        await cdp.wait_for('new URLSearchParams(location.search).get("view")==="trades"')
        await cdp.wait_for('document.querySelector(".st-key-kbar_figure .js-plotly-plot")?._fullData?.length>=2')
        await cdp.wait_for('document.querySelector(".st-key-trade_panel iframe")?.contentDocument.querySelectorAll("tbody tr").length>0')
        await cdp.wait_for('Number(document.querySelector("[data-qa-started]").dataset.qaStarted)>'+str(before)+'&&document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
        passes=await cdp.evaluate('Number(document.querySelector("[data-qa-started]").dataset.qaStarted)')-before
        samples.append(round((time.perf_counter()-started)*1000,1))
        print('Condition-to-trades:',json.dumps({'elapsed_ms':samples[-1],'script_passes':passes,'fixture_history':100 if '--drill-many-history' in sys.argv else 5}))
        if '--expect-one-drill-run' in sys.argv:
            assert passes==1, passes
    print('Drill benchmark samples_ms:',samples,'warm_median_ms:',median(samples[1:] or samples))


async def check_operations_popover(cdp):
    trigger='.st-key-editor_toolbar [data-testid=stPopoverButton]'
    await cdp.click(trigger)
    await cdp.wait_for('!!document.querySelector("[data-testid=stPopoverBody]")')
    await cdp.click_element('Array.from(document.querySelectorAll("[data-testid=stPopoverBody] button")).find(b=>b.textContent.trim()==="重新初始化並回測")')
    await cdp.wait_for('!document.querySelector("[data-testid=stPopoverBody]")',timeout=1)
    await cdp.wait_for('document.querySelector(".st-key-backtest_progress").textContent.includes("載入資料")')
    await cdp.wait_for('document.querySelector("[data-qa-executions]")?.dataset.qaExecutions==="1"&&document.querySelector("[data-qa-fresh-executions]")?.dataset.qaFreshExecutions==="1"')
    await cdp.click(trigger)
    await cdp.click_element('Array.from(document.querySelectorAll("[data-testid=stPopoverBody] button")).find(b=>b.textContent.startsWith("重新載入策略腳本"))')
    await cdp.wait_for('!document.querySelector("[data-testid=stPopoverBody]")')
    assert await cdp.evaluate('document.querySelector("[data-qa-executions]").dataset.qaExecutions==="1"')
    print('Data operations: initialize submits exactly once, popover closes immediately during feature loading, progress completes; reload action closes without rerunning')


async def check_record_deltas(cdp, output):
    await cdp.choose_appearance('OLED 深色')
    await cdp.wait_for('document.querySelector("[data-studio-appearance]")?.dataset.studioAppearance==="oled"')
    await cdp.wait_for('document.querySelectorAll(".st-key-global_summary [data-testid=stMetricDelta]").length===6')
    def metric(key, selector):
        return 'document.querySelector(".st-key-metric_'+key+' '+selector+'")'
    await cdp.wait_for(metric('TotalProfit','[data-testid=stMetricDelta]')+'.textContent.trim()==="(+1)"')
    assert await cdp.evaluate('getComputedStyle('+metric('TotalProfit','[data-testid=stMetricDelta]')+').color==="rgb(214, 166, 109)"')
    await cdp.evaluate('Array.from(document.querySelectorAll("[data-history-card]")).find(e=>e.textContent.startsWith("No. 03")).click()')
    await cdp.wait_for(metric('TotalProfit','[data-testid=stMetricDelta]')+'.textContent.trim()==="(-2)"')
    expected={'TotalProfit':'(-2)','WinRate':'(+2.00%)','ProfitRatio':'(0.00)','TotalTrade':'(+2)','LossBelowThreshold':'(+2)','DrawdownEpisodes':'(-1)'}
    colors=await cdp.evaluate('(()=>{const colors={};for(const name of ["up","down","foreground"]){const e=document.createElement("span");e.style.color="var(--studio-"+name+")";document.body.append(e);colors[name]=getComputedStyle(e).color;e.remove();}return colors})()')
    for key, text in expected.items():
        delta=metric(key,'[data-testid=stMetricDelta]')
        await cdp.wait_for(delta+'.textContent.trim()==='+json.dumps(text))
        color=colors['down'] if text.startswith('(+') else colors['up'] if text.startswith('(-') else colors['foreground']
        assert await cdp.evaluate('getComputedStyle('+delta+').color==='+json.dumps(color)), key
        ratio=await cdp.evaluate('parseFloat(getComputedStyle('+delta+').fontSize)/parseFloat(getComputedStyle('+metric(key,'[data-testid=stMetricValue]')+').fontSize)')
        assert abs(ratio-.85)<.01, (key,ratio)
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    frame='Array.from(document.querySelectorAll("iframe")).find(f=>f.getBoundingClientRect().width>0&&f.contentWindow.__backtestEditorId)'
    await cdp.evaluate(frame+'.contentDocument.getElementById("expand").click()')
    await cdp.wait_for('document.querySelectorAll("[data-editor-delta]").length===6')
    assert await cdp.evaluate('document.querySelector("[data-editor-delta=TotalProfit]").textContent.trim()==="(+1)"')
    ratio=await cdp.evaluate('parseFloat(getComputedStyle(document.querySelector("[data-editor-delta=TotalProfit]")).fontSize)/parseFloat(getComputedStyle(document.querySelector("[data-editor-metric=TotalProfit] strong")).fontSize)')
    assert abs(ratio-.85)<.01, ratio
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.wait_for('!document.querySelector("[data-editor-window]")')
    screenshot=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
    (output/'record-deltas-oled.png').write_bytes(base64.b64decode(screenshot['data']))
    await cdp.click('.st-key-history_mode label[data-baseweb=checkbox]')
    await cdp.wait_for(metric('TotalProfit','[data-testid=stMetricValue]')+'.textContent.trim()==="9,000"')
    await cdp.wait_for('document.querySelectorAll(".st-key-global_summary [data-testid=stMetricDelta]").length===0')
    await cdp.evaluate(frame+'.contentDocument.getElementById("expand").click()')
    await cdp.wait_for('document.querySelectorAll("[data-editor-metric]").length===6')
    assert await cdp.evaluate('document.querySelectorAll("[data-editor-delta]").length===0')
    print('Single-record mode: all six native and floating deltas hidden')
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.click('.st-key-history_mode label[data-baseweb=checkbox]')
    await cdp.wait_for('!!Array.from(document.querySelectorAll("[data-history-card]")).find(e=>e.textContent.startsWith("No. 03"))')
    await cdp.evaluate('Array.from(document.querySelectorAll("[data-history-card]")).find(e=>e.textContent.startsWith("No. 03")).click()')
    await cdp.wait_for(metric('TotalProfit','[data-testid=stMetricValue]')+'.textContent.trim()==="476,501"')
    await cdp.evaluate('Array.from(document.querySelectorAll("[data-history-card]")).find(e=>e.textContent.startsWith("No. 03")).parentElement.querySelector("[data-history-record-action]").click()')
    await cdp.wait_for('document.querySelector("[data-history-card]").textContent.includes("476,501")&&document.querySelector("[data-history-card]").textContent.startsWith("Benchmark")')
    assert await cdp.evaluate('Array.from(document.querySelectorAll("[data-history-card]")).filter(e=>getComputedStyle(e).backgroundColor==="rgb(214, 166, 109)").length===1')
    await cdp.wait_for(metric('TotalProfit','[data-testid=stMetricDelta]')+'.textContent.trim()==="(-2)"')
    sizes=await cdp.evaluate('Array.from(document.querySelector("[data-history-card]").parentElement.querySelectorAll(".studio-history-action")).map(e=>({width:parseFloat(getComputedStyle(e).width),height:parseFloat(getComputedStyle(e).height),right:e.getBoundingClientRect().right}))')
    assert len(sizes)==3 and all(abs(s['width']/s['height']-1)<.01 for s in sizes),sizes
    assert sizes[0]['right']<sizes[1]['right']<sizes[2]['right'],sizes
    await cdp.call('Page.reload')
    await cdp.wait_for('document.querySelector("[data-history-card]")?.textContent.includes("476,501")&&document.querySelector("[data-history-card]")?.dataset.historyRecord==="true"')
    print('Manual star: non-maximum promoted to Benchmark, predecessor delta retained, three compact actions ordered delete/pin/star, designation survives reload')
    print('Record deltas: all six metrics match the marked maximum; increase/red, decrease/green, unchanged/neutral, record/orange; 85% native/floating type and per-mode baselines passed')


async def check_trade_selection_persistence(cdp):
    table='document.querySelector(".st-key-trade_panel iframe").contentDocument'
    graph='document.querySelector(".st-key-kbar_figure .js-plotly-plot")'
    profit='document.querySelector(".st-key-metric_TotalProfit [data-testid=stMetricValue]")?.textContent.trim()'
    async def navigate(name):
        await cdp.evaluate('Array.from(document.querySelectorAll(".st-key-top_navigation label")).find(e=>e.textContent.trim()==='+json.dumps(name)+').click()')
        expected='trades' if 'KBar' in name else 'statistics' if '年度' in name else 'workspace'
        await cdp.wait_for('new URLSearchParams(location.search).get("view")==='+json.dumps(expected))
        await cdp.wait_for('!!document.querySelector("[data-qa-runs]")&&document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
    async def verify(rows):
        await cdp.wait_for(table+'.querySelectorAll("tbody tr").length>2')
        await cdp.wait_for('JSON.stringify(Array.from('+table+'.querySelectorAll("tbody tr[aria-selected=true]")).map(e=>Number(e.dataset.row)))==='+json.dumps(json.dumps(rows,separators=(',',':'))))
        await cdp.wait_for(graph+'?._fullData?.filter(t=>t.name.includes("進場")).length==='+str(len(rows)))
        assert await cdp.evaluate(profit+'==="476,501"')

    await navigate('回測交易分析')
    await cdp.wait_for('document.querySelectorAll("[data-history-card]").length===5')
    await cdp.evaluate('Array.from(document.querySelectorAll("[data-history-card]")).find(e=>e.textContent.startsWith("No. 03")).click()')
    await cdp.wait_for(profit+'==="476,501"')
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.wait_for(table+'.querySelectorAll("tbody tr").length>2')
    await cdp.evaluate('(()=>{'+table+'.querySelector("tbody tr[data-row=\\"1\\"]").click();Array.from(document.querySelectorAll(".st-key-top_navigation label")).find(e=>e.textContent.trim()==="回測工作區與績效").click();})()')
    await cdp.wait_for('new URLSearchParams(location.search).get("view")==="workspace"')
    await cdp.wait_for('!document.querySelector(".st-key-trade_panel")')
    await navigate('回測交易分析')
    await verify([1])
    for name in ['年度／月份與條件統計','回測工作區與績效']:
        await navigate(name)
        await navigate('回測交易分析')
        await verify([1])
    await cdp.evaluate('(()=>{const d='+table+';d.querySelector("tbody tr[data-row=\\"0\\"]").click();d.querySelector("tbody tr[data-row=\\"2\\"]").click();})()')
    await verify([0,1,2])
    await cdp.evaluate('window.__tradeReloadGuard=true')
    await cdp.call('Page.reload')
    await cdp.wait_for('window.__tradeReloadGuard===undefined')
    await verify([0,1,2])
    old_target=(await cdp.call('Target.getTargetInfo'))['targetInfo']['targetId']
    new_target=(await cdp.call('Target.createTarget',url='about:blank'))['targetId']
    pages=json.load(urllib.request.urlopen('http://127.0.0.1:19225/json',timeout=2))
    fresh=CDP(await websocket_connect(next(p for p in pages if p['id']==new_target)['webSocketDebuggerUrl']))
    await fresh.call('Page.enable')
    await fresh.call('Target.closeTarget',targetId=old_target)
    cdp.socket.close();cdp.socket=fresh.socket;cdp.number=fresh.number
    await cdp.call('Emulation.setDeviceMetricsOverride',width=1440,height=1200,deviceScaleFactor=1,mobile=False)
    await cdp.call('Page.navigate',url='http://127.0.0.1:18502/?studio=1')
    await verify([0,1,2])
    await cdp.click_element('Array.from(document.querySelectorAll(".st-key-trade_panel button")).find(e=>e.textContent.trim()==="顯示全部 K 線／清除選取")')
    await verify([])
    await cdp.evaluate('window.__tradeReloadGuard=true')
    await cdp.call('Page.reload')
    await cdp.wait_for('window.__tradeReloadGuard===undefined')
    await verify([])
    print('Trade selection: immediate navigation, both topics, multi-select, F5, closing the actual tab and opening a new tab preserve an older backtest and exact trade markers; explicit clear stays cleared')


async def check_chart_settings(cdp):
    root='document.querySelector(".st-key-kbar_panel")'
    table='document.querySelector(".st-key-trade_panel iframe").contentDocument'

    async def navigate(name):
        await cdp.evaluate('Array.from(document.querySelectorAll(".st-key-top_navigation label")).find(e=>e.textContent.trim()==='+json.dumps(name)+').click()')
        await cdp.wait_for('new URLSearchParams(location.search).get("view")==='+json.dumps('trades' if 'KBar' in name else 'workspace'))
        await cdp.wait_for('!document.querySelector(".st-key-'+('workspace_left' if 'KBar' in name else 'trade_panel')+'")')

    def control(kind, label):
        field = 'Array.from('+root+'.querySelectorAll("input")).find(e=>e.getAttribute("aria-label")?.includes('+json.dumps(label)+'))'
        if kind == 'stSelectbox':
            return field+'?.closest("[data-baseweb=select]")?.parentElement'
        return field+('?.parentElement.parentElement' if kind == 'stCheckbox' else '?.parentElement')

    async def fill(element, value):
        runs=await cdp.evaluate('Number(document.querySelector("[data-qa-runs]").dataset.qaRuns)')
        await open_settings()
        await cdp.click_element(element)
        await cdp.call('Input.dispatchKeyEvent',type='keyDown',modifiers=2,key='a',code='KeyA',windowsVirtualKeyCode=65)
        await cdp.call('Input.dispatchKeyEvent',type='keyUp',modifiers=2,key='a',code='KeyA',windowsVirtualKeyCode=65)
        await cdp.call('Input.insertText',text=value)
        await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Enter',code='Enter',windowsVirtualKeyCode=13)
        await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Enter',code='Enter',windowsVirtualKeyCode=13)
        await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Tab',code='Tab',windowsVirtualKeyCode=9)
        await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Tab',code='Tab',windowsVirtualKeyCode=9)
        await cdp.wait_for('Number(document.querySelector("[data-qa-runs]").dataset.qaRuns)>'+str(runs))
        await cdp.wait_for('(()=>{const e='+element+';return e.type==="number"?Number(e.value)==='+json.dumps(float(value))+':e.value==='+json.dumps(value)+'})()')
        await cdp.wait_for('document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')

    async def choose(label, option):
        await cdp.click_element(control('stSelectbox',label)+'.querySelector("[data-baseweb=select]")')
        await cdp.click_element('Array.from(document.querySelectorAll("[role=option]")).find(e=>e.textContent.trim()==='+json.dumps(option)+')')

    async def open_settings():
        await cdp.wait_for('!!document.querySelector("[data-qa-runs]")&&document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
        await cdp.evaluate('(()=>{const s=Array.from('+root+'.querySelectorAll("summary")).find(e=>e.textContent.includes("圖表設定"));if(!s.parentElement.open)s.click();})()')
        await cdp.wait_for('Array.from('+root+'.querySelectorAll("summary")).find(e=>e.textContent.includes("圖表設定"))?.parentElement.open===true')

    async def assert_settings():
        await cdp.wait_for(control('stNumberInput','最多顯示 K 棒數')+'?.querySelector("input").value==="9000"')
        await cdp.wait_for('Number('+control('stNumberInput','價格 Y 軸下方留白')+'?.querySelector("input").value)===80.5')
        assert not await cdp.evaluate(control('stCheckbox','壓縮休市時間')+'.querySelector("input").checked')
        assert not await cdp.evaluate(control('stCheckbox','依選取交易定位')+'.querySelector("input").checked')
        assert await cdp.evaluate('Array.from('+root+'.querySelectorAll("input[type=radio]:checked")).some(e=>e.closest("label").textContent.trim()==="近3個月")')
        await cdp.wait_for(control('stTextInput','條件值')+'?.querySelector("input").value==="2"')

    await navigate('回測交易分析')
    await cdp.wait_for(table+'.querySelectorAll("tbody tr").length>1')
    runs=await cdp.evaluate('Number(document.querySelector("[data-qa-runs]").dataset.qaRuns)')
    await cdp.evaluate(table+'.querySelectorAll("tbody tr")[1].click()')
    await cdp.wait_for('Number(document.querySelector("[data-qa-runs]").dataset.qaRuns)>'+str(runs))
    await cdp.wait_for('document.querySelector(".st-key-trade_panel").textContent.includes("已選取 1 筆交易：1")')
    await open_settings()
    await cdp.wait_for('!!('+control('stNumberInput','進出場前後 K 棒數')+'?.querySelector("input"))')
    await fill(control('stNumberInput','進出場前後 K 棒數')+'.querySelector("input")','250')
    await fill(control('stNumberInput','最多顯示 K 棒數')+'.querySelector("input")','9000')
    await fill(control('stNumberInput','價格 Y 軸下方留白')+'.querySelector("input")','80.5')
    await cdp.click_element(control('stCheckbox','壓縮休市時間')+'.querySelector("label")')
    await cdp.click_element(control('stCheckbox','依選取交易定位')+'.querySelector("label")')
    await cdp.wait_for(root+'.textContent.includes("瀏覽期間")')
    await cdp.click_element('Array.from('+root+'.querySelectorAll("label")).find(e=>e.textContent.trim()==="近3個月")')
    await cdp.evaluate('Array.from('+root+'.querySelectorAll("summary")).find(e=>e.textContent.includes("欄位條件篩選")).click()')
    await choose('條件 1 欄位','ATR')
    await choose('運算子','大於')
    await fill(control('stTextInput','條件值')+'.querySelector("input")','2')
    await assert_settings()
    await navigate('回測工作區與績效')
    await navigate('回測交易分析')
    await open_settings()
    await assert_settings()
    await cdp.evaluate('window.__chartReloadGuard=true')
    await cdp.call('Page.reload')
    await cdp.wait_for('window.__chartReloadGuard===undefined')
    await cdp.wait_for('!!'+root)
    await open_settings()
    await assert_settings()
    await cdp.call('Page.navigate',url='about:blank')
    await cdp.wait_for('location.href==="about:blank"')
    await cdp.call('Page.navigate',url='http://127.0.0.1:18502/?studio=1')
    await cdp.wait_for('!!'+root)
    await open_settings()
    await assert_settings()
    await open_settings()
    await cdp.click_element(control('stCheckbox','依選取交易定位')+'.querySelector("label")')
    await cdp.wait_for(control('stNumberInput','進出場前後 K 棒數')+'?.querySelector("input").value==="250"')
    print('Chart settings: limit, padding, gap compression, follow trade, context and date preset survive topic switches, F5 and bare-URL reopening; KBar field condition retained')


async def check_history_clear(cdp, output):
    cards='document.querySelectorAll(".st-key-history_records [data-history-card]")'
    await cdp.wait_for(cards+'.length===5')
    assert await cdp.evaluate('(()=>{const h=document.querySelector(".st-key-history_records").getBoundingClientRect(),s=document.querySelector(".st-key-global_summary").getBoundingClientRect();return s.top-h.bottom>=10&&getComputedStyle(document.querySelector(".st-key-global_summary")).borderTopStyle==="solid"})()')
    footer='document.querySelector(".st-key-history_clear_footer")'
    button='document.querySelector(".st-key-clear_backtest_history button")'
    await cdp.evaluate(footer+'.scrollIntoView({block:"nearest"})')
    await cdp.wait_for('!!'+button)
    assert await cdp.evaluate('(()=>{const r='+button+'.getBoundingClientRect(),p='+footer+'.getBoundingClientRect();return r.height<35&&r.width<180&&Math.abs(r.top+r.height/2-p.top-p.height/2)<3})()')
    assert await cdp.evaluate('!'+button+'.hasAttribute("data-history-card") && !'+footer+'.querySelector("[data-history-delete]")')
    point=await cdp.evaluate('(()=>{const r='+button+'.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2}})()')
    await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',**point)
    await cdp.wait_for('!!document.querySelector(".studio-history-clear-tip")')
    assert await cdp.evaluate('(()=>{const t=document.querySelector(".studio-history-clear-tip"),r=t.getBoundingClientRect(),b='+button+'.getBoundingClientRect();return r.bottom<=b.top-9&&parseFloat(getComputedStyle(t).fontSize)<11.5&&r.width<260&&getComputedStyle(t).pointerEvents==="none"&&'+button+'.contains(document.elementFromPoint(b.x+b.width/2,b.y+b.height/2))})()')
    await cdp.call('Input.dispatchMouseEvent',type='mousePressed',button='left',buttons=1,clickCount=1,**point)
    await cdp.call('Input.dispatchMouseEvent',type='mouseReleased',button='left',buttons=0,clickCount=1,**point)
    await cdp.wait_for(cards+'.length===1')
    assert await cdp.evaluate(cards+'[0].textContent.includes("476,503") && '+cards+'[0].textContent.includes("Benchmark")')
    await cdp.wait_for(button+'.disabled')
    await cdp.call('Page.reload')
    await cdp.wait_for(cards+'.length===1')
    await cdp.evaluate('Array.from(document.querySelectorAll(".st-key-top_navigation label")).at(-1).click()')
    clear='document.querySelector(".st-key-clear_line_indicators button")'
    await cdp.wait_for('!!'+clear)
    assert await cdp.evaluate('(()=>{const r='+clear+'.getBoundingClientRect();return r.height<35&&r.width<180})()')
    print('History clear: compact tooltip above button, pointer-safe real click; retained highest profit and persisted after reload; compact clear buttons passed')


async def check_history_layout(cdp, output):
    await cdp.call('Page.navigate',url='http://127.0.0.1:18502/?studio=1&compare=1')
    await cdp.wait_for('document.querySelector(".st-key-history_records")?.textContent.includes("476,508")')
    await cdp.click('.st-key-open_settings_dialog button')
    await cdp.wait_for('!!document.querySelector(".st-key-history_limit_draft input")')
    await cdp.click('.st-key-history_limit_draft input')
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',modifiers=2,key='a',code='KeyA',windowsVirtualKeyCode=65)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',modifiers=2,key='a',code='KeyA',windowsVirtualKeyCode=65)
    await cdp.call('Input.insertText',text='10')
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Tab',code='Tab',windowsVirtualKeyCode=9)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Tab',code='Tab',windowsVirtualKeyCode=9)
    await cdp.click_element('Array.from(document.querySelectorAll("[role=dialog] button")).find(e=>e.textContent.trim()==="儲存")')
    await cdp.wait_for('!document.querySelector("[role=dialog] .st-key-settings_dialog_content")')
    await cdp.call('Page.navigate',url='http://127.0.0.1:18502/?studio=1&compare=1')
    cards='document.querySelectorAll(".st-key-history_records [data-history-card]")'
    await cdp.wait_for(cards+'.length===10')
    for mode, label in [('light','淺色'),('oled','OLED 深色')]:
        await cdp.choose_appearance(label)
        await cdp.wait_for('document.documentElement.dataset.studioAppearance==='+json.dumps(mode)+' || document.querySelector("[data-studio-appearance]")?.dataset.studioAppearance==='+json.dumps(mode))
        await cdp.wait_for(cards+'.length===10')
        await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',x=5,y=5)
        await cdp.evaluate('document.activeElement?.blur()')
        await cdp.evaluate('document.querySelector(".st-key-history_records").scrollTop=0')
        assert await cdp.evaluate('(()=>{const list=document.querySelector(".st-key-history_records"),r=list.getBoundingClientRect(),cards=Array.from(list.querySelectorAll("[data-history-card]"));return cards.every(c=>{const b=c.getBoundingClientRect(),p=c.querySelector("p"),t=p.getBoundingClientRect();return b.top>=r.top&&b.bottom<=r.bottom-2&&b.height<42&&t.top-b.top>=7&&b.bottom-t.bottom>=7&&p.textContent.match(/(?:No\\. \\d+|Benchmark) \\| \\d{2}\\/\\d{2} \\d{2}:\\d{2}:\\d{2} \\| [\\d,]+$/)&&!p.textContent.match(/short|long/);})})()')
        image=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
        (output/f'history-single-line-{mode}.png').write_bytes(base64.b64decode(image['data']))
        await cdp.evaluate('document.querySelector(".st-key-history_records").scrollTop=10000')
        await cdp.wait_for('(()=>{const r=document.querySelector(".st-key-history_records").getBoundingClientRect(),b=document.querySelector(".st-key-clear_backtest_history button").getBoundingClientRect();return b.bottom<=r.bottom&&b.top>=r.top})()')
    print('History layout: ten single-line cards, second row borders fully visible, padded text, seconds, footer scrolling; light/OLED passed')


async def check_settings_dialog(cdp, output):
    for mode, label in [('light', '淺色'), ('oled', 'OLED 深色')]:
        await cdp.choose_appearance(label)
        await cdp.click('.st-key-open_settings_dialog button')
        await cdp.wait_for('!!document.querySelector("[role=dialog] .st-key-settings_dialog_content")')
        box='document.querySelector("[role=dialog]:has(.st-key-settings_dialog_content)")'
        await cdp.wait_for('(()=>{const r='+box+'.getBoundingClientRect();return Math.abs(r.width/innerWidth-.94)<.01&&Math.abs(r.height/innerHeight-.92)<.01})()')
        assert await cdp.evaluate('(()=>{const r='+box+'.getBoundingClientRect();return Math.abs(r.x-innerWidth*.03)<3&&Math.abs(r.y-innerHeight*.04)<3})()')
        await cdp.wait_for('getComputedStyle('+box+').opacity==="1"')
        await cdp.wait_for('document.querySelectorAll("[data-settings-resize-edge]").length===8')
        for edge, dx, dy in [('w', 35, 0), ('e', -35, 0), ('n', 0, 25), ('s', 0, -25), ('nw', 20, 20), ('ne', -20, 20), ('sw', 20, -20), ('se', -20, -20)]:
            before = await cdp.evaluate(box+'.getBoundingClientRect().toJSON()')
            await cdp.resize_edge('[data-settings-resize-edge='+edge+']', dx, dy)
            after = await cdp.evaluate(box+'.getBoundingClientRect().toJSON()')
            assert after['width' if dx else 'height'] < before['width' if dx else 'height'] - 15, (edge, before, after)
            if len(edge)==2:
                assert after['height'] < before['height']-15, (edge, before, after)
        before = await cdp.evaluate(box+'.getBoundingClientRect().toJSON()')
        await cdp.resize_edge('[data-settings-move]', 25, 20)
        after = await cdp.evaluate(box+'.getBoundingClientRect().toJSON()')
        assert abs(after['x']-before['x']-25)<2 and abs(after['y']-before['y']-20)<2, (before, after)
        assert abs(after['width']-before['width'])<2 and abs(after['height']-before['height'])<2
        await cdp.wait_for('document.querySelector(".st-key-workspace_path_draft input")?.value.length>0')
        await cdp.click('.st-key-ui_style_draft [data-baseweb=select]')
        await cdp.click_element('Array.from(document.querySelectorAll("[role=option]")).find(e=>e.textContent.trim()==="柔圓浮層")')
        await cdp.click_element('Array.from(document.querySelectorAll("[role=dialog] summary")).find(e=>e.textContent.includes("回測初始化設定"))')
        save_button='Array.from(document.querySelectorAll("[role=dialog] button")).find(e=>e.textContent.trim()==="儲存")'
        await cdp.evaluate(save_button+'.scrollIntoView({block:"nearest"})')
        assert await cdp.evaluate('(()=>{const r=('+save_button+').getBoundingClientRect(),d='+box+'.getBoundingClientRect();return r.top>=d.top&&r.bottom<=d.bottom})()')
        assert await cdp.evaluate('(()=>{const b=('+save_button+'),r=b.getBoundingClientRect(),p=b.parentElement.getBoundingClientRect();return Math.abs(r.width/p.width-.4)<.03})()')
        await cdp.click_element('Array.from(document.querySelectorAll("[role=dialog] summary")).find(e=>e.textContent.includes("回測初始化設定"))')
        await cdp.evaluate(box+'.scrollTop=0')
        await asyncio.sleep(.4)
        image=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
        (output/f'settings-dialog-{mode}.png').write_bytes(base64.b64decode(image['data']))
        await cdp.evaluate(box+'.focus()')
        await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
        await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Escape',code='Escape',windowsVirtualKeyCode=27)
        await cdp.wait_for('!document.querySelector("[role=dialog] .st-key-settings_dialog_content")')
    await cdp.click('.st-key-open_settings_dialog button')
    await cdp.wait_for('!!document.querySelector(".st-key-history_limit_draft input")')
    await cdp.click('.st-key-history_limit_draft input')
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',modifiers=2,key='a',code='KeyA',windowsVirtualKeyCode=65)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',modifiers=2,key='a',code='KeyA',windowsVirtualKeyCode=65)
    await cdp.call('Input.insertText',text='50')
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Tab',code='Tab',windowsVirtualKeyCode=9)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Tab',code='Tab',windowsVirtualKeyCode=9)
    await cdp.click_element('Array.from(document.querySelectorAll("[role=dialog] button")).find(e=>e.textContent.trim()==="儲存")')
    await cdp.wait_for('!document.querySelector("[role=dialog] .st-key-settings_dialog_content")')
    await cdp.call('Page.reload')
    await cdp.wait_for('!!document.querySelector(".st-key-open_settings_dialog button")')
    await cdp.click('.st-key-open_settings_dialog button')
    await cdp.wait_for('document.querySelector(".st-key-history_limit_draft input")?.value==="50"')
    print('Settings dialog: centered viewport layout, four-edge/four-corner resizing, title dragging; light/OLED, Escape and persistence passed')


async def check_performance_panels(cdp, output):
    def plot(key):
        return 'document.querySelector(".st-key-performance_'+key+' .js-plotly-plot")'
    await cdp.wait_for(plot('balance')+'?._fullData?.length>0 && '+plot('drawdown')+'?._fullData?.length>0')
    if await cdp.evaluate('document.querySelector(".st-key-performance_show_exposure input")?.checked'):
        await cdp.click('.st-key-performance_show_exposure label')
        await cdp.wait_for('!document.querySelector(".st-key-performance_positions")')
    assert await cdp.evaluate('!document.querySelector(".st-key-performance_price")')
    await cdp.evaluate('document.querySelector(".st-key-performance_show_daily label").click()')
    await cdp.wait_for(plot('price')+'?._fullData?.[0]?.type==="candlestick"')
    await cdp.wait_for('Array.from(window.__backtestLinkedChartGroups?.values()||[]).some(group=>group.size===4)')
    await cdp.evaluate('(()=>{const g='+plot('balance')+',x=g._fullData[0].x;return Plotly.relayout(g,{"xaxis.range":[x[0],x.at(-1)],"xaxis.autorange":false}).then(()=>true)})()')
    await cdp.wait_for('(()=>{const r='+plot('balance')+'._fullLayout.xaxis.range.map(Date.parse);return ["price","drawdown","returns"].every(key=>{const q=document.querySelector(".st-key-performance_"+key+" .js-plotly-plot")?._fullLayout?.xaxis?.range;return q&&q.every((x,i)=>Date.parse(x)===r[i]);})})()')
    await cdp.evaluate(plot('balance')+'.scrollIntoView({block:"center"})')
    point = await cdp.evaluate('(()=>{const g='+plot('balance')+',r=g.getBoundingClientRect(),a=g._fullLayout;return {x:r.x+a.xaxis._offset+a.xaxis._length*.5,y:r.y+a.yaxis._offset+40}})()')
    await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',**point)
    await cdp.wait_for('Array.from(document.querySelectorAll(".st-key-workspace_right .studio-chart-crosshair")).filter(e=>e.style.display==="block").length===4')
    async def drag_panel(source, target):
        card='document.querySelector(".st-key-performance_'+source+'")'
        await cdp.evaluate(card+'.scrollIntoView({block:"center"})')
        grip='document.querySelector("[data-chart-reorder=performance_'+source+']")'
        await cdp.wait_for('!!'+grip)
        start = await cdp.evaluate('(()=>{const r='+grip+'.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2}})()')
        await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',**start)
        await cdp.wait_for('getComputedStyle('+grip+').opacity==="1"')
        end = await cdp.evaluate('(()=>{const r=document.querySelector(".st-key-performance_'+target+'").getBoundingClientRect();return {x:r.x+50,y:r.y+r.height*.3}})()')
        await cdp.call('Input.dispatchMouseEvent',type='mousePressed',button='left',buttons=1,clickCount=1,**start)
        for step in range(1,7):
            await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',buttons=1,x=start['x']+(end['x']-start['x'])*step/6,y=start['y']+(end['y']-start['y'])*step/6)
        await cdp.call('Input.dispatchMouseEvent',type='mouseReleased',button='left',buttons=0,clickCount=1,**end)
        await cdp.wait_for('document.querySelector(".st-key-performance_'+source+'").getBoundingClientRect().top < document.querySelector(".st-key-performance_'+target+'").getBoundingClientRect().top')
        await cdp.wait_for('document.querySelectorAll("[data-chart-reorder]").length===7 && !document.querySelector(".st-key-workspace_right [data-chart-expand]")')
    await drag_panel('drawdown', 'balance')
    for _ in range(2):
        await drag_panel('balance', 'drawdown')
        await drag_panel('drawdown', 'balance')
    await cdp.wait_for('document.querySelector(".st-key-performance_drawdown").getBoundingClientRect().top < document.querySelector(".st-key-performance_balance").getBoundingClientRect().top')
    await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',x=5,y=5)
    await cdp.wait_for('getComputedStyle(document.querySelector("[data-chart-reorder=performance_drawdown]")).opacity==="0"')
    geometry=await cdp.evaluate('(()=>{const c=document.querySelector(".st-key-performance_drawdown"),g=c.querySelector(".js-plotly-plot"),p=c.querySelector("[data-testid=stPlotlyChart]"),h=c.querySelector("h5"),rail=c.querySelector(".studio-chart-grip-zone"),button=rail.querySelector("button");return {card:c.getBoundingClientRect().toJSON(),plot:p.getBoundingClientRect().toJSON(),svg:g.querySelector("svg.main-svg").getBoundingClientRect().toJSON(),rail:rail.getBoundingClientRect().toJSON(),button:button.getBoundingClientRect().toJSON(),title:getComputedStyle(h).textAlign,toolbar:g.querySelector(".modebar").getBoundingClientRect().toJSON(),dataTop:g.getBoundingClientRect().top+g._fullLayout.yaxis._offset}})()')
    assert geometry['title']=='center',geometry
    assert geometry['plot']['right']<geometry['card']['right']-4,geometry
    assert geometry['svg']['right']<=geometry['plot']['right']+2,geometry
    assert geometry['rail']['right']<geometry['plot']['left'],geometry
    assert abs(geometry['button']['height']-geometry['rail']['height'])<2,geometry
    assert abs(geometry['rail']['top']-geometry['plot']['top'])<2,geometry
    assert abs(geometry['rail']['bottom']-geometry['plot']['bottom'])<2,geometry
    assert geometry['dataTop']-geometry['toolbar']['bottom']>=geometry['toolbar']['height']-2,geometry
    print('Performance panel geometry:',geometry)
    await cdp.evaluate('Plotly.relayout('+plot('drawdown')+',{"xaxis.autorange":true}).then(()=>true)')
    await cdp.evaluate('document.querySelector(".st-key-performance_show_daily label").click()')
    await cdp.wait_for('!document.querySelector(".st-key-performance_price")')
    await cdp.call('Page.reload')
    await cdp.wait_for(plot('drawdown')+'?._fullData?.length>0 && '+plot('balance')+'?._fullData?.length>0')
    assert await cdp.evaluate('!document.querySelector(".st-key-performance_price") && document.querySelector(".st-key-performance_drawdown").getBoundingClientRect().top < document.querySelector(".st-key-performance_balance").getBoundingClientRect().top')
    screenshot = await cdp.call('Page.captureScreenshot', format='png', captureBeyondViewport=False)
    (output/'performance-panels.png').write_bytes(base64.b64decode(screenshot['data']))
    await cdp.choose_appearance('OLED 深色')
    await cdp.wait_for('!!document.querySelector("[data-studio-appearance=oled]") && '+plot('drawdown')+'?._fullLayout.paper_bgcolor==="#0d0c09"')
    await cdp.evaluate(plot('drawdown')+'.scrollIntoView({block:"center"})')
    rounded=await cdp.evaluate('(()=>{const p=document.querySelector(".st-key-performance_drawdown [data-testid=stPlotlyChart]"),s=getComputedStyle(p),edge=getComputedStyle(p,"::after");return {overflow:s.overflow,radius:s.borderTopRightRadius,edge:edge.borderRightWidth,events:edge.pointerEvents}})()')
    assert rounded['overflow']=='hidden' and float(rounded['radius'].removesuffix('px'))>0,rounded
    assert float(rounded['edge'].removesuffix('px'))>=1 and rounded['events']=='none',rounded
    screenshot=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
    (output/'performance-rounded-oled.png').write_bytes(base64.b64decode(screenshot['data']))
    print('OLED chart frame: rounded clipping and pointer-transparent border overlay passed:',rounded)
    await cdp.evaluate('Array.from(document.querySelectorAll(".st-key-top_navigation label")).find(e=>e.textContent.trim()==="回測交易分析").click()')
    await cdp.wait_for('!!document.querySelector(".st-key-kbar_figure [data-chart-reorder]")')
    assert await cdp.evaluate('!document.querySelector(".st-key-kbar_panel [data-chart-expand]")')
    print('Performance panels: repeated physical drag reorder, single controls per chart, hover icons, saved order, linked dates and fullscreen/Escape passed')


async def check_analysis_navigation(cdp, output):
    async def topic(name):
        await cdp.evaluate('Array.from(document.querySelectorAll(".st-key-top_navigation label")).find(e=>e.textContent.trim()==='+json.dumps(name)+').click()')
    await topic('年度／月份與條件統計')
    await cdp.wait_for('!!document.querySelector(".st-key-statistics_left iframe")')
    annual='document.querySelector(".st-key-statistics_left iframe").contentDocument'
    await cdp.wait_for(annual+'.querySelectorAll("tbody tr").length>0')
    await cdp.evaluate(annual+'.querySelector("tbody tr").click()')
    await cdp.wait_for('document.querySelector(".st-key-statistics_left").textContent.includes("返回年度統計")')
    await cdp.wait_for(annual+'.querySelector("th").textContent.includes("trade_type")')
    await cdp.evaluate(annual+'.querySelector("tbody tr").click()')
    await cdp.wait_for('document.querySelector(".st-key-statistics_right").textContent.includes("目前統計月份")')
    reasons='document.querySelector(".st-key-statistics_right iframe").contentDocument'
    await cdp.wait_for(reasons+'.querySelectorAll("tbody tr").length>0')
    await cdp.evaluate(reasons+'.querySelector("tbody tr").click()')
    await cdp.wait_for('!!document.querySelector(".st-key-trade_panel") && !!document.querySelector(".st-key-kbar_panel")')
    await cdp.wait_for('document.querySelector(".st-key-trade_panel").textContent.includes("條件 2 欄位")')
    await cdp.click_element('Array.from(document.querySelectorAll(".st-key-trade_panel button")).find(e=>e.textContent.trim()==="＋")')
    await cdp.wait_for('document.querySelector(".st-key-trade_panel").textContent.includes("條件 3 欄位")')
    remove_buttons = 'Array.from(document.querySelectorAll(".st-key-trade_panel [class*=st-key-filter_remove_] button")).filter(e=>e.getBoundingClientRect().height>0)'
    await cdp.wait_for(remove_buttons+'.length===3')
    await cdp.evaluate(remove_buttons+'[1].scrollIntoView({block:"center"})')
    await asyncio.sleep(.2)
    await cdp.click_element(remove_buttons+'[1]')
    await cdp.wait_for('!document.querySelector(".st-key-trade_panel").textContent.includes("條件 3 欄位")')
    assert not await cdp.evaluate('document.body.innerText.includes("啟用條件篩選") || document.body.innerText.includes("條件數量")')
    await cdp.wait_for('Array.from(document.querySelectorAll(".st-key-kbar_panel summary")).some(e=>e.textContent.includes("圖表設定"))')
    await cdp.evaluate('Array.from(document.querySelectorAll(".st-key-kbar_panel summary")).find(e=>e.textContent.includes("圖表設定")).click()')
    await cdp.wait_for('Array.from(document.querySelectorAll(".st-key-kbar_panel input")).some(e=>e.value==="5000")')
    await cdp.evaluate('Array.from(document.querySelectorAll(".st-key-kbar_panel label")).find(e=>e.textContent.trim()==="近1個月").click()')
    await cdp.wait_for('!!document.querySelector(".st-key-kbar_figure .js-plotly-plot")')
    for _ in range(2):
        await cdp.call('Page.reload')
        await cdp.wait_for('document.querySelector(".st-key-trade_panel")?.textContent.includes("條件 2 欄位")')
    await cdp.call('Page.navigate', url='about:blank')
    await cdp.call('Page.navigate', url='http://127.0.0.1:18502/?studio=1&view=trades')
    await cdp.wait_for('document.querySelector(".st-key-trade_panel")?.textContent.includes("條件 2 欄位")')
    await cdp.wait_for('!!document.querySelector(".st-key-kbar_figure .js-plotly-plot .main-svg")')
    image = await cdp.call('Page.captureScreenshot', format='png', captureBeyondViewport=False)
    (output/'analysis-navigation.png').write_bytes(base64.b64decode(image['data']))
    assert await cdp.evaluate('document.documentElement.scrollWidth<=innerWidth')
    print('Analysis navigation: year/month/reason to trades, persisted multi-field conditions, date presets and 5000-bar default passed')


async def check_design_options(cdp, output):
    from theme_options import COLOR_SCHEMES, UI_STYLES, geometry, scale_css
    from ui import palette

    async def choose(key, label):
        await cdp.click('.st-key-'+key+' [data-baseweb=select]')
        await cdp.click_element('Array.from(document.querySelectorAll("[role=option]")).find(o=>o.textContent.trim()==='+json.dumps(label)+')')

    for mode, label in [('light', '淺色'), ('oled', 'OLED 深色')]:
        await cdp.choose_appearance(label)
        for style, name in UI_STYLES.items():
            await cdp.click('.st-key-source_settings [data-testid=stPopoverButton]')
            await choose('ui_style_draft', name)
            await choose('color_scheme_draft', COLOR_SCHEMES['warm'])
            await cdp.click_element('Array.from(document.querySelectorAll("[data-testid=stPopoverBody] button")).find(b=>b.textContent.trim()==="儲存")')
            await cdp.wait_for('!!document.querySelector("[data-studio-style='+style+'][data-studio-color=warm]")')
            assert await cdp.evaluate('getComputedStyle(document.querySelector(".st-key-editor_toolbar [data-testid=stFormSubmitButton] button")).borderRadius') == scale_css(geometry(style)['button-radius'])
            await cdp.evaluate('document.querySelector(".st-key-source_settings [data-testid=stPopoverButton]").click()')
            await cdp.wait_for('!document.querySelector("[data-testid=stPopoverBody]")')
            await cdp.wait_for('Array.from(document.querySelectorAll("iframe")).some(f=>f.contentWindow.__backtestEditorId && f.contentDocument.documentElement.dataset.uiStyle==='+json.dumps(style)+')')
            screenshot = await cdp.call('Page.captureScreenshot', format='png', captureBeyondViewport=False)
            (output/f'live-{style}-{mode}.png').write_bytes(base64.b64decode(screenshot['data']))
    for color, name in COLOR_SCHEMES.items():
        await cdp.click('.st-key-source_settings [data-testid=stPopoverButton]')
        await choose('color_scheme_draft', name)
        await cdp.click_element('Array.from(document.querySelectorAll("[data-testid=stPopoverBody] button")).find(b=>b.textContent.trim()==="儲存")')
        await cdp.wait_for('!!document.querySelector("[data-studio-color='+color+']")')
        await cdp.evaluate('document.querySelector(".st-key-source_settings [data-testid=stPopoverButton]").click()')
        await cdp.wait_for('!document.querySelector("[data-testid=stPopoverBody]")')
        await cdp.wait_for('document.querySelector(".js-plotly-plot")?._fullLayout.paper_bgcolor==='+json.dumps(palette('oled', color)['surface']))
    await cdp.call('Page.reload')
    await cdp.wait_for('!!document.querySelector("[data-studio-color=indigo][data-studio-style=dock][data-studio-appearance=oled]")')
    await cdp.call('Page.navigate',url='about:blank')
    await cdp.call('Page.navigate',url='http://127.0.0.1:18502/?studio=1')
    await cdp.wait_for('!!document.querySelector("[data-studio-color=indigo][data-studio-style=dock][data-studio-appearance=oled]")')
    assert await cdp.evaluate('document.documentElement.scrollWidth<=innerWidth')
    await cdp.call('Emulation.setDeviceMetricsOverride', width=375, height=1100, deviceScaleFactor=1, mobile=False)
    await asyncio.sleep(.3)
    assert await cdp.evaluate('document.documentElement.scrollWidth<=innerWidth')
    print('Design settings: five live styles in light/OLED; four chart palettes; saved settings survive refresh and reopening')


async def check_dropdown_keyboard(cdp, appearance):
    await cdp.click('.st-key-appearance_control [data-baseweb=select]')
    await cdp.call('Input.dispatchMouseEvent', type='mouseMoved', x=5, y=5)
    active = 'document.querySelector(".st-key-appearance_control input[role=combobox]").getAttribute("aria-activedescendant")'
    await cdp.evaluate('document.querySelector(".st-key-appearance_control input[role=combobox]").focus()')
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='ArrowDown',code='ArrowDown',windowsVirtualKeyCode=40)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='ArrowDown',code='ArrowDown',windowsVirtualKeyCode=40)
    await cdp.wait_for(active)
    await asyncio.sleep(.15)
    previous = await cdp.evaluate(active)
    moves = [('ArrowUp',38),('ArrowDown',40)] if previous.endswith('-1') else [('ArrowDown',40),('ArrowUp',38)]
    for key, number in moves:
        previous = await cdp.evaluate(active)
        await cdp.call('Input.dispatchKeyEvent',type='keyDown',key=key,code=key,windowsVirtualKeyCode=number)
        await cdp.call('Input.dispatchKeyEvent',type='keyUp',key=key,code=key,windowsVirtualKeyCode=number)
        await cdp.wait_for(active+' && '+active+'!=='+json.dumps(previous))
        focused = 'document.getElementById('+active+').closest("[role=option]")'
        await cdp.wait_for(focused+'?.dataset.studioOptionFocus==="true"')
        expected = 'rgb(53, 46, 36)' if appearance=='oled' else 'rgb(228, 218, 203)'
        assert await cdp.evaluate('getComputedStyle('+focused+').backgroundColor')==expected
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    print('Dropdown keyboard:',appearance,'ArrowDown / ArrowUp keep the active option visibly highlighted')


async def check_search_replace(cdp, floating=False):
    frame='Array.from(document.querySelectorAll("iframe")).find(f=>f.getBoundingClientRect().width>0 && f.contentWindow.__backtestEditorId)'
    editor=frame+'.contentWindow.ace.edit("editor")'
    initial=await cdp.evaluate(frame+'.contentDocument.getElementById("label").textContent')
    async def select(name):
        if floating:
            await cdp.click('[data-floating-editor-tab='+name+']')
        else:
            await cdp.click_editor_tab(name)
        await cdp.wait_for(frame+'.contentDocument.getElementById("label").textContent==='+json.dumps(name))
    async def key(value,code,number,modifiers=0):
        await cdp.call('Input.dispatchKeyEvent',type='keyDown',key=value,code=code,windowsVirtualKeyCode=number,modifiers=modifiers)
        await cdp.call('Input.dispatchKeyEvent',type='keyUp',key=value,code=code,windowsVirtualKeyCode=number,modifiers=modifiers)
    for name in ['ExamineOpen','RaisePosition','StopLoss','StopProfit','StrategyConfig']:
        await select(name)
        before=await cdp.evaluate(editor+'.getValue()')
        view=await cdp.evaluate('({selection:'+editor+'.selection.toJSON(),scroll:'+editor+'.session.getScrollTop()})')
        await cdp.evaluate(editor+'.session.markUndoGroup();'+editor+'.focus()')
        await key('f','KeyF',70,2)
        await cdp.wait_for(editor+'.searchBox?.active && '+frame+'.contentDocument.activeElement==='+editor+'.searchBox.searchInput')
        await cdp.call('Input.insertText',text='value')
        await key('Enter','Enter',13)
        await cdp.wait_for(editor+'.getSelectedText()==="value"')
        await key('h','KeyH',72,2)
        await cdp.wait_for(editor+'.searchBox.active && '+editor+'.searchBox.replaceBox.style.display!=="none"')
        await cdp.evaluate(editor+'.searchBox.replaceInput.focus();'+editor+'.searchBox.replaceInput.select()')
        await cdp.call('Input.insertText',text='value_search_probe')
        await cdp.evaluate(editor+'.searchBox.element.querySelector('+json.dumps('[action="replaceAll"]')+').click();'+editor+'.session.markUndoGroup()')
        await cdp.wait_for(editor+'.getValue().includes("value_search_probe")')
        await key('Escape','Escape',27)
        assert await cdp.evaluate('!'+editor+'.searchBox.active')
        if floating:
            assert await cdp.evaluate('!!document.querySelector("[data-editor-window]")')
        await key('z','KeyZ',90,2)
        await cdp.wait_for(editor+'.getValue()==='+json.dumps(before))
        await key('Z','KeyZ',90,10)
        await cdp.wait_for(editor+'.getValue().includes("value_search_probe")')
        await key('z','KeyZ',90,2)
        await cdp.wait_for(editor+'.getValue()==='+json.dumps(before))
        await cdp.evaluate(editor+'.selection.fromJSON('+json.dumps(view['selection'])+');'+editor+'.session.setScrollTop('+str(view['scroll'])+')')
    await select(initial)
    print('Search/replace: Ctrl+F and Ctrl+H, all five '+('floating' if floating else 'inline')+' tabs; replace-all undo/redo and Escape passed')


async def check_unified_scroll(cdp):
    await cdp.call('Emulation.setDeviceMetricsOverride',width=1920,height=1200,deviceScaleFactor=1,mobile=False)
    frame='Array.from(document.querySelectorAll("iframe")).find(f=>f.getBoundingClientRect().width>0&&f.contentWindow.__backtestEditorId)'
    editor=frame+'.contentWindow.ace.edit("editor")'
    panel='document.querySelector(".st-key-workspace_left").closest("[data-testid=stColumn]")'
    right='document.querySelector(".st-key-workspace_right").closest("[data-testid=stColumn]")'
    await cdp.wait_for('!!'+frame+'&&'+frame+'.contentDocument.body.classList.contains("unified-scroll")')
    await cdp.wait_for('parseFloat('+frame+'.parentElement.style.height)>'+frame+'.getBoundingClientRect().height*4')
    state=await cdp.evaluate('(()=>{const f='+frame+',e='+editor+';return {lines:e.session.getLength(),rendered:f.contentDocument.querySelectorAll(".ace_line").length,bar:getComputedStyle(f.contentDocument.querySelector(".ace_scrollbar-v")).display,host:f.parentElement.getBoundingClientRect().height,frame:f.getBoundingClientRect().height}})()')
    assert state['lines']>500 and state['rendered']<100 and state['bar']=='none',state
    right_top=await cdp.evaluate(right+'.scrollTop')
    await cdp.evaluate(panel+'.scrollTop=0')
    point=await cdp.evaluate('(()=>{const f='+frame+',r=f.getBoundingClientRect(),a=f.contentDocument.getElementById("editor").getBoundingClientRect();return {x:r.left+a.left+100,y:r.top+a.top+80}})()')
    await cdp.call('Input.dispatchMouseEvent',type='mouseWheel',deltaX=0,deltaY=800,**point)
    await cdp.wait_for(editor+'.session.getScrollTop()>300')
    await cdp.wait_for('document.querySelectorAll("[data-inline-editor-expand]:not([hidden])").length===1')
    geometry=await cdp.evaluate('(()=>{const f='+frame+',p='+panel+',r=f.getBoundingClientRect(),v=p.getBoundingClientRect(),b=document.querySelector("[data-inline-editor-expand]:not([hidden])").getBoundingClientRect();return {frame:r.top,panel:v.top,button:b.bottom,viewport:v.bottom,ace:'+editor+'.session.getScrollTop(),parent:p.scrollTop}})()')
    assert abs(geometry['frame']-geometry['panel'])<2 and geometry['button']<=geometry['viewport'],geometry
    await cdp.evaluate(panel+'.scrollTop+=1000')
    await cdp.wait_for(editor+'.session.getScrollTop()>1200')
    await cdp.evaluate(editor+'.gotoLine(450,0,true)')
    await cdp.wait_for(editor+'.getFirstVisibleRow()<=449&&'+editor+'.getLastVisibleRow()>=449')
    await cdp.evaluate(editor+'.find("value_420",{wrap:true})')
    await cdp.wait_for(editor+'.getFirstVisibleRow()<=422&&'+editor+'.getLastVisibleRow()>=422')
    await cdp.evaluate(frame+'.contentDocument.getElementById("fold-level").value="1";'+frame+'.contentDocument.getElementById("fold-level").dispatchEvent(new Event("change"))')
    await cdp.wait_for(editor+'.session.getScreenLength()<10')
    await cdp.wait_for('parseFloat('+frame+'.parentElement.style.height)<'+frame+'.getBoundingClientRect().height+10')
    await cdp.evaluate(frame+'.contentDocument.getElementById("fold-level").value="all";'+frame+'.contentDocument.getElementById("fold-level").dispatchEvent(new Event("change"))')
    await cdp.wait_for(editor+'.session.getScreenLength()>500')
    await cdp.wait_for('document.querySelectorAll("[data-inline-editor-expand]:not([hidden])").length===1')
    await cdp.click('[data-inline-editor-expand]:not([hidden])')
    await cdp.wait_for('!!document.querySelector("[data-editor-window]")&&!'+frame+'.contentDocument.body.classList.contains("unified-scroll")')
    before=await cdp.evaluate(panel+'.scrollTop')
    await cdp.evaluate(editor+'.session.setScrollTop(300)')
    assert abs(await cdp.evaluate(panel+'.scrollTop')-before)<1
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.wait_for('!document.querySelector("[data-editor-window]")&&'+frame+'.contentDocument.body.classList.contains("unified-scroll")')
    await cdp.evaluate(panel+'.scrollTop='+panel+'.scrollHeight')
    await asyncio.sleep(.3)
    await cdp.wait_for('getComputedStyle(document.querySelector(".st-key-editor_run button")).visibility!=="hidden"')
    await cdp.click('.st-key-editor_run button')
    await cdp.wait_for('document.querySelector("[data-qa-executions]")?.dataset.qaExecutions==="1"')
    await cdp.click_element('Array.from(document.querySelectorAll("[data-testid=stExpander] summary")).find(e=>e.textContent.includes("本次分段耗時"))')
    await cdp.wait_for('!!document.querySelector(".st-key-profile_timings iframe")')
    assert abs(await cdp.evaluate(right+'.scrollTop')-right_top)<1
    await cdp.evaluate(panel+'.scrollTop=0;'+editor+'.gotoLine(320,0,true);'+frame+'.contentWindow.__backtestEditorUI.save()')
    await cdp.call('Page.reload')
    await cdp.wait_for('!!'+frame+'&&'+frame+'.contentDocument.body.classList.contains("unified-scroll")')
    await cdp.wait_for(editor+'.getCursorPosition().row===319&&'+editor+'.getFirstVisibleRow()<=319&&'+editor+'.getLastVisibleRow()>=319')
    assert await cdp.evaluate(frame+'.contentDocument.querySelectorAll(".ace_line").length<100')
    await cdp.call('Emulation.setDeviceMetricsOverride',width=600,height=900,deviceScaleFactor=1,mobile=False)
    await cdp.wait_for('getComputedStyle('+panel+').overflowY==="visible"&&'+frame+'.contentDocument.body.classList.contains("unified-scroll")')
    await cdp.wait_for(editor+'.getFirstVisibleRow()<=319&&'+editor+'.getLastVisibleRow()>=319')
    mobile_top=await cdp.evaluate(editor+'.session.getScrollTop()')
    await cdp.call('Emulation.setDeviceMetricsOverride',width=1920,height=1200,deviceScaleFactor=1,mobile=False)
    await cdp.wait_for('getComputedStyle('+panel+').overflowY==="auto"&&Math.abs('+editor+'.session.getScrollTop()-'+str(mobile_top)+')<2')
    await cdp.evaluate(panel+'.scrollTop=0')
    await cdp.click_editor_tab("StopProfit")
    await cdp.wait_for(frame+'.contentDocument.getElementById("label").textContent==="StopProfit"&&'+frame+'.contentDocument.body.classList.contains("unified-scroll")')
    await cdp.wait_for('document.querySelectorAll("[data-inline-editor-expand]:not([hidden])").length===1')
    print('Unified scroll: one parent scrollbar, virtualized code, wheel/drag, search/goto/folds, visible lower-right expansion, floating isolation, lower controls/timings and refresh restoration passed:',state,geometry)


async def check_summary_alignment(cdp):
    await cdp.wait_for('document.querySelectorAll("[data-history-card]").length===2&&document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
    await cdp.evaluate('document.querySelectorAll("[data-history-card]")[0].click()')
    await cdp.wait_for('document.querySelectorAll(".studio-summary-comparison .studio-summary-preview").length===1')
    await cdp.evaluate('document.querySelectorAll("[data-history-card]")[1].click()')
    await cdp.wait_for('document.querySelectorAll(".studio-summary-comparison .studio-summary-preview").length===2')
    for width in (1440,1920):
        await cdp.call('Emulation.setDeviceMetricsOverride',width=width,height=1200,deviceScaleFactor=1,mobile=False)
        await cdp.evaluate('new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))')
        geometry=await cdp.evaluate('''Array.from(document.querySelectorAll('.studio-summary-comparison .studio-summary-preview')).map(panel=>{
          const card=Array.from(document.querySelectorAll('[data-history-card]')).find(card=>card.__summaryItem?.id===panel.dataset.summaryId),r=card.getBoundingClientRect(),p=panel.getBoundingClientRect();
          return {left:p.left-r.left,gap:p.top-r.bottom,right:p.right,bottom:p.bottom};
        })''')
        assert len(geometry)==2 and all(abs(item['left'])<1 and 5<=item['gap']<=7 and item['bottom']<=1200 for item in geometry),geometry
        print('Two-record summary alignment:',width,geometry)
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.wait_for('!document.querySelector(".studio-summary-comparison")')
    await cdp.call('Page.navigate',url='http://127.0.0.1:18502/?studio=1&compare=1')
    await cdp.wait_for('document.querySelectorAll("[data-history-card]").length===10')
    await cdp.evaluate('document.querySelectorAll("[data-history-card]")[0].click()')
    await cdp.evaluate('document.querySelectorAll("[data-history-card]")[1].click()')
    await cdp.wait_for('document.querySelectorAll(".studio-summary-comparison .studio-summary-preview").length===2')
    await cdp.evaluate('document.querySelectorAll("[data-history-card]")[5].click()')
    await cdp.wait_for('document.querySelectorAll(".studio-summary-comparison .studio-summary-preview").length===2&&!!Array.from(document.querySelectorAll(".studio-summary-comparison .studio-summary-preview")).find(e=>e.textContent.includes("No. 06"))')
    assert await cdp.evaluate('Array.from(document.querySelectorAll(".studio-summary-comparison .studio-summary-preview")).every(panel=>{const card=Array.from(document.querySelectorAll("[data-history-card]")).find(card=>card.__summaryItem?.id===panel.dataset.summaryId);return Math.abs(panel.getBoundingClientRect().left-card.getBoundingClientRect().left)<1})')
    print('Multi-row summaries: actual card anchors retained; latest selection in the same column replaces its predecessor')


async def check_stop_backtest(cdp):
    profit='document.querySelector(".st-key-metric_TotalProfit [data-testid=stMetricValue]").textContent'
    frame='Array.from(document.querySelectorAll("iframe")).find(f=>f.getBoundingClientRect().width>0&&f.contentWindow.__backtestEditorId)'
    before=await cdp.evaluate(profit)
    for floating in (False,True):
        if floating:
            await cdp.evaluate(frame+'.contentDocument.getElementById("expand").click()')
            await cdp.wait_for('!!document.querySelector("[data-editor-window]")')
        await cdp.evaluate('document.querySelector(".st-key-editor_run button").click()')
        stop='[data-editor-stop]' if floating else '.st-key-stop_backtest button'
        await cdp.wait_for('!!document.querySelector('+json.dumps(stop)+')&&!document.querySelector('+json.dumps(stop)+').disabled')
        await cdp.wait_for('!!document.querySelector('+json.dumps(('[data-editor-progress]' if floating else '.st-key-backtest_progress_row')+' [role=progressbar]')+')')
        layout=await cdp.evaluate('''(()=>{
          const floating='''+str(floating).lower()+''',root=document.querySelector(floating?'[data-editor-progress]':'.st-key-backtest_progress_row'),
            button=root.querySelector(floating?'[data-editor-stop]':'.st-key-stop_backtest button'),
            bar=root.querySelector('[role=progressbar]'),fill=bar.querySelector('div>div>div'),
            saved=fill.style.cssText,right=button.getBoundingClientRect().right;
          fill.style.transition='none';fill.style.width='20%';const small=fill.getBoundingClientRect().width;
          fill.style.width='80%';const large=fill.getBoundingClientRect().width;
          const result={edge:root.getBoundingClientRect().right-right,movement:button.getBoundingClientRect().right-right,
            vertical:button.getBoundingClientRect().top+button.getBoundingClientRect().height/2-fill.getBoundingClientRect().top-fill.getBoundingClientRect().height/2,
            overlap:bar.getBoundingClientRect().right-button.getBoundingClientRect().left,
            growth:large-small,track:bar.getBoundingClientRect().width,container:root.getBoundingClientRect().width};
          fill.style.cssText=saved;return result;
        })()''')
        assert abs(layout['edge'])<4 and abs(layout['movement'])<.5 and abs(layout['vertical'])<1 and -7<=layout['overlap']<=-2.5 and layout['growth']>layout['track']*.5 and layout['track']>layout['container']*.85,layout
        print('Fixed progress stop geometry:',floating,layout)
        await cdp.evaluate(frame+'.contentWindow.__backtestEditorUI.focus()')
        await cdp.call('Input.dispatchKeyEvent',type='keyDown',modifiers=2,key='Enter',code='Enter',windowsVirtualKeyCode=13)
        await cdp.call('Input.dispatchKeyEvent',type='keyUp',modifiers=2,key='Enter',code='Enter',windowsVirtualKeyCode=13)
        await cdp.wait_for('document.querySelector(".st-key-backtest_progress")?.textContent.includes("1 筆")')
        await cdp.click(stop)
        await cdp.wait_for('document.querySelector(".st-key-backtest_progress")?.textContent.includes("已停止回測")')
        assert await cdp.evaluate('!document.querySelector(".st-key-backtest_progress").textContent.includes("排隊")')
        assert await cdp.evaluate(profit)==before
        if floating:
            assert await cdp.evaluate('!!document.querySelector("[data-editor-window]")')
            await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    print('Stop: original and floating buttons interrupt the run, preserve the snapshot and keep the floating editor open')


async def check_floating_progress(cdp):
    frame='Array.from(document.querySelectorAll("iframe")).find(f=>f.getBoundingClientRect().width>0&&f.contentWindow.__backtestEditorId)'
    await cdp.wait_for('!!'+frame)
    sizes=await cdp.evaluate('(()=>{const d='+frame+'.contentDocument,ids=["inline-mode-switch","fold-level","expand-top"],theme=document.querySelector(".st-key-appearance_control [data-baseweb=select]>div").getBoundingClientRect(),settings=document.querySelector(".st-key-open_settings_dialog button").getBoundingClientRect();return {heights:ids.map(id=>d.getElementById(id).getBoundingClientRect().height),options:Array.from(d.getElementById("fold-level").options).map(o=>o.text),theme:{width:theme.width,height:theme.height},settings:{width:settings.width,height:settings.height}}})()')
    from theme_options import UI_SCALE
    assert max(sizes['heights'])-min(sizes['heights'])<.5, sizes
    assert abs(sizes['heights'][0]-30*UI_SCALE)<.5, sizes
    assert sizes['options']==['L1','L2','L3','L4','全部展開'], sizes
    assert abs(sizes['theme']['height']-30*UI_SCALE)<1 and abs(sizes['settings']['height']-30*UI_SCALE)<1, sizes
    assert abs(sizes['theme']['width']-112.5*UI_SCALE)<1 and abs(sizes['settings']['width']-30*UI_SCALE)<1, sizes
    print('Toolbar sizing: appearance/settings at 75%, mode/fold/expand equal heights; five fold dropdown options passed:',sizes)
    await cdp.evaluate(frame+'.contentDocument.getElementById("expand").click()')
    await cdp.wait_for('!!document.querySelector("[data-editor-window]")')
    await cdp.wait_for('document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"&&!!document.querySelector("[data-qa-executions]")&&!window.__backtestModeChanging')
    progress_rows = ['.st-key-backtest_progress_row', '[data-editor-progress]']
    geometry = ('(()=>'+json.dumps(progress_rows)+'.map(s=>{const e=document.querySelector(s);'
                'const p=e.querySelector("[data-testid=stProgress]");return {height:e.getBoundingClientRect().height,'
                'visible:getComputedStyle(p).visibility==="visible",text:p.textContent.trim()}}))()')
    await cdp.wait_for('!!document.querySelector("[data-editor-progress] [data-testid=stProgress]")')
    idle = await cdp.evaluate(geometry)
    assert all(row['height'] > 0 and not row['visible'] and not row['text'] for row in idle), idle
    await cdp.evaluate('window.__progressSamples=[];window.__progressTimer=setInterval(()=>{const p=document.querySelector("[data-editor-progress] [data-testid=stProgress]");if(p)window.__progressSamples.push(p.textContent)},20);window.__backtestFloatingEditor.frame.contentWindow.__backtestEditorUI.focus()')
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',modifiers=2,key='Enter',code='Enter',windowsVirtualKeyCode=13)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',modifiers=2,key='Enter',code='Enter',windowsVirtualKeyCode=13)
    await cdp.wait_for('document.querySelector("[data-qa-executions]")?.dataset.qaExecutions==="1"')
    await cdp.evaluate('clearInterval(window.__progressTimer)')
    samples=await cdp.evaluate('Array.from(new Set(window.__progressSamples)).filter(s=>s.includes("筆/秒"))')
    assert len(samples)>=8, samples
    assert all('已用' in sample and '筆/秒' in sample and '預估剩餘' in sample for sample in samples),samples
    all_samples=await cdp.evaluate('window.__progressSamples')
    assert len({sample for sample in all_samples if '上次進度回報' in sample}) >= 2, all_samples
    for stage in ('初始化工作區','載入本機特徵快取','載入資料／準備特徵','整理回測結果','儲存回測結果'):
        assert any(stage in sample and '已用' in sample for sample in all_samples), (stage,all_samples)
    assert await cdp.evaluate('!!document.querySelector("[data-editor-window]")')
    await cdp.wait_for('document.querySelector("[data-editor-progress]").textContent.includes("回測完成")')
    await cdp.wait_for('document.querySelector(".st-key-backtest_progress [data-testid=stProgress]").textContent.includes("回測完成 · 總耗時") && document.querySelector("[data-editor-progress]").textContent.includes("回測完成 · 總耗時")')
    complete = await cdp.evaluate(geometry)
    assert all(after['visible'] and abs(before['height']-after['height']) < .5
               for before, after in zip(idle, complete)), (idle, complete)
    assert await cdp.evaluate('!Array.from(document.querySelectorAll(".st-key-backtest_progress [data-testid=stCaptionContainer]")).some(e=>e.textContent.trim())')
    stability=await cdp.evaluate('''(async()=>{
      const ui=window.__backtestFloatingEditor.frame.contentWindow.__backtestEditorUI,resize=ui.resize;
      let resizes=0;ui.resize=(...args)=>{resizes++;return resize(...args)};
      const source=document.querySelector('.st-key-backtest_progress [data-testid=stProgress]'),target=document.querySelector('[data-editor-progress]'),copy=target.firstElementChild,bar=copy.querySelector('[role=progressbar]');
      const original=source.querySelector('[role=progressbar]'),fill=original.querySelector('div>div>div');
      const saved=original.getAttribute('aria-valuenow'),width=fill.style.width;
      let matched=0,stable=true;
      for(let value=1;value<=12;value++){
        original.setAttribute('aria-valuenow',String(value));fill.style.width=value+'%';
        await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
        matched+=Number(target.querySelector('[role=progressbar]').getAttribute('aria-valuenow')===String(value));
        stable=stable&&target.firstElementChild===copy&&target.querySelector('[role=progressbar]')===bar;
      }
      if(saved===null)original.removeAttribute('aria-valuenow');else original.setAttribute('aria-valuenow',saved);fill.style.width=width;
      ui.resize=resize;return {matched,stable,resizes};
    })()''')
    assert stability['matched']==12 and stability['stable'] and stability['resizes']<=2, stability
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.wait_for('!document.querySelector("[data-editor-window]")')
    print('Floating progress: Ctrl+Enter streamed',len(samples),'distinct progress updates; attribute-only updates synchronized, DOM nodes retained and editor resizing avoided:',stability)


async def self_check_editor_workflow(cdp, strategy):
    await cdp.call('Emulation.setDeviceMetricsOverride',width=1920,height=1200,deviceScaleFactor=1,mobile=False)
    await cdp.wait_for('document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
    toolbar=await cdp.evaluate('(()=>{const mode=document.querySelector(".st-key-execution_mode label[data-baseweb=checkbox]").firstElementChild;return [mode,...document.querySelectorAll(".st-key-editor_save button,.st-key-editor_run button,.st-key-editor_toolbar [data-testid=stPopoverButton]")].map(e=>e.getBoundingClientRect().height).filter(height=>height>0)})()')
    assert len(toolbar)==4 and all(abs(height-toolbar[0]*1.05)<.5 for height in toolbar[1:]),toolbar
    centers=await cdp.evaluate('(()=>{const root=document.querySelector(".st-key-execution_mode"),label=root.querySelector("label[data-baseweb=checkbox]"),nodes=[label.firstElementChild,root.querySelector("[data-testid=stWidgetLabel] p"),root.querySelector("[data-testid=stTooltipHoverTarget]"),...document.querySelectorAll(".st-key-editor_save button,.st-key-editor_run button,.st-key-editor_toolbar [data-testid=stPopoverButton]")];return nodes.filter(e=>e&&e.getBoundingClientRect().height>0).map(e=>{const r=e.getBoundingClientRect();return r.top+r.height/2})})()')
    assert len(centers)==6 and max(centers)-min(centers)<1,centers
    print('Toolbar: buttons 5% taller; switch, label, help and three buttons share a horizontal center:',toolbar,centers)
    await cdp.click('.st-key-editor_toolbar [data-testid=stPopoverButton]')
    popup_heights=await cdp.evaluate('Array.from(document.querySelectorAll("[data-testid=stPopoverBody] [data-testid=stFormSubmitButton] button")).map(e=>e.getBoundingClientRect().height).filter(height=>height>0)')
    assert len(popup_heights)==2 and all(abs(height-toolbar[0])<1 for height in popup_heights),popup_heights
    popup_fonts=await cdp.evaluate('Array.from(document.querySelectorAll("[data-testid=stPopoverBody] [data-testid=stFormSubmitButton] button p")).filter(e=>e.getBoundingClientRect().height>0).map(e=>parseFloat(getComputedStyle(e).fontSize))')
    from theme_options import UI_SCALE
    assert len(popup_fonts)==2 and all(abs(size-11.2*UI_SCALE)<.1 for size in popup_fonts),popup_fonts
    await cdp.click('.st-key-editor_toolbar [data-testid=stPopoverButton]')
    print('Compact data-operation menu:',popup_heights)
    frame='Array.from(document.querySelectorAll("iframe")).find(f=>f.getBoundingClientRect().width>0 && f.contentWindow.__backtestEditorId)'
    editor=frame+'.contentWindow.ace.edit("editor")'
    await cdp.click_editor_tab("StopProfit")
    await cdp.wait_for(frame+'.contentDocument.getElementById("label").textContent==="StopProfit"')
    await check_search_replace(cdp)
    for mode in ['long','short']:
        await cdp.click('.st-key-execution_mode label[data-baseweb=checkbox]')
        await cdp.wait_for('window.__backtestExecutionMode==='+json.dumps(mode))
        await cdp.wait_for('!window.__backtestModeChanging && window.__backtestHistoryMode==='+json.dumps(mode)+' && document.querySelector(".st-key-history_mode input[type=checkbox]").checked==='+str(mode=='long').lower())
        assert await cdp.evaluate('getComputedStyle(document.querySelector(".st-key-execution_mode [data-testid=stWidgetLabel] p"),"::after").content')=='"'+mode+'"'
        assert await cdp.evaluate('document.querySelector("[data-qa-executions]").dataset.qaExecutions')=='0'
    for mode in ['long','short']:
        await cdp.evaluate(frame+'.contentDocument.getElementById("inline-mode-switch").click()')
        await cdp.wait_for('window.__backtestExecutionMode==='+json.dumps(mode))
        await cdp.wait_for('!window.__backtestModeChanging && window.__backtestHistoryMode==='+json.dumps(mode)+' && document.querySelector(".st-key-history_mode input[type=checkbox]").checked==='+str(mode=='long').lower())
        await cdp.wait_for('Array.from(document.querySelectorAll("iframe")).filter(f=>f.contentWindow.__backtestEditorId).every(f=>f.contentDocument.getElementById("inline-mode-label").textContent==='+json.dumps(mode)+')')
        assert await cdp.evaluate('document.querySelector(".st-key-execution_mode input[type=checkbox]").checked') == (mode=='long')
        assert await cdp.evaluate('document.querySelector("[data-qa-executions]").dataset.qaExecutions')=='0'
    assert await cdp.evaluate('(()=>{const d='+frame+'.contentDocument;return d.getElementById("inline-mode-control").compareDocumentPosition(d.querySelector(".fold-caption")) & Node.DOCUMENT_POSITION_FOLLOWING})()')
    assert await cdp.evaluate('!document.querySelector(".studio-mode-title")')
    button_heights = await cdp.evaluate('Array.from(document.querySelectorAll(".st-key-editor_toolbar .st-key-editor_save button,.st-key-editor_toolbar .st-key-editor_run button,.st-key-editor_toolbar [data-testid=stPopoverButton]")).map(b=>({tag:b.tagName,test:b.dataset.testid,height:b.getBoundingClientRect().height})).filter(b=>b.height>0)')
    from theme_options import UI_SCALE
    assert len(button_heights)==3 and all(abs(b['height']-23.1*UI_SCALE)<1 for b in button_heights), button_heights
    await cdp.evaluate(frame+'.scrollIntoView({block:"center"})')
    before=await cdp.evaluate(frame+'.getBoundingClientRect().height')
    point=await cdp.evaluate('(()=>{const f='+frame+',r=f.getBoundingClientRect(),g=f.contentDocument.getElementById("height-grip").getBoundingClientRect();return {x:r.x+g.x+g.width/2,y:r.y+g.y+g.height/2}})()')
    await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',**point)
    await cdp.call('Input.dispatchMouseEvent',type='mousePressed',button='left',buttons=1,clickCount=1,**point)
    await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',buttons=1,x=point['x'],y=point['y']+80)
    await cdp.call('Input.dispatchMouseEvent',type='mouseReleased',button='left',buttons=0,clickCount=1,x=point['x'],y=point['y']+80)
    await asyncio.sleep(.2)
    await cdp.wait_for(frame+'.getBoundingClientRect().height>'+str(before+60))
    await cdp.evaluate(frame+'.contentDocument.getElementById("expand").click()')
    await cdp.wait_for('!!document.querySelector("[data-editor-window]")')
    assert await cdp.evaluate('document.querySelector("[data-editor-window-title]").textContent===""')
    assert await cdp.evaluate('getComputedStyle(document.querySelector("[data-floating-editor-tab][aria-selected=true]")).backgroundColor==="rgb(214, 166, 109)"')
    await cdp.wait_for('document.querySelectorAll("[data-floating-editor-tab]").length===5')
    await cdp.click('[data-floating-editor-tab=ExamineOpen]')
    await cdp.wait_for(frame+'.contentDocument.getElementById("label").textContent==="ExamineOpen"')
    await cdp.wait_for('document.querySelector("[data-editor-mode-switch]")?.getAttribute("aria-checked")==="false" && document.querySelector("[data-editor-mode-label]").textContent==="short"')
    assert await cdp.evaluate('getComputedStyle('+frame+'.contentDocument.getElementById("inline-mode-control")).display==="none"')
    await check_search_replace(cdp, floating=True)
    assert await cdp.evaluate('document.querySelectorAll("[data-editor-modes] button").length===1 && document.querySelector("[data-editor-mode-switch]").getAttribute("role")==="switch"')
    assert await cdp.evaluate('document.querySelector("[data-editor-modes]").getBoundingClientRect().right <= document.querySelector("[data-editor-window] header>button").getBoundingClientRect().left')
    await cdp.click('[data-editor-mode-switch]')
    await cdp.wait_for('document.querySelector(".st-key-execution_mode input[type=checkbox]").checked && document.querySelector("[data-editor-mode-switch]").getAttribute("aria-checked")==="true" && document.querySelector("[data-editor-mode-label]").textContent==="long"')
    await cdp.wait_for('!window.__backtestModeChanging && window.__backtestHistoryMode==="long" && document.querySelector(".st-key-history_mode input[type=checkbox]").checked===true')
    await cdp.wait_for('document.querySelectorAll("[data-editor-metric]").length===0')
    await cdp.click('[data-editor-mode-switch]')
    await cdp.wait_for('!window.__backtestModeChanging && window.__backtestHistoryMode==="short" && document.querySelector("[data-editor-mode-label]").textContent==="short"')
    await cdp.resize_box('document.querySelector("[data-editor-window]")',1000,800)
    assert abs(await cdp.evaluate('document.querySelector("[data-editor-window]").getBoundingClientRect().width')-1000)<12
    await cdp.wait_for('document.querySelectorAll("[data-editor-metric]").length===6')
    assert await cdp.evaluate('getComputedStyle(document.querySelector("[data-editor-metric=TotalProfit] strong")).color==="rgb(214, 166, 109)"')
    before_profit=await cdp.evaluate('document.querySelector("[data-editor-metric=TotalProfit] strong").textContent')
    for edge,dx,dy,dimension,delta in [('w',20,0,'width',-20),('e',-20,0,'width',-20),('n',0,15,'height',-15),('s',0,-15,'height',-15)]:
        before=await cdp.evaluate('document.querySelector("[data-editor-window]").getBoundingClientRect().'+dimension)
        await cdp.resize_edge('[data-editor-resize-edge='+edge+']',dx,dy)
        assert abs(await cdp.evaluate('document.querySelector("[data-editor-window]").getBoundingClientRect().'+dimension)-before-delta)<3
    await cdp.resize_box('document.querySelector("[data-editor-window]")',1000,800)
    await cdp.drag('[data-editor-window] header',40)
    await cdp.evaluate('document.querySelector("[data-editor-window] header>button").click()')
    assert await cdp.evaluate('document.querySelector("[data-editor-window]").getBoundingClientRect().width')>1400
    await cdp.evaluate('document.querySelector("[data-editor-window] header>button").click()')
    assert abs(await cdp.evaluate('document.querySelector("[data-editor-window]").getBoundingClientRect().width')-1000)<12, await cdp.evaluate('document.querySelector("[data-editor-window]").getBoundingClientRect().toJSON()')
    # Change all five frames and submit immediately from the focused editor.
    # The real form must receive even hidden tabs' latest values.
    await cdp.evaluate('Array.from(document.querySelectorAll("iframe")).filter(f=>f.contentWindow.__backtestEditorId).forEach(f=>{const w=f.contentWindow,name=f.contentDocument.getElementById("label").textContent;w.ace.edit("editor").setValue("class "+name+":\\n    value = 19",-1)})')
    await cdp.evaluate(editor+'.focus()')
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',modifiers=2,key='s',code='KeyS',windowsVirtualKeyCode=83)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',modifiers=2,key='s',code='KeyS',windowsVirtualKeyCode=83)
    await cdp.wait_for('document.querySelector(".studio-editor-status")?.textContent.includes("\u5df2\u5132\u5b58") && !!document.querySelector("[data-editor-window]")')
    assert strategy.read_text(encoding='utf-8').count('value = 19')==5
    assert await cdp.evaluate('document.querySelector("[data-qa-executions]").dataset.qaExecutions')=='0'
    await cdp.wait_for('document.querySelector("[data-qa-mode]")?.dataset.qaMode==="short"')
    await cdp.wait_for('!document.querySelector(".st-key-execution_mode input[type=checkbox]").checked && document.querySelector("[data-editor-mode-switch]").getAttribute("aria-checked")==="false" && document.querySelector("[data-editor-mode-label]").textContent==="short"')
    await cdp.wait_for('!window.__backtestModeChanging && window.__backtestHistoryMode==="short" && document.querySelector(".st-key-history_mode input[type=checkbox]").checked===false')
    # Last keystroke, immediately followed by Ctrl+Enter, must be present on disk.
    source='class ExamineOpen:\n    value = 23\n'+'    # keep editor position\n'*160+'    marker = 0\n'
    await cdp.evaluate(editor+'.setValue('+json.dumps(source)+',-1);'+editor+'.gotoLine(121,8,true);'+editor+'.focus()')
    await asyncio.sleep(.15)
    editor_state=await cdp.evaluate('({selection:'+editor+'.selection.toJSON(),scroll:'+editor+'.session.getScrollTop(),rect:document.querySelector("[data-editor-window]").getBoundingClientRect().toJSON()})')
    for _ in range(2):
        await cdp.call('Input.dispatchKeyEvent',type='keyDown',modifiers=2,key='Enter',code='Enter',windowsVirtualKeyCode=13)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',modifiers=2,key='Enter',code='Enter',windowsVirtualKeyCode=13)
    await cdp.wait_for('document.querySelector("[data-qa-executions]")?.dataset.qaExecutions === "1"')
    assert 'value = 23' in strategy.read_text(encoding='utf-8')
    assert await cdp.evaluate('document.querySelector("[data-qa-fresh-executions]").dataset.qaFreshExecutions')=='0'
    assert await cdp.evaluate('document.querySelector(".st-key-backtest_progress").textContent.includes("\u56de\u6e2c\u5b8c\u6210")')
    assert await cdp.evaluate('!!document.querySelector("[data-editor-window]")')
    await cdp.wait_for('document.querySelector("[data-editor-metric=TotalProfit] strong").textContent!=='+json.dumps(before_profit))
    await cdp.wait_for('!!document.querySelector("[data-editor-progress] [role=progressbar]")')
    assert await cdp.evaluate('getComputedStyle(document.querySelector("[data-editor-progress] [role=progressbar]>div>div>div")).backgroundColor==="rgb(53, 149, 107)" && getComputedStyle(document.querySelector(".st-key-backtest_progress [role=progressbar]>div>div>div")).backgroundColor==="rgb(53, 149, 107)"')
    assert await cdp.evaluate('document.querySelector("[data-editor-progress]").getBoundingClientRect().top >= document.querySelector("[data-editor-metric=TotalProfit]").getBoundingClientRect().bottom')
    assert await cdp.evaluate('document.querySelector("[data-editor-metric=TotalProfit] strong").textContent === document.querySelector(".st-key-metric_TotalProfit [data-testid=stMetricValue]").textContent.trim()')
    assert await cdp.evaluate(editor+'.selection.toJSON()') == editor_state['selection']
    assert abs(await cdp.evaluate(editor+'.session.getScrollTop()')-editor_state['scroll'])<2
    current_rect=await cdp.evaluate('document.querySelector("[data-editor-window]").getBoundingClientRect().toJSON()')
    assert all(abs(current_rect[key]-editor_state['rect'][key])<2 for key in ('left','top','width','height'))
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.wait_for('!document.querySelector("[data-editor-window]")')
    await cdp.click_element('Array.from(document.querySelectorAll(".st-key-editor_toolbar [data-testid=stPopoverButton]")).find(b=>b.textContent.includes("\u8cc7\u6599\u64cd\u4f5c"))')
    assert await cdp.evaluate('Array.from(document.querySelectorAll("[data-testid=stPopoverBody] button")).some(b=>b.textContent.includes("\u91cd\u65b0\u8f09\u5165\u7b56\u7565\u8173\u672c"))')
    await cdp.click_element('Array.from(document.querySelectorAll("[data-testid=stPopoverBody] button")).find(b=>b.textContent.trim()==="\u91cd\u65b0\u521d\u59cb\u5316\u4e26\u56de\u6e2c")')
    await cdp.wait_for('document.querySelector("[data-qa-executions]")?.dataset.qaExecutions === "2" && document.querySelector("[data-qa-fresh-executions]")?.dataset.qaFreshExecutions === "1"')
    await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Escape',code='Escape',windowsVirtualKeyCode=27)
    await cdp.evaluate(editor+'.setValue('+json.dumps("class ExamineOpen:\n    value = 999")+',-1)')
    if not await cdp.evaluate('document.querySelector(".st-key-editor_toolbar [data-testid=stPopoverButton]").getAttribute("aria-expanded")==="true"'):
        await cdp.click_element('Array.from(document.querySelectorAll(".st-key-editor_toolbar [data-testid=stPopoverButton]")).find(b=>b.textContent.includes("\u8cc7\u6599\u64cd\u4f5c"))')
    await cdp.click_element('Array.from(document.querySelectorAll("[data-testid=stPopoverBody] button")).find(b=>b.textContent.includes("\u91cd\u65b0\u8f09\u5165\u7b56\u7565\u8173\u672c"))')
    await cdp.wait_for(editor+'.getValue().includes("value = 23") && !'+editor+'.getValue().includes("value = 999")')
    assert await cdp.evaluate('document.querySelector("[data-qa-executions]").dataset.qaExecutions')=='2'
    assert 'value = 23' in strategy.read_text(encoding='utf-8')
    print('Editor workflow: normal resize, floating resize/drag/maximize, Ctrl+S saves five tabs, Ctrl+Enter flushes latest code once')


async def check_line_shortcuts(cdp, initial_code):
    editor='document.querySelector("iframe").contentWindow.ace.edit("editor")'
    text='alpha\nbeta\ngamma'
    async def key(name, code, number, modifiers):
        await cdp.call('Input.dispatchKeyEvent',type='keyDown',key=name,code=code,windowsVirtualKeyCode=number,modifiers=modifiers)
        await cdp.call('Input.dispatchKeyEvent',type='keyUp',key=name,code=code,windowsVirtualKeyCode=number,modifiers=modifiers)
    async def reset():
        await cdp.evaluate(editor+'.setValue('+json.dumps(text)+',-1);'+editor+'.session.getUndoManager().reset();'+editor+'.moveCursorTo(1,2);'+editor+'.focus()')
    await reset()
    await key('ArrowUp','ArrowUp',38,1)
    assert await cdp.evaluate(editor+'.getValue()')=='beta\nalpha\ngamma'
    await key('ArrowDown','ArrowDown',40,1)
    assert await cdp.evaluate(editor+'.getValue()')==text
    await key('ArrowDown','ArrowDown',40,9)
    assert await cdp.evaluate(editor+'.getValue()')=='alpha\nbeta\nbeta\ngamma'
    assert await cdp.evaluate(editor+'.getCursorPosition().row')==2
    await key('z','KeyZ',90,2)
    assert await cdp.evaluate(editor+'.getValue()')==text
    await reset()
    await key('ArrowUp','ArrowUp',38,9)
    assert await cdp.evaluate(editor+'.getValue()')=='alpha\nbeta\nbeta\ngamma'
    assert await cdp.evaluate(editor+'.getCursorPosition().row')==1
    await reset()
    await key('x','KeyX',88,2)
    await cdp.wait_for(editor+'.getValue()==='+json.dumps('alpha\ngamma'))
    await key('v','KeyV',86,2)
    await cdp.wait_for(editor+'.getValue()==='+json.dumps(text))
    await cdp.evaluate(editor+'.selection.setRange({start:{row:0,column:0},end:{row:0,column:2}});'+editor+'.focus()')
    await key('x','KeyX',88,2)
    await cdp.wait_for(editor+'.getValue()==='+json.dumps('pha\nbeta\ngamma'))
    await cdp.evaluate(editor+'.setValue('+json.dumps(initial_code)+',-1);'+editor+'.session.getUndoManager().reset()')
    print('Editor line shortcuts: Alt up/down move; Shift+Alt up/down duplicate; Ctrl+X cuts empty-selection line or selected text; native paste restores line')


async def check():
    if not EDGE.is_file():
        raise RuntimeError('Headless Microsoft Edge is required for this optional check')
    output = ROOT/'runtime/backtester/browser-check'
    output.mkdir(parents=True, exist_ok=True)
    # Keep repeatedly replaced fixture snapshots outside OneDrive file locking.
    with tempfile.TemporaryDirectory(prefix='backtest-browser-', ignore_cleanup_errors=True) as folder:
        temporary = Path(folder)
        fixture = temporary/'editor_form.py'
        initial_code = 'class ExamineOpen:\n    value = 1'
        imports = (
            f'import sys\nsys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n'
            'import streamlit as st\nfrom code_editor import strategy_editor\nimport runpy\n')
        simple_form = (
            'with st.form("fixture"):\n'
            f'    value=strategy_editor("ExamineOpen", {initial_code!r}, "fixture", "code")\n'
            '    if st.form_submit_button("Save"):\n'
            '        st.session_state["saved"]=value\n'
            'st.code(st.session_state.get("saved", "No saved code"))\n')
        import pandas as pd
        from data import save_snapshot, load_snapshot
        strategy = temporary/'strategy.py'
        strategy.write_text(''.join(f'class {name}:\n    value = 1\n\n' for name in
            ['ExamineOpen', 'RaisePosition', 'StopLoss', 'StopProfit', 'StrategyConfig']), encoding='utf-8')
        if '--unified-scroll-only' in sys.argv:
            strategy.write_text(''.join('class '+name+':\n    def rule(self):\n'+
                ''.join(f'        value_{index} = {index}\n' for index in range(510))+'        return value_509\n\n'
                for name in ['ExamineOpen','RaisePosition','StopLoss','StopProfit','StrategyConfig']),encoding='utf-8')
        alternate_strategy = temporary/'alternate.py'
        alternate_source = ''.join(f'class {name}:\n    value = 88\n\n' for name in
            ['ExamineOpen', 'RaisePosition', 'StopLoss', 'StopProfit', 'StrategyConfig'])+'raise RuntimeError("path apply must not execute source")\n'
        alternate_strategy.write_text(alternate_source, encoding='utf-8')
        snapshot = temporary/'latest.pkl'
        times = pd.date_range('2026-01-01 09:00', periods=120, freq='min')
        prices = [16799+(i//5)*2+(i%7) for i in range(120)]
        frame = pd.DataFrame({'Time': times, 'Open': prices, 'High': [v+8 for v in prices],
                              'Low': [v-7 for v in prices], 'Close': [v+2 for v in prices],
                              'Volume': [100+(i%9)*20 for i in range(120)], 'ATR': [7.5]*120, 'name': 'TX'})
        frame['tTime'] = frame.Time.shift(-1)
        records = pd.DataFrame({'name': ['TX']*3, 'open_Time': [times[10], times[40], times[70]],
                                 'close_Time': [times[30], times[60], times[100]],
                                 'entry_price': [16800, 16820, 16830], 'exit_price': [16820, 16810, 16850],
                                 'profit': [20, -10, 20], 'qty': [1]*3, 'trade_type': ['long']*3,
                                 'open_reason': ['建倉 - c1']*3, 'close_reason': ['停利 - c1', '停損 - c1', '停利 - c1']})
        older = records.iloc[[0]].copy()
        older['open_Time'] = pd.Timestamp('2025-01-01 09:00')
        older['close_Time'] = pd.Timestamp('2025-01-01 10:00')
        older['profit'] = 5
        older['open_reason'] = '加碼 - c2' if '--holding-duration-only' in sys.argv else '建倉 - c2'
        records = pd.concat([records, older], ignore_index=True)
        if '--advanced-performance-only' in sys.argv:
            night = frame.copy()
            night['Time'] = night.Time - pd.Timedelta(hours=18)
            frame = pd.concat([night, frame], ignore_index=True)
        tester = SimpleNamespace(KBars_long={'1T': frame}, KBars_short={'1T': frame})
        for run in range(100 if '--drill-many-history' in sys.argv else 2 if '--summary-alignment-only' in sys.argv else 5):
            run_records=records.copy()
            run_records.loc[0, 'profit']+=run
            summary={'TotalTrade': 2127, 'WinRate': 56.46, 'TotalProfit': 476499+run,
                     'ProfitRatio': 2, 'Wins': 2, 'Losses': 1}
            if '--record-deltas-only' in sys.argv:
                summary.update(TotalTrade=2127-run,WinRate=60.-run)
                run_records['drawdown']=[-11.,0.,0.,0.] if run==4 else [0.]*4
                run_records['exit_price']=run_records['exit_price'].astype(float)
                if run!=4:
                    run_records.loc[:1,'exit_price']=run_records.loc[:1,'entry_price']*.98
            saved_result = {'Summary': summary, 'Records': run_records}
            metadata = {}
            if '--advanced-performance-only' in sys.argv:
                from workspace import read_workspace
                source, _, digest, classes = read_workspace(strategy)
                metadata['strategy_version'] = {'sha256': digest, 'source': source.replace('value = 1', f'value = {run+1}'),
                                                'classes': {key: code.replace('value = 1', f'value = {run+1}') for key, code in classes.items()}}
                saved_result['PositionMetadata'] = {'max_qty': {'TX': 3}, 'primary_scale': '1T'}
            save_snapshot(tester, saved_result, snapshot, metadata=metadata, bars_key='browserfixture',history_limit=100 if '--drill-many-history' in sys.argv else 5)
        if '--record-deltas-only' in sys.argv:
            save_snapshot(tester,{'Summary':{'TotalProfit':9000,'TotalTrade':4,'WinRate':50.,'ProfitRatio':2.},
                                 'Records':records},snapshot,mode='long',bars_key='browserfixture')
        comparison_snapshot = temporary/'comparison.pkl'
        mode_snapshot = temporary/'modes.pkl'
        mode_times = pd.date_range('2025-01-01', periods=4, freq='D')
        mode_records = pd.DataFrame({'open_Time':mode_times-pd.Timedelta(hours=1),'close_Time':mode_times,
            'entry_price':100.,'exit_price':[98.5,98.49,96.,100.], 'profit':[-1.5,-1.51,-4.,0.],
            'drawdown':[-11.,-12.,0.,-10.], 'qty':1, 'name':'TX', 'trade_type':'long',
            'open_reason':'建倉 - c1','close_reason':'停利 - c1'})
        for run in range(2):
            for mode, profit in [('long',9000+run),('short',1000+run)]:
                sample=mode_records.copy()
                if mode=='long':
                    sample['exit_price']=101.;sample['drawdown']=[-5.,0.,-20.,0.]
                save_snapshot(tester,{'Summary':{'TotalProfit':profit,'TotalTrade':4,'WinRate':50.,'ProfitRatio':2},
                                     'Records':sample},mode_snapshot,mode=mode,bars_key='modesfixture',history_limit=5)
        engine_settings = temporary/'engine_settings.json'
        engine_settings.write_bytes(Path(__file__).with_name('engine_settings.json').read_bytes())
        for run in range(10):
            save_snapshot(tester, {'Summary': {'TotalTrade': 2127, 'TotalProfit': 476499+run}, 'Records': records},
                          comparison_snapshot, bars_key='comparisonfixture', history_limit=10)
        default_snapshot = mode_snapshot if '--mode-refresh-only' in sys.argv else snapshot
        fixture_source = imports + (
            'from worker import BacktestWorker\n'
            'class FixtureWorker:\n'
            '    protocol_version=BacktestWorker.protocol_version\n'
            '    def close(self): pass\n'
            '    def snapshot_save(self, save_id): return self.saves[save_id]\n'
            '    def execute(self, workspace, output, mode, log, fresh_data=False, progress=None, history_limit=5, preview_thresholds=None):\n'
            '        log.write_text("fixture run", encoding="utf-8")\n'
            + ('        import time\n        progress(stage="features")\n        time.sleep(1.)\n' if '--operations-popover-only' in sys.argv else '') +
            '        progress(stage="simulation",current=50,total=100,elapsed=.2)\n'
            + ('        import time\n        for step in range(1,81):\n            progress(stage="simulation",current=step,total=80,elapsed=step*.06)\n            time.sleep(.06)\n' if '--stop-backtest-only' in sys.argv else '        import time\n        for stage in ["setup","cache","features"]:\n            progress(stage=stage)\n            time.sleep(.45)\n        for step in range(1,21):\n            progress(stage="simulation",current=step,total=20,elapsed=step*.13)\n            time.sleep(1.4 if step==10 else .13)\n        progress(stage="result_processing")\n        time.sleep(.45)\n        progress(stage="saving")\n        time.sleep(.45)\n' if '--editor-progress-only' in sys.argv else '') +
            '        self.calls=getattr(self,"calls",[])+[bool(fresh_data)]\n'
            '        from data import load_snapshot, _atomic_pickle\n'
            '        payload=load_snapshot(output,include_bars=False)\n'
            '        payload["Summary"]["TotalProfit"]+=1\n'
            '        payload["history"][0]["Summary"]=dict(payload["Summary"])\n'
            + ('        from data import save_snapshot\n'
               '        from datetime import datetime, timezone\n'
               '        from concurrent.futures import ThreadPoolExecutor\n'
               '        from result_statistics import risk_counts\n'
               '        if not hasattr(self,"writer"):\n'
               '            self.writer=ThreadPoolExecutor(max_workers=1)\n'
               '            self.saves={}\n'
               '            self.profit=payload["Summary"]["TotalProfit"]-1\n'
               '        self.profit+=1\n'
               '        payload["Summary"]["TotalProfit"]=self.profit\n'
               '        payload["Records"]=payload["Records"].copy()\n'
               '        payload["Records"]["open_reason"]="建倉 - c"+str(80+len(self.calls))\n'
               '        payload["Records"].loc[payload["Records"].index[0],"profit"]+=1000*len(self.calls)\n'
               '        progress(stage="result_ready",summary={**payload["Summary"], **risk_counts(payload["Records"], *preview_thresholds)})\n'
               '        import time\n'
               '        if len(self.calls)==1:\n'
               '            progress(stage="simulation",current=50,total=100,elapsed=.2)\n'
               '            deadline=time.monotonic()+40\n'
               '            while not output.with_suffix(".dispatch-gate").exists() and time.monotonic()<deadline: time.sleep(.02)\n'
               '        save_id=datetime.now(timezone.utc).isoformat()\n'
               '        self.saves[save_id]={"pending":True}\n'
               '        def store():\n'
               '            import time\n'
               '            deadline=time.monotonic()+25\n'
               '            while not output.with_suffix(".write-gate").exists() and time.monotonic()<deadline: time.sleep(.02)\n'
               '            receipt={}\n'
               '            save_snapshot(None,payload,output,mode=mode,bars_key="browserfixture",history_limit=history_limit,created_at=save_id,receipt=receipt)\n'
               '            self.saves[save_id]={"pending":False,"seconds":4.0,"receipt":receipt}\n'
               '        self.writer.submit(store)\n'
               '        viewer={**payload,"created_at":save_id,"mode":mode}\n'
               '        return {"timings":{"worker_total":.2},"reused_features":True,"save_id":save_id,"viewer_result":viewer}\n'
               if '--background-save-only' in sys.argv else
               '        from data import save_snapshot\n'
               '        from result_statistics import risk_counts\n'
               '        progress(stage="result_ready", summary={**payload["Summary"], **risk_counts(payload["Records"], *preview_thresholds)})\n'
               '        __import__("time").sleep(3)\n'
               '        save_snapshot(None, payload, output, mode=mode, bars_key="browserfixture", history_limit=history_limit)\n'
               if '--result-preview-only' in sys.argv else '        _atomic_pickle(payload,output)\n') +
            '        return {"timings":{"worker_total":.2},"reused_features":True}\n'
            'if st.query_params.get("studio") == "1":\n'
            '    import preferences\n'
            '    import engine_runtime\n'
            + ('    import strategy_review\n'
               '    class ValidationFixture:\n'
               '        def execute(self, *args, progress, validation):\n'
               '            progress(stage="樣本外驗證",current=2,total=2)\n'
               '            return {"validation":[{"區間":"樣本外","交易筆數":3}],"strategy_sha256":"fixture","mode":"short"}\n'
               '        def close(self): pass\n'
               '    strategy_review.BacktestWorker=ValidationFixture\n' if '--advanced-performance-only' in sys.argv else '')
            + ('    import statistics_ui\n    from ui import dataframe as _qa_table\n    statistics_ui.dataframe=lambda *args,**kw: _qa_table(*args,**{k:v for k,v in kw.items() if k!="on_selection_change"})\n' if '--legacy-drill-callback' in sys.argv else '') +
            f'    engine_runtime.SETTINGS_PATH=__import__("pathlib").Path({str(engine_settings)!r})\n'
            f'    preferences.PREFERENCES_PATH=__import__("pathlib").Path({str(temporary/"preferences.json")!r})\n'
            f'    preferences.FILTERS_PATH=__import__("pathlib").Path({str(temporary/"filter_preferences.json")!r})\n'
            + ('    import workspace\n'
               f'    workspace.ROOT=__import__("pathlib").Path({str(temporary)!r})\n'
               if {'--stop-backtest-only', '--result-preview-only', '--background-save-only',
                   '--editor-progress-only'}.intersection(sys.argv) else '')
            + ('    import worker\n'
               '    worker.BacktestWorker=FixtureWorker\n' if '--stop-backtest-only' in sys.argv
               else '    st.session_state.setdefault("backtest_worker", FixtureWorker())\n') +
            '    if not preferences.load_source_paths():\n'
            f'        st.session_state.setdefault("workspace_path", {str(strategy)!r})\n'
            '        if st.session_state.get("_qa_source_mode")!=st.query_params.get("compare", "0"):\n'
            f'            st.session_state["snapshot_path"]={str(comparison_snapshot)!r} if st.query_params.get("compare")=="1" else {str(default_snapshot)!r}\n'
            '            st.session_state["_qa_source_mode"]=st.query_params.get("compare", "0")\n'
            '    st.session_state["_qa_started_runs"]=st.session_state.get("_qa_started_runs",0)+1\n'
            f'    runpy.run_path({str(Path(__file__).with_name("app.py"))!r}, run_name="__main__")\n'
            '    st.markdown(f\'<span data-qa-started="{st.session_state["_qa_started_runs"]}" hidden></span>\',unsafe_allow_html=True)\n'
            '    st.session_state["_qa_runs"]=st.session_state.get("_qa_runs",0)+1\n'
            '    st.markdown(f\'<span data-qa-runs="{st.session_state["_qa_runs"]}" hidden></span>\',unsafe_allow_html=True)\n'
            '    st.markdown(f\'<span data-qa-executions="{len(getattr(st.session_state.get("backtest_worker"),"calls",[]))}" hidden></span>\',unsafe_allow_html=True)\n'
            '    st.markdown(f\'<span data-qa-fresh-executions="{sum(getattr(st.session_state.get("backtest_worker"),"calls",[]))}" hidden></span>\',unsafe_allow_html=True)\n'
            '    st.markdown(f\'<span data-qa-mode="{st.session_state.get("execution_mode", "short")}" hidden></span>\',unsafe_allow_html=True)\n'
            'elif "table_rows" in st.query_params:\n'
            '    import pandas as pd\n'
            '    from ui import dataframe\n'
            '    st.set_page_config(layout="wide")\n'
            '    dataframe(pd.DataFrame({"value": range(int(st.query_params["table_rows"]))}), height=500, key="height_check")\n'
            'else:\n') + textwrap.indent(simple_form, '    ')
        compile(fixture_source, str(fixture), 'exec')
        fixture.write_text(fixture_source, encoding='utf-8')
        streamlit = subprocess.Popen([sys.executable, '-m', 'streamlit', 'run', str(fixture),
            '--server.headless=true', '--server.port=18502', '--server.address=127.0.0.1',
            '--browser.gatherUsageStats=false'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW)
        browser = subprocess.Popen([str(EDGE), '--headless=new', '--disable-gpu', '--no-first-run',
            '--no-default-browser-check', '--disable-extensions', '--disable-background-networking',
            '--remote-debugging-port=19225', '--window-size=1280,1000',
            '--user-data-dir='+str(temporary/'profile'), 'about:blank'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        cdp = None
        try:
            deadline = time.monotonic()+15
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen('http://127.0.0.1:19225/json', timeout=1) as response:
                        pages = json.load(response)
                    page = next(item for item in pages if item['type'] == 'page')
                    break
                except (OSError, StopIteration):
                    await asyncio.sleep(.15)
            else:
                raise RuntimeError('Edge remote debugging did not start')
            cdp = CDP(await websocket_connect(page['webSocketDebuggerUrl']))
            await cdp.call('Page.enable')
            if '--editor-persistence-only' in sys.argv:
                await self_check_editor_persistence(cdp,strategy)
                return
            if '--background-save-only' in sys.argv:
                await cdp.call('Emulation.setDeviceMetricsOverride', width=1440, height=1100, deviceScaleFactor=1, mobile=False)
                await cdp.call('Page.navigate', url='http://127.0.0.1:18502/?studio=1&view=workspace')
                await check_background_save(cdp, snapshot)
                return
            if '--result-preview-only' in sys.argv:
                await cdp.call('Emulation.setDeviceMetricsOverride', width=1440, height=1100, deviceScaleFactor=1, mobile=False)
                await cdp.call('Page.addScriptToEvaluateOnNewDocument', source="""(() => {
                    window.__previewDocumentScans=0;
                    const query=Document.prototype.querySelector;
                    Document.prototype.querySelector=function(selector){
                        if(selector.includes('[data-studio-backtest-preview]'))window.__previewDocumentScans++;
                        return query.call(this,selector);
                    };
                })()""")
                await cdp.call('Page.navigate', url='http://127.0.0.1:18502/?studio=1&view=workspace')
                await cdp.wait_for('!!document.querySelector(".st-key-editor_run button")')
                await check_result_preview(cdp,snapshot)
                return
            if '--mode-refresh-only' in sys.argv:
                await cdp.call('Emulation.setDeviceMetricsOverride', width=1440, height=1100, deviceScaleFactor=1, mobile=False)
                await cdp.call('Page.navigate', url='http://127.0.0.1:18502/?studio=1&view=workspace')
                await cdp.wait_for('!!document.querySelector(".st-key-history_mode input")')
                await check_mode_refresh(cdp)
                return
            if '--holding-duration-only' in sys.argv:
                await cdp.call('Emulation.setDeviceMetricsOverride', width=1440, height=900, deviceScaleFactor=1, mobile=False)
                await cdp.call('Page.navigate', url='http://127.0.0.1:18502/?studio=1&view=workspace')
                await cdp.wait_for('!!document.querySelector("[data-resizable-layout=workspace] .studio-analysis-jumps")')
                await check_holding_duration(cdp)
                return
            if '--formula-editor-only' in sys.argv:
                await cdp.call('Emulation.setDeviceMetricsOverride', width=1440, height=1200, deviceScaleFactor=1, mobile=False)
                await cdp.call('Page.navigate', url='http://127.0.0.1:18502/?studio=1&view=trades')
                await cdp.wait_for('!!document.querySelector(".st-key-kbar_view")')
                await check_formula_resize(cdp)
                return
            await cdp.call('Page.navigate', url=(Path(__file__).with_name('editor')/'index.html').as_uri())
            await cdp.wait_for('typeof ace !== "undefined" && !!ace.edit("editor").getValue()')
            sample = 'class StrategyConfig:\n    def check(self):\n        if True:\n            for i in range(3):\n                print(i)\n        return True\n'
            await cdp.evaluate('ace.edit("editor").setValue('+json.dumps(sample)+', -1)')
            for level in [1, 2, 3, 4]:
                await cdp.evaluate(f'(()=>{{const s=document.getElementById("fold-level");s.value="{level}";s.dispatchEvent(new Event("change"));}})()')
                assert await cdp.evaluate('ace.edit("editor").session.getAllFolds().length') == 1
            await cdp.evaluate('(()=>{const s=document.getElementById("fold-level");s.value="all";s.dispatchEvent(new Event("change"));})()')
            await cdp.call('Input.dispatchKeyEvent', type='keyDown', key='k', code='KeyK', modifiers=2)
            await cdp.call('Input.dispatchKeyEvent', type='keyDown', key='2', code='Digit2', modifiers=2)
            assert await cdp.evaluate('ace.edit("editor").session.getAllFolds().length') == 1
            print('Ace: fold levels 1-4 and Ctrl+K Ctrl+2 passed')
            import pandas as pd
            from kbar_panels import build_kbar_panels
            from performance_panels import price_panel
            import plotly.graph_objects as go
            bars = pd.DataFrame({'Time': pd.date_range('2026-11-12 09:00', periods=2, freq='min'),
                                 'open': [16799, 16800], 'high': [16821, 16822],
                                 'low': [16786, 16790], 'close': [16812, 16815], 'volume': [100, 110]})
            plot = temporary/'ohlc.html'
            daily = bars.set_index(pd.date_range('2026-11-12', periods=len(bars)))
            for label, figure in [
                ('KBar', build_kbar_panels(bars, (), None, None, False, 'light')['price'][1]),
                ('Performance', go.Figure(price_panel('browser-candle-hover', 'light', 'warm', daily))),
            ]:
                plot = temporary/(label+'-ohlc.html')
                figure.write_html(plot, include_plotlyjs=True)
                await cdp.call('Page.navigate', url=plot.as_uri())
                await cdp.wait_for('!!document.querySelector(".plotly-graph-div")?._fullLayout')
                point = await cdp.evaluate('(()=>{const g=document.querySelector(".plotly-graph-div"),r=g.getBoundingClientRect(),l=g._fullLayout,candle=g.calcdata[0][0];return {x:r.left+l.xaxis._offset+l.xaxis.c2p(candle.pos),y:r.top+l.yaxis._offset+l.yaxis.c2p(candle.yc)};})()')
                await cdp.call('Input.dispatchMouseEvent', type='mouseMoved', **point)
                await cdp.wait_for('document.querySelector(".hoverlayer")?.textContent.includes("16,799")')
                hover = await cdp.evaluate('document.querySelector(".hoverlayer").textContent')
                assert all(part in hover for part in ['2026 Nov 12', '16,799', '16,821', '16,786', '16,812']), (label, hover)
                assert 'OHLC' not in hover and '日K' not in hover, (label, hover)
                if label == 'KBar':
                    assert '2026 Nov 12 09:00' in hover, hover
            print('Both K-line hovers show the formatted date and full prices without the trace name')
            if '--candle-hover-only' in sys.argv:
                return
            from ui import style_figure
            style_figure(go.Figure([
                go.Scatter(x=[0, 1], y=[16799.1234567, 250000], name='sma'),
                go.Bar(x=[0, 1], y=[476499, 1000000.1], name='balance')
            ])).write_html(plot, include_plotlyjs=True)
            await cdp.call('Page.navigate', url=plot.as_uri())
            await cdp.wait_for('!!document.querySelector(".plotly-graph-div")?._fullLayout')
            for curve, point, expected in [(0, 0, '16,799.12346'), (0, 1, '250,000'), (1, 1, '1,000,000.1')]:
                await cdp.evaluate('Plotly.Fx.hover(document.querySelector(".plotly-graph-div"),'+json.dumps([dict(curveNumber=curve,pointNumber=point)])+')')
                await cdp.wait_for('document.querySelector(".hoverlayer")?.textContent.includes('+json.dumps(expected)+')')
            print('All chart values: grouped full numbers, rounded to at most five decimals, no trailing zeros')
            # Browser bridge test: set code in the iframe, then submit the real Streamlit form.
            deadline = time.monotonic()+15
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen('http://127.0.0.1:18502/_stcore/health', timeout=1):
                        break
                except OSError:
                    await asyncio.sleep(.1)
            await cdp.call('Page.navigate', url='http://127.0.0.1:18502')
            await cdp.wait_for('document.querySelector("iframe")?.contentWindow?.ace !== undefined')
            await cdp.wait_for('document.querySelector("iframe").contentWindow.ace.edit("editor").getValue().includes("value = 1")')
            fixture_editor='document.querySelector("iframe").contentWindow.ace.edit("editor")'
            await check_line_shortcuts(cdp, initial_code)
            await cdp.evaluate(fixture_editor+'.undo()')
            assert await cdp.evaluate(fixture_editor+'.getValue()') == initial_code
            await cdp.evaluate(fixture_editor+'.navigateFileEnd();'+fixture_editor+'.insert("\\n# first edit");'+fixture_editor+'.session.markUndoGroup()')
            await cdp.evaluate(fixture_editor+'.insert("\\n# second edit");'+fixture_editor+'.session.markUndoGroup()')
            await cdp.evaluate(fixture_editor+'.undo()')
            assert await cdp.evaluate(fixture_editor+'.getValue()') == initial_code+'\n# first edit'
            # Recreate the component without closing the browser tab; retain both stacks.
            await cdp.call('Page.reload')
            await cdp.wait_for('document.querySelector("iframe")?.contentWindow?.ace !== undefined')
            await cdp.wait_for(fixture_editor+'.getValue().includes("first edit")')
            await cdp.evaluate(fixture_editor+'.focus()')
            await cdp.call('Input.dispatchKeyEvent',type='keyDown',modifiers=2,key='y',code='KeyY',windowsVirtualKeyCode=89)
            await cdp.call('Input.dispatchKeyEvent',type='keyUp',modifiers=2,key='y',code='KeyY',windowsVirtualKeyCode=89)
            assert await cdp.evaluate(fixture_editor+'.getValue()') == initial_code+'\n# first edit\n# second edit'
            await cdp.evaluate(fixture_editor+'.undo();'+fixture_editor+'.undo();'+fixture_editor+'.undo()')
            assert await cdp.evaluate(fixture_editor+'.getValue()') == initial_code
            print('Editor history: initial undo preserves script; undo / redo stacks survive component reload')
            await cdp.evaluate('document.querySelector("iframe").contentWindow.ace.edit("editor").setValue('+json.dumps('class ExamineOpen:\n    value = 9')+', -1)')
            await asyncio.sleep(.2)
            await cdp.evaluate('Array.from(document.querySelectorAll("button")).find(button=>button.textContent.trim()==="Save").click()')
            await cdp.wait_for('document.body.innerText.includes("value = 9")')
            # Headless native fullscreen can leave an unresolved permission request.
            # Exercise the production same-origin fallback deterministically instead.
            await cdp.evaluate('document.querySelector("iframe").contentDocument.documentElement.requestFullscreen=()=>Promise.reject(new Error("test restricted fullscreen policy"))')
            await cdp.evaluate('document.querySelector("iframe").contentDocument.getElementById("expand").click()')
            await cdp.wait_for('document.querySelector("iframe").contentDocument.body.classList.contains("expanded")')
            await cdp.wait_for('!!document.querySelector("iframe").contentDocument.fullscreenElement || document.querySelector("iframe").style.position === "fixed"')
            await cdp.evaluate('document.querySelector("iframe").contentDocument.dispatchEvent(new KeyboardEvent("keydown",{key:"Escape",bubbles:true}))')
            await cdp.wait_for('!document.querySelector("iframe").contentDocument.body.classList.contains("expanded")')
            print('Streamlit: edited source submitted intact; embedded expansion and Esc passed')
            await cdp.evaluate('localStorage.setItem("backtester-panels-v2:workspace",JSON.stringify({ratio:1/3,left:-80,right:-60}))')
            await cdp.call('Page.navigate', url='http://127.0.0.1:18502/?studio=1')
            await cdp.call('Emulation.setDeviceMetricsOverride', width=1440, height=1200, deviceScaleFactor=1, mobile=False)
            await cdp.wait_for('document.body.innerText.includes("\u7b56\u7565\u56de\u6e2c\u5de5\u4f5c\u5340") && document.querySelectorAll("[data-testid=stMetric]").length===6')
            await cdp.wait_for('document.querySelectorAll("[data-resizable-layout=workspace]>.studio-panel-resizer").length===1')
            if '--design-options-only' in sys.argv:
                await check_design_options(cdp, output)
                return
            if '--ui-memory-only' in sys.argv:
                await check_ui_presentation_memory(cdp)
                return
            if '--kbar-panels-only' in sys.argv:
                await check_independent_kbar_panels(cdp, output)
                return
            if '--history-compact-only' in sys.argv:
                await check_compact_history(cdp, output)
                return
            if '--roundness-only' in sys.argv:
                await check_roundness(cdp, output)
                return
            if '--roundness-repeat-only' in sys.argv:
                await check_roundness_repeat(cdp, output)
                return
            if '--custom-appearance-only' in sys.argv:
                await check_custom_appearance(cdp, output)
                return
            if '--advanced-performance-only' in sys.argv:
                await check_advanced_performance(cdp, strategy, snapshot)
                return
            if '--editor-progress-only' in sys.argv:
                await check_floating_progress(cdp)
                return
            if '--unified-scroll-only' in sys.argv:
                await check_unified_scroll(cdp)
                return
            if '--stop-backtest-only' in sys.argv:
                await check_stop_backtest(cdp)
                return
            if '--summary-alignment-only' in sys.argv:
                await check_summary_alignment(cdp)
                return
            if '--chart-settings-only' in sys.argv:
                await check_chart_settings(cdp)
                return
            if '--trade-selection-only' in sys.argv:
                await check_trade_selection_persistence(cdp)
                return
            if '--record-deltas-only' in sys.argv:
                await check_record_deltas(cdp, output)
                return
            if '--operations-popover-only' in sys.argv:
                await check_operations_popover(cdp)
                return
            if '--drill-performance-only' in sys.argv:
                await check_drill_performance(cdp)
                return
            if '--split-first-paint-only' in sys.argv:
                await check_split_first_paint(cdp, output)
                return
            if '--analysis-navigation-only' in sys.argv:
                await check_analysis_navigation(cdp, output)
                return
            if '--performance-panels-only' in sys.argv:
                await check_performance_panels(cdp, output)
                return
            if '--settings-dialog-only' in sys.argv:
                await check_settings_dialog(cdp, output)
                return
            if '--history-clear-only' in sys.argv:
                await check_history_clear(cdp, output)
                return
            if '--history-layout-only' in sys.argv:
                await check_history_layout(cdp, output)
                return
            if '--indicator-persistence-only' in sys.argv:
                await check_indicator_persistence(cdp, output)
                return
            if '--editor-workflow-only' in sys.argv:
                await self_check_editor_workflow(cdp, strategy)
                return
            await cdp.wait_for('!!document.querySelector("[data-history-delete]")')
            assert await cdp.evaluate('getComputedStyle(document.querySelector(".st-key-metric_TotalProfit [data-testid=stMetricValue]")).color==="rgb(214, 166, 109)" && getComputedStyle(document.querySelector(".st-key-metric_WinRate [data-testid=stMetricValue]")).color==="rgb(48, 44, 38)"')
            assert await cdp.evaluate('(()=>{const c=document.querySelector(".st-key-execution_mode label[data-baseweb=checkbox]"),t=c.firstElementChild,p=c.querySelector("[data-testid=stWidgetLabel] p"),scale=Number(getComputedStyle(document.documentElement).getPropertyValue("--studio-ui-scale"))||1;return Math.abs(t.getBoundingClientRect().width-38*scale)<.1 && Math.abs(t.getBoundingClientRect().height-22*scale)<.1 && getComputedStyle(p,"::after").content===\'"short"\'})()')
            await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',x=5,y=5)
            await cdp.evaluate('document.activeElement?.blur()')
            await cdp.wait_for('getComputedStyle(document.querySelector("[data-history-delete]")).opacity==="0"')
            hover_point=await cdp.evaluate('(()=>{const r=document.querySelector("[data-history-delete]").parentElement.getBoundingClientRect();return {x:r.left+30,y:r.top+r.height/2}})()')
            await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',**hover_point)
            await cdp.wait_for('getComputedStyle(document.querySelector("[data-history-delete]")).opacity==="1"')
            assert await cdp.evaluate('(()=>{const d=document.querySelector("[data-history-delete]"),c=d.parentElement.querySelector("[data-history-card]"),r=d.getBoundingClientRect(),s=c.getBoundingClientRect(),scale=Number(getComputedStyle(document.documentElement).getPropertyValue("--studio-ui-scale"))||1;return Math.abs(r.top+r.height/2-s.top-s.height/2)<1 && Math.abs(r.height-24*scale)<.1 && parseFloat(getComputedStyle(c).paddingRight)>=66})()')
            assert await cdp.evaluate('(()=>{const d=document.querySelector("[data-history-delete]").getBoundingClientRect(),p=document.querySelector("[data-history-mark]").getBoundingClientRect();return d.right<p.left && Math.abs(d.top-p.top)<1})()')
            await cdp.click('.st-key-history_records .stButton>button:not([data-history-delete]):not([data-history-mark])')
            await cdp.wait_for('!!document.querySelector(".studio-summary-preview")')
            assert await cdp.evaluate('(()=>{const p=document.querySelector(".studio-summary-preview").getBoundingClientRect(),r=document.querySelector(".st-key-history_records").getBoundingClientRect();return p.top-r.bottom>=4 && p.top-r.bottom<=8})()')
            assert await cdp.evaluate('document.querySelector(".studio-summary-preview").textContent.includes("476,503") && document.querySelector(".studio-summary-preview").textContent.includes("2,127")')
            await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
            await cdp.wait_for('!document.querySelector(".studio-summary-preview")')
            await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',x=5,y=5)
            first_card='document.querySelector(".st-key-history_records .stButton>button:not([data-history-delete]):not([data-history-mark])")'
            point=await cdp.evaluate('(()=>{const r=('+first_card+').getBoundingClientRect();return {x:r.left+30,y:r.top+12}})()')
            await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',**point)
            await cdp.wait_for('!!document.querySelector(".studio-summary-preview")')
            point=await cdp.evaluate('(()=>{const r=document.querySelector(".studio-summary-preview").getBoundingClientRect();return {x:r.left+30,y:r.top+40}})()')
            await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',**point)
            await asyncio.sleep(.3)
            assert await cdp.evaluate('!!document.querySelector(".studio-summary-preview")')
            await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',x=5,y=5)
            await cdp.wait_for('!document.querySelector(".studio-summary-preview")')
            print('Summary: grouped full table on hover, remains readable while hovered, pins and closes with Escape')
            await self_check_editor_workflow(cdp, strategy)
            if '--editor-workflow-only' in sys.argv:
                return
            await cdp.check_chart_controls('performance_timeline')
            measure='(()=>{const g=document.querySelector("[data-resizable-layout=workspace]"),c=g.querySelectorAll(":scope > [data-testid=stColumn]");return {left:c[0].getBoundingClientRect().width,right:c[1].getBoundingClientRect().width,total:g.getBoundingClientRect().width,x:g.getBoundingClientRect().x}})()'
            before=await cdp.evaluate(measure)
            print('Full-width layout:',json.dumps(await cdp.evaluate('(()=>{const g=document.querySelector("[data-resizable-layout=workspace]"),m=document.querySelector("[data-testid=stMain]"),b=document.querySelector("[data-testid=stMainBlockContainer]");return {group:g.getBoundingClientRect().toJSON(),main:m.getBoundingClientRect().toJSON(),block:b.getBoundingClientRect().toJSON(),padding:getComputedStyle(b).padding}})()')))
            await cdp.wait_for('document.querySelector(".st-key-global_header").parentElement.style.position === "sticky"')
            assert await cdp.evaluate('document.querySelector(".st-key-global_header").getBoundingClientRect().height') <= 320
            assert await cdp.evaluate('(()=>{const file=document.querySelector(".studio-brand-inline span").getBoundingClientRect(),nav=document.querySelector(".st-key-top_navigation label[data-baseweb=radio]").getBoundingClientRect();return nav.left>=file.right && nav.left-file.right<=30})()')
            assert await cdp.evaluate('document.querySelector(".st-key-global_summary").getBoundingClientRect().top > document.querySelector(".st-key-global_history").getBoundingClientRect().bottom')
            assert await cdp.evaluate('getComputedStyle(document.querySelector(".st-key-global_summary")).borderTopWidth') == '1px'
            assert await cdp.evaluate('document.querySelector(".st-key-history_records").getBoundingClientRect().top >= document.querySelector(".studio-history-title").getBoundingClientRect().bottom+5')
            assert await cdp.evaluate('new Set(Array.from(document.querySelectorAll(".st-key-history_records .stButton>button:not([data-history-delete]):not([data-history-mark])")).map(button=>button.getBoundingClientRect().top)).size') == 1
            top_before=await cdp.evaluate('document.querySelector(".st-key-global_header").getBoundingClientRect().top')
            await cdp.evaluate('document.querySelector("[data-testid=stMain]").scrollTop=500')
            assert abs(await cdp.evaluate('document.querySelector(".st-key-global_header").getBoundingClientRect().top')-top_before)<1
            await cdp.evaluate('document.querySelector("[data-testid=stMain]").scrollTop=0')
            await cdp.click('.st-key-source_settings button')
            await cdp.wait_for('!!document.querySelector("[data-testid=stPopoverBody] input")')
            await cdp.evaluate('Promise.all(document.querySelector("[data-testid=stPopoverBody]").getAnimations({subtree:true}).map(animation=>animation.finished.catch(()=>{}))).then(()=>true)')
            await cdp.wait_for('getComputedStyle(document.querySelector("[data-testid=stPopoverBody]")).opacity === "1"')
            assert await cdp.evaluate('getComputedStyle(document.querySelector("[data-testid=stPopoverBody]").firstElementChild).backgroundColor') == 'rgb(255, 254, 250)'
            assert await cdp.evaluate('Array.from(document.querySelectorAll("[data-testid=stPopoverBody] input")).some(input=>input.value.endsWith("strategy.py"))')
            assert await cdp.evaluate('Array.from(document.querySelectorAll("[data-testid=stPopoverBody] input")).some(input=>input.value.endsWith("latest.pkl"))')
            assert await cdp.evaluate('document.querySelector(".st-key-history_limit_draft input").type') == 'number'
            assert await cdp.evaluate('document.querySelector(".st-key-history_limit_draft input").max') == '100'
            assert await cdp.evaluate('(()=>{const buttons=Array.from(document.querySelectorAll(".st-key-history_limit_draft button"));return buttons.length===2 && buttons.every(button=>{const svg=button.querySelector("svg"),s=svg&&getComputedStyle(svg);return svg && s.display!=="none" && svg.getBoundingClientRect().width>=12})})()')
            await cdp.click_element('document.querySelectorAll(".st-key-history_limit_draft button")[1]')
            await cdp.wait_for('document.querySelector(".st-key-history_limit_draft input").value === "6"')
            await cdp.click_element('document.querySelectorAll(".st-key-history_limit_draft button")[0]')
            await cdp.wait_for('document.querySelector(".st-key-history_limit_draft input").value === "5"')
            assert await cdp.evaluate('(()=>{const p=document.querySelector("[data-testid=stPopoverBody]").getBoundingClientRect(),b=document.querySelector(".st-key-settings_footer button").getBoundingClientRect();return b.left>p.left+p.width/2 && p.right-b.right>=0 && p.right-b.right<50 && p.bottom-b.bottom>=0 && p.bottom-b.bottom<60})()')
            popup=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
            (output/'app-source-settings.png').write_bytes(base64.b64decode(popup['data']))
            await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
            await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Escape',code='Escape',windowsVirtualKeyCode=27)
            await cdp.wait_for('!document.querySelector("[data-testid=stPopoverBody]")')
            print('Shared header: compact height, five records per row, sticky while scrolling, settings paths and Escape passed')
            shot=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
            (output/'header-layout.png').write_bytes(base64.b64decode(shot['data']))
            assert abs(before['left']/before['right']-.5)<.02
            assert await cdp.evaluate('(()=>{const g=document.querySelector("[data-resizable-layout=workspace]"),line=g.querySelector("[data-resize-kind=center] span").getBoundingClientRect(),a=document.querySelector(".st-key-workspace_left").getBoundingClientRect(),b=document.querySelector(".st-key-workspace_right").getBoundingClientRect();return line.left-a.right>=20 && b.left-line.right>=20})()')
            assert await cdp.evaluate('(()=>{const g=document.querySelector("[data-resizable-layout=workspace]").getBoundingClientRect(),m=document.querySelector("[data-testid=stMain]").getBoundingClientRect();return g.left-m.left<20 && m.right-g.right<20})()')
            editor_y=await cdp.evaluate('document.querySelector(".st-key-workspace_left").querySelector("h1,h2,h3").getBoundingClientRect().y')
            metric_y=await cdp.evaluate('document.querySelector("[data-testid=stMetric]").getBoundingClientRect().y')
            assert metric_y<editor_y
            assert not await cdp.evaluate('Array.from(document.querySelectorAll("summary")).some(el=>el.textContent.trim()==="\u5b8c\u6574 Summary")')
            await cdp.check_independent_scroll('workspace')
            before_execute=int(await cdp.evaluate('document.querySelector("[data-qa-executions]").dataset.qaExecutions'))
            await cdp.click_element('Array.from(document.querySelectorAll("button")).find(button=>button.textContent.trim()==="\u57f7\u884c\u56de\u6e2c")')
            await cdp.wait_for('Number(document.querySelector("[data-qa-executions]")?.dataset.qaExecutions) === '+str(before_execute+1))
            await cdp.wait_for('!!document.querySelector(".st-key-backtest_progress [role=progressbar]")')
            await cdp.wait_for('document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
            assert await cdp.evaluate('(()=>{const p=document.querySelector(".st-key-backtest_progress").getBoundingClientRect(),summary=document.querySelector(".st-key-global_summary").getBoundingClientRect(),metrics=document.querySelector(".st-key-metric_TotalProfit").getBoundingClientRect();return p.top>=metrics.bottom && Math.abs(p.left-summary.left)<3 && Math.abs(p.right-summary.right)<3 && !document.querySelector(".st-key-editor_toolbar .st-key-backtest_progress")})()')
            assert await cdp.evaluate('Array.from(document.querySelectorAll(".st-key-backtest_progress [role=progressbar] *")).some(el=>getComputedStyle(el).backgroundColor === "rgb(53, 149, 107)")')
            assert await cdp.evaluate('getComputedStyle(document.querySelector(".st-key-backtest_progress [role=progressbar]>div>div>div")).backgroundColor==="rgb(53, 149, 107)"')
            print('Progress: below pinned performance metrics, full width, green fill')
            run_count=await cdp.evaluate('document.querySelector("[data-qa-runs]").dataset.qaRuns')
            await cdp.drag('[data-layout=workspace][data-resize-kind=center]',50)
            centered=await cdp.evaluate(measure)
            assert centered['left']>before['left']+35 and centered['right']<before['right']-35
            assert abs(centered['total']-before['total'])<1 and abs(centered['x']-before['x'])<1
            assert await cdp.evaluate('document.querySelectorAll("[data-resize-kind=left],[data-resize-kind=right]").length') == 0
            assert await cdp.evaluate('document.querySelector("[data-qa-runs]").dataset.qaRuns') == run_count
            print('Panels: only center divider remains; resizing preserves full-width bounds without rerunning Python')
            await cdp.wait_for('Array.from(document.querySelectorAll("iframe")).some(frame=>frame.contentWindow?.ace !== undefined)')
            await cdp.evaluate('Array.from(document.querySelectorAll("button[role=tab]")).find(button=>button.textContent.trim()==="StrategyConfig").click()')
            visible_editor = 'Array.from(document.querySelectorAll("iframe")).find(frame=>frame.getBoundingClientRect().width>0 && frame.contentWindow.ace).contentWindow.ace.edit("editor")'
            await cdp.wait_for(visible_editor+'.getValue().includes("class StrategyConfig")')
            await cdp.evaluate(visible_editor+'.setValue('+json.dumps('class StrategyConfig:\n    value = 42')+',-1)')
            await cdp.evaluate('Array.from(document.querySelectorAll("button[role=tab]")).find(button=>button.textContent.trim()==="ExamineOpen").click()')
            await cdp.evaluate('Array.from(document.querySelectorAll("button[role=tab]")).find(button=>button.textContent.trim()==="StrategyConfig").click()')
            assert await cdp.evaluate(visible_editor+'.getValue().includes("value = 42")')
            for appearance, label in [('light', '\u6dfa\u8272'), ('oled', 'OLED \u6df1\u8272')]:
                await cdp.choose_appearance(label)
                await cdp.wait_for(f'!!document.querySelector("[data-studio-appearance={appearance}]")')
                expected = 'rgb(0, 0, 0)' if appearance == 'oled' else 'rgb(243, 240, 233)'
                assert await cdp.evaluate('getComputedStyle(document.querySelector(".stApp")).backgroundColor') == expected
                await cdp.wait_for('document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
                expected_button = 'rgb(201, 179, 147)' if appearance == 'oled' else 'rgb(119, 101, 79)'
                await cdp.wait_for('getComputedStyle(Array.from(document.querySelectorAll("button")).find(button=>button.textContent.trim()==="\u57f7\u884c\u56de\u6e2c")).backgroundColor==='+json.dumps(expected_button))
                assert await cdp.evaluate('document.documentElement.scrollWidth <= innerWidth')
                await check_dropdown_keyboard(cdp, appearance)
                tooltip_target = 'document.querySelector(".st-key-execution_mode [data-testid=stTooltipHoverTarget]")'
                await cdp.evaluate('('+tooltip_target+').scrollIntoView({block:"center"})')
                await asyncio.sleep(.2)
                await cdp.wait_for('(()=>{const el='+tooltip_target+',r=el.getBoundingClientRect();return el.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2))})()')
                point = await cdp.evaluate('(()=>{const r=('+tooltip_target+').getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2}})()')
                await cdp.call('Input.dispatchMouseEvent', type='mouseMoved', x=5, y=5)
                await cdp.call('Input.dispatchMouseEvent', type='mouseMoved', **point)
                await cdp.wait_for('!!document.querySelector("[data-testid=stTooltipContent]")')
                assert await cdp.evaluate('document.querySelector("[data-testid=stTooltipContent]").textContent.includes("StrategyConfig.mode")')
                if appearance == 'light':
                    assert await cdp.evaluate('getComputedStyle(document.querySelector("[data-testid=stTooltipContent]").parentElement).backgroundColor') == 'rgb(255, 254, 250)'
                    assert await cdp.evaluate('getComputedStyle(document.querySelector("[data-testid=stTooltipContent] p")).color') == 'rgb(48, 44, 38)'
                image = await cdp.call('Page.captureScreenshot', format='png', captureBeyondViewport=False)
                (output/f'app-tooltip-{appearance}.png').write_bytes(base64.b64decode(image['data']))
                await cdp.call('Input.dispatchMouseEvent', type='mouseMoved', x=5, y=5)
                heading_help = 'document.querySelector(".st-key-workspace_right [data-testid=stTooltipHoverTarget]")'
                assert await cdp.evaluate('getComputedStyle('+heading_help+'.querySelector("svg")).fill') == ('rgb(244, 239, 230)' if appearance=='oled' else 'rgb(48, 44, 38)')
                assert await cdp.evaluate('getComputedStyle('+heading_help+',"::after").content')=='"?"'
                await cdp.evaluate(heading_help+'.scrollIntoView({block:"center"})')
                point=await cdp.evaluate('(()=>{const r='+heading_help+'.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2}})()')
                await cdp.call('Input.dispatchMouseEvent',type='mouseMoved',**point)
                await cdp.wait_for('document.querySelector("[data-testid=stTooltipContent]")?.textContent.includes("\u56de\u64a4")')
                assert await cdp.evaluate('getComputedStyle(document.querySelector("[data-testid=stTooltipContent]").parentElement).backgroundColor') == ('rgb(13, 12, 9)' if appearance=='oled' else 'rgb(255, 254, 250)')
                assert await cdp.evaluate('getComputedStyle(document.querySelector("[data-testid=stTooltipContent] p")).color') == ('rgb(244, 239, 230)' if appearance=='oled' else 'rgb(48, 44, 38)')
                assert await cdp.evaluate('getComputedStyle(document.querySelector("[data-testid=stTooltipContent]")).filter') == 'none'
                assert await cdp.evaluate('(()=>{for(let node=document.querySelector("[data-testid=stTooltipContent]");node&&node!==document.body;node=node.parentElement){if(Number(getComputedStyle(node).opacity)<1)return false;}return true;})()')
                image=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
                (output/f'heading-help-{appearance}.png').write_bytes(base64.b64decode(image['data']))
                await cdp.call('Input.dispatchMouseEvent', type='mouseMoved', x=5, y=5)
                image = await cdp.call('Page.captureScreenshot', format='png', captureBeyondViewport=True)
                (output/f'app-{appearance}.png').write_bytes(base64.b64decode(image['data']))
            if '--appearance-only' in sys.argv:
                return
            await cdp.wait_for('!!document.querySelector(".js-plotly-plot")?._fullLayout')
            assert await cdp.evaluate('document.querySelector(".js-plotly-plot")._fullLayout.paper_bgcolor') == '#0d0c09'
            restored=await cdp.evaluate(measure)
            print('Panel restore:',json.dumps({'before':centered,'after':restored}))
            expected_ratio=centered['left']/(centered['left']+centered['right'])
            await cdp.wait_for('(()=>{const value='+measure+';return Math.abs(value.left/(value.left+value.right)-'+str(expected_ratio)+')<.005})()')
            restored=await cdp.evaluate(measure)
            assert abs(restored['left']/(restored['left']+restored['right'])-expected_ratio)<.005
            assert await cdp.evaluate('document.querySelector(".st-key-appearance_control").getBoundingClientRect().right <= document.querySelector(".st-key-source_settings").getBoundingClientRect().left')
            switch_times=[]
            latest_profit=await cdp.evaluate('document.querySelector(".st-key-metric_TotalProfit [data-testid=stMetricValue]").textContent.trim()')
            for profit, balance in [('476,499',35), (latest_profit,39), ('476,499',35), (latest_profit,39)]:
                target='Array.from(document.querySelectorAll("button")).find(button=>button.textContent.includes('+json.dumps(profit)+'))'
                await cdp.evaluate(target+'.scrollIntoView({block:"center"})')
                prior=int(await cdp.evaluate('document.querySelector("[data-qa-runs]").dataset.qaRuns'))
                start_switch=time.perf_counter()
                await cdp.click_element(target)
                await cdp.wait_for('document.querySelector(".st-key-metric_TotalProfit").textContent.includes('+json.dumps(profit)+') && document.querySelector(".st-key-performance_timeline .js-plotly-plot")._fullData.find(trace=>trace.name.endsWith("balance")).y.at(-1)==='+str(balance))
                await cdp.wait_for('Number(document.querySelector("[data-qa-runs]").dataset.qaRuns)>'+str(prior))
                assert int(await cdp.evaluate('document.querySelector("[data-qa-runs]").dataset.qaRuns'))==prior+1
                switch_times.append(round((time.perf_counter()-start_switch)*1000,1))
            print('History switch browser fixture milliseconds:',switch_times,'one Python rerun per selection')
            await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
            await cdp.wait_for('!document.querySelector(".studio-summary-preview")')
            await cdp.evaluate('document.querySelector("[data-testid=stMain]").scrollTop=0')
            history_source=await cdp.evaluate(visible_editor+'.getValue()')
            await cdp.evaluate(visible_editor+'.session.markUndoGroup();'+visible_editor+'.navigateFileEnd();'+visible_editor+'.insert("\\n# history across topics");'+visible_editor+'.session.markUndoGroup()')
            await cdp.evaluate('Array.from(document.querySelectorAll("label[data-baseweb=radio]")).find(label=>label.textContent.trim()==="\u5e74\u5ea6\uff0f\u6708\u4efd\u8207\u689d\u4ef6\u7d71\u8a08").click()')
            await cdp.wait_for('!!document.querySelector(".st-key-statistics_left")')
            assert await cdp.evaluate('document.querySelectorAll("[data-testid=stMetric]").length') == 6
            assert await cdp.evaluate('document.querySelectorAll(".st-key-history_records .stButton>button:not([data-history-delete]):not([data-history-mark])").length') == 5
            table_frame = 'Array.from(document.querySelectorAll("iframe")).find(frame=>frame.getBoundingClientRect().width>0 && frame.contentDocument.querySelector("thead"))'
            await cdp.wait_for(table_frame+'?.contentDocument.querySelector("tbody tr") !== undefined')
            await cdp.wait_for('document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
            image = await cdp.call('Page.captureScreenshot', format='png', captureBeyondViewport=True)
            (output/'app-table-oled.png').write_bytes(base64.b64decode(image['data']))
            await cdp.choose_appearance('\u6dfa\u8272')
            await cdp.wait_for('!!document.querySelector("[data-studio-appearance=light]")')
            await cdp.wait_for('document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
            image = await cdp.call('Page.captureScreenshot', format='png', captureBeyondViewport=True)
            (output/'app-table-light.png').write_bytes(base64.b64decode(image['data']))
            assert await cdp.evaluate('getComputedStyle('+table_frame+'.contentDocument.querySelector("th")).backgroundColor') == 'rgb(238, 231, 218)'
            assert await cdp.evaluate('getComputedStyle('+table_frame+'.contentDocument.querySelector("th button")).textAlign') == 'center'
            assert await cdp.evaluate('getComputedStyle('+table_frame+'.contentDocument.querySelector("td")).borderRightStyle') == 'dashed'
            annual_frame=table_frame
            reason_frame='document.querySelector(".st-key-reason_statistics_0 iframe")'
            point=await cdp.evaluate('(()=>{const frame='+annual_frame+',f=frame.getBoundingClientRect(),r=frame.contentDocument.querySelector("tbody tr[data-row=\\"0\\"] td").getBoundingClientRect();return {x:f.x+r.x+Math.min(r.width/2,40),y:f.y+r.y+r.height/2}})()')
            await cdp.call('Input.dispatchMouseEvent',type='mousePressed',button='left',clickCount=1,**point)
            await cdp.call('Input.dispatchMouseEvent',type='mouseReleased',button='left',clickCount=1,**point)
            await cdp.wait_for(reason_frame+'?.contentDocument.querySelector("tbody")?.textContent.includes("c2") && !'+reason_frame+'?.contentDocument.querySelector("tbody")?.textContent.includes("c1")')
            await cdp.call('Input.dispatchMouseEvent',type='mousePressed',button='left',clickCount=1,**point)
            await cdp.call('Input.dispatchMouseEvent',type='mouseReleased',button='left',clickCount=1,**point)
            await cdp.wait_for(reason_frame+'?.contentDocument.querySelector("tbody")?.textContent.includes("c1") && '+reason_frame+'?.contentDocument.querySelector("tbody")?.textContent.includes("c2")')
            print('Annual linkage: selecting 2025 filters the condition table; cancelling restores all years')
            await cdp.evaluate('document.querySelector(".st-key-statistics_left").querySelectorAll("button[role=tab]")[1].click()')
            monthly_frame='document.querySelector(".st-key-monthly_statistics iframe")'
            await cdp.wait_for(monthly_frame+'?.contentDocument.querySelector("tr.selectable") !== undefined')
            await cdp.evaluate(monthly_frame+'.contentDocument.querySelector("tbody tr[data-row=\\"0\\"]").click()')
            await cdp.wait_for(reason_frame+'?.contentDocument.querySelector("tbody")?.textContent.includes("c2") && !'+reason_frame+'?.contentDocument.querySelector("tbody")?.textContent.includes("c1")')
            await cdp.wait_for('document.querySelector(".st-key-statistics_right").textContent.includes("2025/01")')
            await cdp.evaluate(monthly_frame+'.contentDocument.querySelector("tbody tr[data-row=\\"0\\"]").click()')
            await cdp.wait_for(reason_frame+'?.contentDocument.querySelector("tbody")?.textContent.includes("c1") && '+reason_frame+'?.contentDocument.querySelector("tbody")?.textContent.includes("c2")')
            print('Monthly linkage: selecting 2025/01 filters conditions; cancelling restores all data')
            await cdp.check_independent_scroll('statistics')
            await cdp.wait_for('document.querySelectorAll("[data-resizable-layout=statistics]>.studio-panel-resizer").length===1')
            statistics_measure=measure.replace('data-resizable-layout=workspace','data-resizable-layout=statistics')
            stats_before=await cdp.evaluate(statistics_measure)
            assert abs(stats_before['left']/stats_before['right']-.5)<.02
            await cdp.drag('[data-layout=statistics][data-resize-kind=center]',35)
            stats_after=await cdp.evaluate(statistics_measure)
            assert stats_after['left']>stats_before['left']+25 and stats_after['right']<stats_before['right']-25
            await cdp.evaluate('Array.from(document.querySelectorAll("label[data-baseweb=radio]")).find(label=>label.textContent.trim()==="\u4ea4\u6613\u8207 KBar \u5206\u6790").click()')
            await cdp.wait_for('!!document.querySelector(".js-plotly-plot")?._fullLayout')
            await cdp.wait_for('Array.from(document.querySelectorAll("iframe")).some(frame=>frame.contentDocument.querySelector("tr.selectable"))')
            await cdp.wait_for('document.querySelectorAll("[data-resizable-layout=trades]>.studio-panel-resizer").length===1')
            trade_measure=measure.replace('data-resizable-layout=workspace','data-resizable-layout=trades')
            trades_before=await cdp.evaluate(trade_measure)
            assert abs(trades_before['left']/trades_before['right']-.5)<.02
            await cdp.drag('[data-layout=trades][data-resize-kind=center]',-20)
            trades_after=await cdp.evaluate(trade_measure)
            assert trades_after['left']<trades_before['left']-12 and trades_after['right']>trades_before['right']+12
            await cdp.check_independent_scroll('trades')
            assert await cdp.evaluate('document.querySelector(".js-plotly-plot").data[0].x.length') == 120
            assert await cdp.evaluate('!document.querySelector(".st-key-kbar_panel [data-chart-expand]")')
            selectable_frame='Array.from(document.querySelectorAll("iframe")).find(frame=>frame.contentDocument.querySelector("tr.selectable"))'
            async def click_source_row(index):
                point=await cdp.evaluate('(()=>{const frame='+selectable_frame+';const f=frame.getBoundingClientRect(),r=frame.contentDocument.querySelector("tr[data-row=\\"'+str(index)+'\\"]").getBoundingClientRect();return {x:f.x+r.x+r.width/2,y:f.y+r.y+r.height/2}})()')
                await cdp.call('Input.dispatchMouseEvent',type='mousePressed',button='left',clickCount=1,**point)
                await cdp.call('Input.dispatchMouseEvent',type='mouseReleased',button='left',clickCount=1,**point)
            await cdp.evaluate('Array.from('+selectable_frame+'.contentDocument.querySelectorAll("th button")).find(button=>button.textContent.trim()==="profit").click()')
            assert await cdp.evaluate(selectable_frame+'.contentDocument.querySelector("tbody tr").dataset.row') == '1'
            await click_source_row(1)
            await cdp.wait_for('document.querySelector(".js-plotly-plot").data.some(trace=>trace.name==="\u9032\u5834")')
            assert await cdp.evaluate('document.querySelector(".js-plotly-plot").data.find(trace=>trace.name==="\u9032\u5834").y[0]') == 16820
            await click_source_row(2)
            await cdp.wait_for('document.querySelector(".js-plotly-plot").data.filter(trace=>trace.name.endsWith("\u9032\u5834")).length===2')
            entries=await cdp.evaluate('document.querySelector(".js-plotly-plot").data.filter(trace=>trace.name.endsWith("\u9032\u5834")).map(trace=>trace.y[0])')
            assert sorted(entries)==[16820,16830]
            await click_source_row(1)
            await cdp.wait_for('document.querySelector(".js-plotly-plot").data.filter(trace=>trace.name.endsWith("\u9032\u5834")).length===1')
            assert await cdp.evaluate('document.querySelector(".js-plotly-plot").data.find(trace=>trace.name.endsWith("\u9032\u5834")).y[0]') == 16830
            print('Multi-trade linkage: two records overlay four markers; cancelling one preserves the other')
            image=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=True)
            (output/'app-linked-light.png').write_bytes(base64.b64decode(image['data']))
            diagnostic=await cdp.evaluate('(()=>{const input=document.querySelector("input[type=number]");let node=input;const ancestors=[];for(let i=0;node&&i<5;i++,node=node.parentElement){const s=getComputedStyle(node);ancestors.push({tag:node.tagName,testid:node.dataset.testid,baseweb:node.dataset.baseweb,border:s.borderColor,bg:s.backgroundColor})}return {ancestors,radio:document.querySelector("label[data-baseweb=radio]")?.outerHTML.slice(0,2000),tabs:Array.from(document.querySelectorAll("[role=tab]")).slice(0,2).map(el=>({tag:el.tagName,bg:getComputedStyle(el).backgroundColor,html:el.outerHTML.slice(0,600)}))}})()')
            (output/'control-styles.json').write_text(json.dumps(diagnostic,indent=2),encoding='utf-8')
            await cdp.click_element('Array.from(document.querySelectorAll("button")).find(button=>button.textContent.trim()==="\u986f\u793a\u5168\u90e8 K \u7dda\uff0f\u6e05\u9664\u9078\u53d6")')
            await cdp.wait_for('!document.querySelector(".js-plotly-plot").data.some(trace=>trace.name.endsWith("\u9032\u5834"))')
            assert await cdp.evaluate('document.querySelector(".js-plotly-plot").data[0].x.length') == 120
            await cdp.call('Emulation.setDeviceMetricsOverride', width=360, height=1000, deviceScaleFactor=1, mobile=False)
            assert await cdp.evaluate('document.documentElement.scrollWidth <= innerWidth')
            print('Live app: all three resizable layouts, centered/dashed tables, summary commas, trade linkage and mobile width passed')
            await cdp.call('Emulation.setDeviceMetricsOverride', width=1440, height=1200, deviceScaleFactor=1, mobile=False)
            await cdp.evaluate('Array.from(document.querySelectorAll("label[data-baseweb=radio]")).find(label=>label.textContent.trim()==="\u56de\u6e2c\u5de5\u4f5c\u5340\u8207\u7e3e\u6548").click()')
            await cdp.wait_for('!!document.querySelector(".st-key-workspace_left")')
            await cdp.evaluate('Array.from(document.querySelectorAll("button[role=tab]")).find(button=>button.textContent.trim()==="StrategyConfig").click()')
            await cdp.wait_for(visible_editor+'.getValue().includes("history across topics")')
            await cdp.evaluate(visible_editor+'.undo()')
            assert await cdp.evaluate(visible_editor+'.getValue()') == history_source
            await cdp.evaluate(visible_editor+'.redo()')
            assert await cdp.evaluate(visible_editor+'.getValue()') == history_source+'\n# history across topics'
            print('Editor history: navigating all three topics preserves undo / redo')
            for appearance, label, topic, pane in [
                ('oled', 'OLED \u6df1\u8272', '\u4ea4\u6613\u8207 KBar \u5206\u6790', 'trade_panel'),
                ('light', '\u6dfa\u8272', '\u5e74\u5ea6\uff0f\u6708\u4efd\u8207\u689d\u4ef6\u7d71\u8a08', 'statistics_left')]:
                await cdp.choose_appearance(label)
                await cdp.click_element('Array.from(document.querySelectorAll("label[data-baseweb=radio]")).find(label=>label.textContent.trim()==='+json.dumps(topic)+')')
                await cdp.wait_for('!!document.querySelector(".st-key-'+pane+'")')
                await cdp.wait_for('new URL(location.href).searchParams.get("theme")==='+json.dumps(appearance))
                await cdp.evaluate('window.__qaBeforeReload=true')
                await cdp.call('Page.reload')
                await cdp.wait_for('window.__qaBeforeReload === undefined')
                await cdp.wait_for('!!document.querySelector(".st-key-'+pane+'") && !!document.querySelector("[data-studio-appearance='+appearance+']")')
                await cdp.wait_for('document.querySelector(".st-key-top_navigation input:checked")?.closest("label").textContent.trim()==='+json.dumps(topic))
                assert await cdp.evaluate('new URL(location.href).searchParams.get("studio")') == '1'
            print('Browser refresh: OLED/trades and light/statistics restored directly from the URL')
            for appearance, label in [('oled','OLED \u6df1\u8272'), ('light','\u6dfa\u8272')]:
                await cdp.choose_appearance(label)
                await cdp.wait_for('!!document.querySelector("[data-studio-appearance='+appearance+']")')
                await cdp.call('Page.navigate', url='about:blank')
                await cdp.wait_for('location.href === "about:blank"')
                await cdp.call('Page.navigate', url='http://127.0.0.1:18502/?studio=1')
                await cdp.wait_for('!!document.querySelector("[data-studio-appearance='+appearance+']") && !!document.querySelector(".st-key-workspace_left")')
                assert await cdp.evaluate('new URL(location.href).searchParams.has("theme")') is False
            print('Reopen base URL: OLED and light both persist without URL theme or prior Streamlit session')
            await cdp.call('Page.navigate', url='http://127.0.0.1:18502/?studio=1&compare=1&view=statistics')
            await cdp.wait_for('document.querySelectorAll("[data-history-delete]").length===10')
            pins='document.querySelectorAll(".st-key-history_records .stButton>button:not([data-history-delete]):not([data-history-mark])")'
            await cdp.click_element(pins+'[0]')
            await cdp.click_element(pins+'[1]')
            await cdp.wait_for('document.querySelectorAll(".studio-summary-comparison .studio-summary-preview").length===2')
            await cdp.click_element(pins+'[5]')
            assert await cdp.evaluate('(()=>{const p=Array.from(document.querySelectorAll(".studio-summary-comparison .studio-summary-preview"));return p.length===2 && p.some(e=>e.textContent.includes("06")) && p.some(e=>e.textContent.includes("02")) && !p.some(e=>e.textContent.includes("01 ·"))})()')
            assert await cdp.evaluate('(()=>{const p=Array.from(document.querySelectorAll(".studio-summary-comparison .studio-summary-preview")).map(e=>e.getBoundingClientRect()).sort((a,b)=>a.left-b.left);return p[0].right<=p[1].left && p[0].bottom<=innerHeight && p[1].bottom<=innerHeight})()')
            image=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
            (output/'summary-comparison.png').write_bytes(base64.b64decode(image['data']))
            await cdp.click_element('document.querySelector(".studio-summary-comparison button")')
            await cdp.wait_for('!document.querySelector(".studio-summary-preview")')
            await cdp.click_element(pins+'[2]')
            await cdp.click_element(pins+'[3]')
            await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
            await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Escape',code='Escape',windowsVirtualKeyCode=27)
            await cdp.wait_for('!document.querySelector(".studio-summary-preview")')
            print('Summary comparison: two columns coexist; row two replaces only its column; any X or Escape closes all')
            original_source = strategy.read_bytes()
            await cdp.click('.st-key-source_settings button')
            await cdp.wait_for('!!document.querySelector(".st-key-workspace_path_draft input")')
            for selector, value in [('.st-key-workspace_path_draft input', str(alternate_strategy)),
                                    ('.st-key-snapshot_path_draft input', str(snapshot)),
                                    ('.st-key-history_limit_draft input', '50')]:
                await cdp.click(selector)
                await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='a',code='KeyA',windowsVirtualKeyCode=65,modifiers=2)
                await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='a',code='KeyA',windowsVirtualKeyCode=65,modifiers=2)
                await cdp.call('Input.insertText',text=value)
            assert await cdp.evaluate('document.querySelector(".studio-brand-inline span").textContent') == 'strategy.py'
            assert await cdp.evaluate('document.querySelectorAll("[data-history-delete]").length') == 10
            await cdp.click_element('Array.from(document.querySelectorAll("[data-testid=stPopoverBody] button")).find(b=>b.textContent.trim()==="\u5132\u5b58")')
            await cdp.wait_for('document.querySelector(".studio-brand-inline span").textContent === "alternate.py" && document.querySelectorAll("[data-history-delete]").length===5')
            await cdp.wait_for('document.querySelector(".studio-history-title").textContent.includes("50")')
            await cdp.click_element('Array.from(document.querySelectorAll("label[data-baseweb=radio]")).find(label=>label.textContent.trim()==="\u56de\u6e2c\u5de5\u4f5c\u5340\u8207\u7e3e\u6548")')
            await cdp.wait_for('Array.from(document.querySelectorAll("iframe")).some(f=>f.getBoundingClientRect().width>0 && f.contentWindow.ace?.edit("editor").getValue().includes("value = 88"))')
            assert alternate_strategy.read_text(encoding='utf-8') == alternate_source
            assert strategy.read_bytes() == original_source
            assert await cdp.evaluate('document.querySelector("[data-qa-executions]").dataset.qaExecutions') == '0'
            print('Source paths: drafts stay inactive; Apply switches script/editor and snapshot together without saving or executing either script')
            await cdp.evaluate('window.__qaBeforeReload=true')
            await cdp.call('Page.reload')
            await cdp.wait_for('window.__qaBeforeReload === undefined')
            await cdp.wait_for('document.querySelector(".studio-brand-inline span")?.textContent === "alternate.py" && document.querySelectorAll("[data-history-delete]").length===5')
            await cdp.wait_for('Array.from(document.querySelectorAll("iframe")).some(f=>f.getBoundingClientRect().width>0 && f.contentWindow.ace?.edit("editor").getValue().includes("value = 88"))')
            await cdp.click('.st-key-source_settings button')
            await cdp.wait_for('!!document.querySelector(".st-key-workspace_path_draft input")')
            assert await cdp.evaluate('document.querySelector(".st-key-workspace_path_draft input").value') == str(alternate_strategy)
            assert await cdp.evaluate('document.querySelector(".st-key-snapshot_path_draft input").value') == str(snapshot)
            assert await cdp.evaluate('document.querySelector(".st-key-history_limit_draft input").value') == '50'
            image=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
            (output/'source-paths-after-refresh.png').write_bytes(base64.b64decode(image['data']))
            print('Applied paths persist after real browser refresh: script, snapshot, editor content and history restored')
            await cdp.call('Page.navigate', url='about:blank')
            await cdp.wait_for('location.href === "about:blank"')
            await cdp.call('Page.navigate', url='http://127.0.0.1:18502/?studio=1')
            await cdp.wait_for('document.querySelector(".studio-brand-inline span")?.textContent === "alternate.py" && document.querySelector(".studio-history-title")?.textContent.includes("50")')
            await cdp.click('.st-key-source_settings button')
            await cdp.wait_for('document.querySelector(".st-key-history_limit_draft input")?.value === "50"')
            print('Unified Save: bottom-right footer; paths and retention 50 persist after refresh and closing/reopening without a backtest')
            await cdp.click('.st-key-snapshot_path_draft input')
            await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='a',code='KeyA',windowsVirtualKeyCode=65,modifiers=2)
            await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='a',code='KeyA',windowsVirtualKeyCode=65,modifiers=2)
            await cdp.call('Input.insertText',text=str(mode_snapshot))
            await cdp.click_element('Array.from(document.querySelectorAll("[data-testid=stPopoverBody] summary")).find(s=>s.textContent.includes("\u98a8\u96aa\u7d71\u8a08\u9580\u6abb"))')
            for selector,value in [('.st-key-loss_threshold_draft input','3'),('.st-key-drawdown_threshold_draft input','-15')]:
                await cdp.click(selector)
                await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='a',code='KeyA',windowsVirtualKeyCode=65,modifiers=2)
                await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='a',code='KeyA',windowsVirtualKeyCode=65,modifiers=2)
                await cdp.call('Input.insertText',text=value)
            await cdp.click('.st-key-settings_footer button')
            profit_value='document.querySelector(".st-key-metric_TotalProfit [data-testid=stMetricValue]").textContent.trim()'
            loss_value='document.querySelector(".st-key-metric_LossBelowThreshold [data-testid=stMetricValue]").textContent.trim()'
            dd_value='document.querySelector(".st-key-metric_DrawdownEpisodes [data-testid=stMetricValue]").textContent.trim()'
            await cdp.wait_for('document.querySelector(".studio-history-title").textContent.includes("50") && document.querySelector(".st-key-metric_LossBelowThreshold").textContent.includes("-3%")')
            await cdp.wait_for(profit_value+'==="1,001" && '+loss_value+'==="1" && '+dd_value+'==="0"')
            await cdp.call('Input.dispatchKeyEvent',type='keyDown',key='Escape',code='Escape',windowsVirtualKeyCode=27)
            await cdp.call('Input.dispatchKeyEvent',type='keyUp',key='Escape',code='Escape',windowsVirtualKeyCode=27)
            async def switch_mode(mode):
                await cdp.click(".st-key-history_mode label[data-baseweb=checkbox]")
                await cdp.wait_for('window.__backtestExecutionMode==='+json.dumps(mode)+' && document.querySelector(".st-key-execution_mode input[type=checkbox]").checked==='+str(mode=='long').lower())
                await cdp.wait_for('Array.from(document.querySelectorAll("iframe")).filter(f=>f.contentWindow.__backtestEditorId).length===5 && Array.from(document.querySelectorAll("iframe")).filter(f=>f.contentWindow.__backtestEditorId).every(f=>f.contentDocument.getElementById("inline-mode-label").textContent==='+json.dumps(mode)+')')
            await switch_mode('long')
            await cdp.wait_for(profit_value+'==="9,001" && '+loss_value+'==="0" && '+dd_value+'==="1"')
            await cdp.click_element('document.querySelectorAll(".st-key-history_records .stButton>button:not([data-history-delete]):not([data-history-mark])")[1]')
            await cdp.wait_for(profit_value+'==="9,000"')
            await cdp.click_editor_tab("StopProfit")
            await cdp.wait_for('document.querySelector(".st-key-strategy_tabs [role=tab][aria-selected=true]").textContent.trim()==="StopProfit"')
            for expected_mode, expected_profit in [('long','9,000'),('short','1,001')]:
                if expected_mode=='short':
                    await switch_mode('short')
                for topic in ['\u5e74\u5ea6\uff0f\u6708\u4efd\u8207\u689d\u4ef6\u7d71\u8a08','\u4ea4\u6613\u8207 KBar \u5206\u6790']:
                    await cdp.click_element('Array.from(document.querySelectorAll(".st-key-top_navigation label[data-baseweb=radio]")).find(b=>b.textContent.trim()==='+json.dumps(topic)+')')
                    await cdp.wait_for('new URL(location.href).searchParams.get("view")!=="workspace" && !document.querySelector(".st-key-execution_mode")')
                    await cdp.click_element('document.querySelector(".st-key-top_navigation label[data-baseweb=radio]")')
                    await cdp.wait_for('!!document.querySelector(".st-key-execution_mode") && document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
                    await cdp.wait_for(profit_value+'==='+json.dumps(expected_profit)+' && window.__backtestHistoryMode==='+json.dumps(expected_mode)+' && window.__backtestExecutionMode==='+json.dumps(expected_mode))
                    assert await cdp.evaluate('document.querySelector(".st-key-history_mode input[type=checkbox]").checked && document.querySelector(".st-key-execution_mode input[type=checkbox]").checked') == (expected_mode=='long')
                    await cdp.wait_for('document.querySelector(".st-key-strategy_tabs [role=tab][aria-selected=true]")?.textContent.trim()==="StopProfit"')
                    assert await cdp.evaluate('document.querySelector("[data-qa-executions]").dataset.qaExecutions')=='0'
            await switch_mode('long')
            print('Mode navigation: long and short survive statistics / trades -> workspace; selection and controls remain synchronized without a backtest')
            await switch_mode('short');await cdp.wait_for(profit_value+'==="1,001"')
            await cdp.wait_for('getComputedStyle(document.querySelector(".st-key-metric_TotalProfit [data-testid=stMetricValue]")).color==="rgb(214, 166, 109)"')
            await switch_mode('long');await cdp.wait_for(profit_value+'==="9,000"')
            assert await cdp.evaluate('(()=>{const title=document.querySelector(".studio-history-title"),range=document.createRange();range.selectNodeContents(title);const r=range.getBoundingClientRect(),switcher=document.querySelector(".st-key-history_mode").getBoundingClientRect();return r.left>=8 && r.top>=0 && r.height>0 && r.right<=switcher.left})()')
            image=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
            (output/'history-modes-risk.png').write_bytes(base64.b64decode(image['data']))
            await cdp.call('Page.navigate',url='about:blank')
            await cdp.wait_for('location.href === "about:blank"')
            await cdp.call('Page.navigate',url='http://127.0.0.1:18502/?studio=1')
            await cdp.wait_for('document.querySelector(".st-key-metric_LossBelowThreshold")?.textContent.includes("-3%") && document.querySelector(".st-key-metric_DrawdownEpisodes")?.textContent.includes("-15%")')
            await cdp.wait_for('!!document.querySelector("[data-qa-executions]")')
            assert await cdp.evaluate('document.querySelector("[data-qa-executions]").dataset.qaExecutions')=='0'
            print('History modes: short/long cards, all views and six metrics follow selected run; per-mode selection remembered; thresholds survive reopening without a backtest')
            await cdp.wait_for('document.querySelectorAll("[data-history-mark]").length===2')
            marked_id=await cdp.evaluate('document.querySelectorAll("[data-history-card]")[1].__summaryItem.id')
            await cdp.mark_history_card(1)
            await cdp.wait_for('document.querySelectorAll("[data-history-card]")[1]?.dataset.historyMarked==="true" && document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
            assert await cdp.evaluate(profit_value+'==="1,001" && !document.querySelector(".studio-summary-preview")')
            assert await cdp.evaluate('getComputedStyle(document.querySelectorAll("[data-history-card]")[1]).backgroundColor==="rgb(214, 166, 109)"')
            assert next(item for item in load_snapshot(mode_snapshot,include_bars=False)['history'] if item['created_at']==marked_id)['marked']
            image=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=False)
            (output/'history-orange-mark.png').write_bytes(base64.b64decode(image['data']))
            await cdp.call('Page.reload')
            await cdp.wait_for('document.querySelectorAll("[data-history-card]")[1]?.dataset.historyMarked==="true" && !!document.querySelector("[data-qa-executions]")')
            assert await cdp.evaluate(profit_value+'==="1,001"')
            await cdp.mark_history_card(0)
            await cdp.wait_for('document.querySelectorAll("[data-history-card]")[0]?.dataset.historyMarked==="true" && document.querySelectorAll("[data-history-card]")[1]?.dataset.historyMarked==="false"')
            assert sum(bool(item.get('marked')) for item in load_snapshot(mode_snapshot,include_bars=False)['history'] if item.get('mode')=='short')==1
            await cdp.mark_history_card(0)
            await cdp.wait_for('document.querySelectorAll("[data-history-card]")[1]?.dataset.historyMarked==="false" && document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
            assert len(load_snapshot(mode_snapshot,include_bars=False)['history'])==4
            print('History marks: pin sits to right of X; orange fill persists after reload; unmark keeps selection, results and retention unchanged')
            await cdp.wait_for('document.querySelectorAll("[data-history-delete]").length===2')
            shared_file=mode_snapshot.parent/load_snapshot(mode_snapshot,include_bars=False)['bars_file']
            removed_id=await cdp.evaluate('document.querySelector(".st-key-history_records .stButton>button:not([data-history-delete]):not([data-history-mark])").__summaryItem.id')
            await cdp.delete_history_card()
            await cdp.wait_for(profit_value+'==="1,000" && document.querySelectorAll("[data-history-delete]").length===1')
            assert removed_id not in [item['created_at'] for item in load_snapshot(mode_snapshot,include_bars=False)['history']]
            assert shared_file.exists()
            await cdp.delete_history_card()
            await cdp.wait_for('document.querySelectorAll("[data-history-delete]").length===0 && !document.querySelector(".studio-summary-preview")')
            await switch_mode('long')
            await cdp.wait_for('document.querySelectorAll("[data-history-delete]").length===2 && '+profit_value+'==="9,001"')
            assert shared_file.exists()
            for remaining in [1,0]:
                await cdp.delete_history_card()
                await cdp.wait_for('document.querySelectorAll("[data-history-delete]").length==='+str(remaining)+' && document.querySelector(".stApp").getAttribute("data-test-script-state")!=="running"')
            assert load_snapshot(mode_snapshot)['history']==[]
            assert not shared_file.exists()
            await cdp.call('Page.reload')
            await cdp.wait_for('!!document.querySelector("[data-qa-executions]") && document.querySelectorAll("[data-history-delete]").length===0')
            assert load_snapshot(mode_snapshot)['history']==[]
            print('History deletion: X removes one result without opening summary; selection fallback, cross-mode shared bars and empty history survive reload')
            for row_count in [17, 25, 201, 202, 2127]:
                await cdp.call('Page.navigate', url=f'http://127.0.0.1:18502/?table_rows={row_count}')
                height_frame='Array.from(document.querySelectorAll("iframe")).find(frame=>frame.contentDocument.querySelector("#scroll"))'
                await cdp.wait_for(height_frame+'?.contentDocument.querySelector("tbody tr") !== undefined')
                expanded=row_count<=201
                expected_rows=row_count if expanded else 50
                full_height_check='(()=>{const f='+height_frame+';if(!f)return false;const d=f.contentDocument,s=d.querySelector("#scroll"),shell=d.querySelector("#shell");return f.getBoundingClientRect().height>=shell.getBoundingClientRect().height && s.scrollHeight<=s.clientHeight+1})()'
                await cdp.wait_for(height_frame+'.contentDocument.querySelectorAll("tbody tr").length === '+str(expected_rows))
                await cdp.wait_for(full_height_check)
                if row_count==25:
                    image=await cdp.call('Page.captureScreenshot',format='png',captureBeyondViewport=True)
                    (output/'table-expanded-light.png').write_bytes(base64.b64decode(image['data']))
                if not expanded:
                    await cdp.evaluate(height_frame+'.contentDocument.querySelector("#next").click()')
                    await cdp.wait_for(height_frame+'.contentDocument.querySelector("tbody tr").dataset.row === "50"')
                    await cdp.evaluate(height_frame+'.contentDocument.querySelector("#previous").click()')
                    await cdp.wait_for(height_frame+'.contentDocument.querySelector("tbody tr").dataset.row === "0"')
                    await cdp.evaluate('(()=>{const d='+height_frame+'.contentDocument,s=d.querySelector("#page-size");s.value="100";s.dispatchEvent(new Event("change"))})()')
                    await cdp.wait_for(height_frame+'.contentDocument.querySelectorAll("tbody tr").length === 100')
                    await cdp.wait_for(full_height_check)
                    if row_count==2127:
                        await cdp.evaluate(height_frame+'.contentDocument.querySelector("#last").click()')
                        await cdp.wait_for(height_frame+'.contentDocument.querySelectorAll("tbody tr").length === 27')
                        await cdp.wait_for(full_height_check)
                        await cdp.evaluate(height_frame+'.contentDocument.querySelector("#first").click()')
                        await cdp.wait_for(height_frame+'.contentDocument.querySelector("tbody tr").dataset.row === "0"')
                        await cdp.evaluate('(()=>{const d='+height_frame+'.contentDocument;d.querySelector("#page-jump").value="7";d.querySelector("#go").click()})()')
                        await cdp.wait_for(height_frame+'.contentDocument.querySelector("tbody tr").dataset.row === "600"')
                        await cdp.evaluate('(()=>{const d='+height_frame+'.contentDocument;d.querySelector("#page-jump").value="999";d.querySelector("#page-jump").dispatchEvent(new KeyboardEvent("keydown",{key:"Enter",bubbles:true}))})()')
                        await cdp.wait_for(height_frame+'.contentDocument.querySelector("tbody tr").dataset.row === "2100"')
                        await cdp.wait_for(full_height_check)
                        assert await cdp.evaluate(height_frame+'.contentDocument.querySelector("#next").disabled')
                        await cdp.evaluate(height_frame+'.contentDocument.querySelector("#previous").click()')
                        await cdp.wait_for(height_frame+'.contentDocument.querySelectorAll("tbody tr").length === 100')
                        await cdp.wait_for(full_height_check)
            print('Tables: 201 total rows expand; 202 / 2,127 total rows paginate; 50 / 100 / last 27 rows fully expand without vertical scrollbars')
            await self_check_editor_persistence(cdp,alternate_strategy)
            # Inspect both fixed product themes at desktop and mobile widths.
            fragment = Path(__file__).with_name('design').joinpath('backtest-studio.html').read_text(encoding='utf-8')
            preview = temporary/'preview.html'
            preview.write_text('<!doctype html><html><meta charset="utf-8"><body style="margin:0;padding:20px;">'+fragment+'</body></html>', encoding='utf-8')
            await cdp.call('Page.navigate', url=preview.as_uri())
            await cdp.wait_for('!!document.getElementById("futures-studio-design")')
            await cdp.call('Emulation.setDeviceMetricsOverride', width=1064, height=1000, deviceScaleFactor=1, mobile=False)
            for appearance in ['light', 'oled']:
                await cdp.evaluate(f'document.querySelector("[data-theme=\\"{appearance}\\"]").click()')
                assert await cdp.evaluate('document.documentElement.scrollWidth <= innerWidth')
                image = await cdp.call('Page.captureScreenshot', format='png', captureBeyondViewport=True)
                (output/f'design-{appearance}.png').write_bytes(base64.b64decode(image['data']))
            await cdp.call('Emulation.setDeviceMetricsOverride', width=360, height=1000, deviceScaleFactor=1, mobile=False)
            assert await cdp.evaluate('document.documentElement.scrollWidth <= innerWidth')
            print('Design: light / OLED switching, desktop and 360px overflow checks passed')
        except BaseException:
            if cdp:
                try:
                    print('Browser diagnostic:', json.dumps(await cdp.evaluate('({url:location.href,text:document.body.innerText.slice(-1800),historyGlobal:window.__backtestHistoryMode,modeChanging:window.__backtestModeChanging,modeChecked:document.querySelector(".st-key-execution_mode input[type=checkbox]")?.checked,modeGlobal:window.__backtestExecutionMode,modeButtons:Array.from(document.querySelectorAll("[data-editor-mode]")).map(b=>[b.dataset.editorMode,b.getAttribute("aria-pressed")])})'),ensure_ascii=True))
                    image = await cdp.call('Page.captureScreenshot', format='png', captureBeyondViewport=True)
                    (output/'failure.png').write_bytes(base64.b64decode(image['data']))
                except BaseException:
                    pass
            raise
        finally:
            if cdp:
                try:
                    await cdp.call('Browser.close')
                except RuntimeError:
                    pass
            for process in [browser, streamlit]:
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


if __name__ == '__main__':
    asyncio.run(check())
