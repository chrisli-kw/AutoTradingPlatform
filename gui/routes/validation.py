'''② 策略驗證的 API（計算在 gui/workbench/validation.py）'''
import json

from fastapi import APIRouter, Request
from fastapi.responses import Response

from ._common import body_of, call, check_mode

router = APIRouter(prefix='/api/validation')


def _v():
    from ..workbench import validation
    return validation


@router.get('/defaults')
def defaults(mode: str):
    return call(_v().defaults, check_mode(mode))


@router.post('/plan')
async def plan(request: Request):
    body = await body_of(request)
    form = body.get('form') if isinstance(body.get('form'), dict) else {}
    return call(_v().plan, check_mode(str(body.get('mode'))), form)


@router.post('/start')
async def start(request: Request):
    body = await body_of(request)
    form = body.get('form') if isinstance(body.get('form'), dict) else {}
    mode = check_mode(str(body.get('mode')))
    return call(_v().start, mode, form)


@router.post('/stop')
def stop():
    _v().stop()
    return {'ok': True}


@router.put('/workers')
async def workers(request: Request):
    body = await body_of(request)
    call(_v().save_workers, body.get('workers'))
    return {'ok': True, 'message': f"已儲存並行 worker 數：{int(body.get('workers'))}"}


@router.get('/status')
def status():
    return _v().status()


@router.get('/ping')
def ping():
    _v().heartbeat()
    return {'ok': True}


@router.get('/results')
def results(fold: str = '', metric: str = '', x: str = '', y: str = '', slices: str = '{}', group: int = 0,
            index: int = -1):
    try:
        chosen = json.loads(slices)
    except ValueError:
        chosen = {}
    v = _v()
    if index >= 0:
        located = v.locate(index)
        group = located if located is not None else group
    return v.results({'fold': fold, 'metric': metric, 'x': x, 'y': y,
                      'slices': chosen if isinstance(chosen, dict) else {}, 'group': group})


@router.get('/csv')
def csv():
    data = call(_v().csv_bytes)
    return Response(data, media_type='text/csv',
                    headers={'Content-Disposition': 'attachment; filename="parameter-validation.csv"'})


@router.post('/preview')
async def preview(request: Request):
    return call(_v().preview, (await body_of(request)).get('index'))


@router.post('/apply')
async def apply(request: Request):
    return call(_v().apply, (await body_of(request)).get('index'))


@router.post('/detail')
async def detail(request: Request):
    return call(_v().request_detail, (await body_of(request)).get('index'))
