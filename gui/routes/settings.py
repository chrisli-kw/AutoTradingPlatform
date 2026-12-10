'''回測設定 API (齒輪按鈕的對話框)'''
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from ._common import body_of

router = APIRouter()


def _settings():
    from ..workbench import settings
    return settings


def _call(function, *args):
    '''ValueError 轉成 400：{detail, field}；field 是要跳過去修改的表單欄位 (沒有時為 null)'''
    try:
        return function(*args)
    except ValueError as error:
        return JSONResponse({'detail': str(error), 'field': getattr(error, 'field', None)}, status_code=400)


@router.get('/api/bt/settings')
def get_settings():
    return _settings().load()


@router.get('/api/bt/settings/theme')
def get_theme():
    return _settings().theme()


@router.post('/api/bt/settings')
async def post_settings(request: Request):
    body = await body_of(request)
    appearance = body.get('appearance')
    if appearance not in ('light', 'oled'):
        raise HTTPException(400, 'appearance 須為 light 或 oled')
    return _call(_settings().save, body, appearance)


@router.post('/api/bt/settings/reload')
def reload_snapshot():
    _settings().reload_snapshot()
    return {'ok': True}


@router.post('/api/bt/settings/release')
def release():
    released = _settings().release_caches()
    return {'released': released,
            'message': '已釋放記憶體快取；下次按需載入。更新資料請手動初始化。' if released
            else '回測執行中，結束後即可釋放快取。'}


@router.post('/api/bt/settings/roundness')
async def roundness(request: Request):
    body = await body_of(request)
    result = _call(_settings().save_roundness, body.get('roundness'))
    return result if isinstance(result, JSONResponse) else {'roundness': body.get('roundness')}


@router.post('/api/bt/settings/appearance')
async def appearance(request: Request):
    body = await body_of(request)
    return _call(_settings().save_appearance, body.get('color_scheme'), body.get('ui_style'),
                 body.get('roundness'), body.get('profile'))
