'''routes 共用的小工具'''
from fastapi import HTTPException, Request


def bench():
    from ..workbench.service import workbench
    return workbench()


def check_mode(mode: str) -> str:
    if mode not in ('short', 'long'):
        raise HTTPException(400, 'mode 須為 short 或 long')
    return mode


async def body_of(request: Request) -> dict:
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(400, '格式錯誤')
    return body


def call(function, *args, **kwargs):
    '''ValueError 轉成 400，訊息直接顯示給使用者'''
    try:
        return function(*args, **kwargs)
    except ValueError as error:
        raise HTTPException(400, str(error))
