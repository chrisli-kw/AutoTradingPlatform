"""Editable website strategy; runtime, datasets and statistics live separately."""

import time


import math


import logging


import numpy as np


from datetime import datetime, timedelta


from trader.config import *


from trader.utils.database import db


from trader.utils.database.tables import *


from trader.performance import *


from trader.utils.objects import Action


from trader.scripts.model.train import *


from trader.scripts.model.utils import *


from trader.utils.positions import Position


from trader.scripts.TaskList import *


from trader.scripts.StrategySet.期貨無腦多 import MaxQuantityList


signal = TechnicalSignals()


class Reasons:
    def __init__(self, open='', raise_position='', stop_loss='', stop_profit=''):
        self.open = open
        self.raise_position = raise_position
        self.stop_loss = stop_loss
        self.stop_profit = stop_profit


class ExamineOpen:
    @staticmethod
    def check(trade, price, reasons, *args):
        open_price = args[0]
        now = (trade['Time'] if 'Time' in trade else datetime.now())

        atr = trade.get('ATR', 0)
        dtp = trade.get('DTP', 0)
        dtp2 = trade.get('DTP2', 0)
        std15 = trade.get('std15', 0)
        std15_p90 = trade.get('std15_p90', 0)
        std_ma30 = trade.get('std_ma30', 0)
        volume_ma = trade.get('volume_ma', 0)

        close_diff30 = trade.get('close_diff30', 0)
        close_diff120 = trade.get('close_diff120', 0)
        close_diff360 = trade.get('close_diff360', 0)
        close_diff1000 = trade.get('close_diff1000', 0)

        cum_high = trade.get('cum_high', 0)
        cum_high3 = trade.get('cum_high3', 0)
        cum_high4 = trade.get('cum_high4', 0)
        cum_high5 = trade.get('cum_high5', 0)

        cum_low = trade.get('cum_low', 0)
        cum_low2 = trade.get('cum_low2', 0)
        cum_low4 = trade.get('cum_low4', 0)
        cum_low5 = trade.get('cum_low5', 0)

        vwap360 = trade.get('vwap360', 0)

        sma360 = trade.get('sma360', 0)
        sma720 = trade.get('sma720', 0)
        sma1000 = trade.get('sma1000', 0)
        sma7200 = trade.get('sma7200', 0)
        sma14400 = trade.get('sma14400', 0)
        sma28800 = trade.get('sma28800', 0)
        diff_sma360 = trade.get('diff_sma360', 0)

        tr1 = trade.get('trend_ratio1', 0)
        tr2 = trade.get('trend_ratio2', 0)
        tr3 = trade.get('trend_ratio3', 0)

        # if tr3 < -160 and tr2 < -75 and tr1 < -12.5 and dtp2 > 3.25:
        #     return '', False

        # c1
        if True:
            # if trade['Time'].year == 2022:
            #     print(dtp2, tr1, tr2, tr3)

            if reasons.stop_loss in ['c17'] and (cum_low5*.015 < price - cum_low5):
                x = abs(tr1)*18
            else:
                x = atr*std15*13.7
            if (
                (price <= cum_low) and
                (std15 < std15_p90*.3) and
                (diff_sma360 < atr*50) and
                (sma360 <= price <= sma360 + std15*51) and
                (price - cum_low2 < max(300, atr*55)) and
                (x < close_diff360 < atr*70)
            ):
                return 'c1', True

        # c2
        if True:
            # 近 30 分鐘上漲幅度 大於三者的最大值：
            # 180、11×ATR、6×std15（強勁短線動能）；
            # 且當前價 距離 30 分鐘高點不足 2×ATR，接近區間上緣/突破區。
            if (
                (sma1000 < sma360) and
                (atr < std15 < atr*1.75) and
                (cum_high3-atr*2 < price) and
                (cum_low2*1.01 < price) and
                (max(atr*11, std15*6) < close_diff30)
            ):
                return 'c2', True

        # c3
        if True:
            # 價格在 360MA 下方；
            # 360 分鐘跌幅 小於 - 25×std15（中期走弱）；
            # 30 分鐘區間 窄幅震盪（高低差 < 4×std15）；
            # 60 分鐘成交量均量 偏低（volume_ma < 3×ATR）。
            if (
                (price < vwap360) and
                (std15 < std_ma30*1.5) and
                (close_diff360 < -std15*20) and
                (cum_high - cum_low < std15*4) and
                (volume_ma < atr*3)
            ):
                return 'c3', True

        # c4
        if True:
            # 前半小時波動小、區間震盪，但突然上漲
            if (
                (-100 < tr3) and
                (-atr < close_diff30 < std15*2.75) and
                (atr < volume_ma) and
                (min(300, std15*45) < price - cum_low < cum_low*.025) and
                (cum_high - cum_low < atr*6)
            ):
                return 'c4', True

        # c5
        if True:
            is_raise_high = cum_high5 - cum_low5 < price*.055
            if (
                (sma28800*1.0035 < price) and
                (std15_p90*3.25 < price - open_price) and
                (
                    (min(184, std15_p90*(15 if is_raise_high else 5)) < close_diff30) or
                    ((cum_low5*.0146 < close_diff1000) and (
                        vwap360 < price) and reasons.stop_loss in ['c17'])
                ) and
                (min(cum_low5, open_price) <= price < cum_low4*1.019)
            ):
                return 'c5', True

        # c6
        if True:
            # 長週期（close_diff1000）顯示 大趨勢向下；
            # 但短線 30 分鐘 強力反彈。
            # 屬於 空頭大趨勢中的強彈切入。
            if (
                (-price*.08 < close_diff1000 < -min(price*.04, std15*140)) and
                (atr*10 < close_diff30)
            ):
                return 'c6', True

        # c7
        if True:
            # 波動度偏高；價格明顯高於長短期均線、且高出 360MA；30 分鐘漲幅大。
            # 典型 強勢多頭趨勢延續 的追價型訊號。
            if (
                (dtp < 20) and
                (sma1000 < sma360 < price) and
                (std15*25 < close_diff30)
            ):
                return 'c7', True

        # c8
        if True:
            # 時段限制：16:00–23:59；
            # 價格 貼近 360MA；360 分鐘中期強多；當前價接近區間高點；短期波動低於 ATR（波動收斂）。
            # 屬於 強勢多頭、夜盤在均線附近拉高且臨近高點 的切入。
            if (
                (std_ma30 < atr) and
                (now.hour in range(10, 24)) and
                (abs(tr1) < 10) and
                (dtp2*70 < close_diff360) and
                (cum_high - price < dtp*3)
            ):
                return 'c8', True

        # c9
        if True:
            if (
                (std15_p90*13 < cum_low - price) and
                (sma14400 < cum_high) and
                (atr < cum_high - price)
            ):
                return 'c9', True

        # c10
        if True:
            if (
                (abs(std15 - std_ma30) < 30) and
                (atr*.5 < std15 < atr < 30) and
                (min(120, atr*20) < close_diff360 < atr*55) and
                (std15*14.5 < close_diff30 < std15*20) and
                (atr*.5 < cum_high - price < atr*3) and
                (std15*10 < volume_ma < std15*20)
            ):
                return 'c10', True

        # c11
        if True:
            if (
                (sma360 < price) and
                (cum_low5 < cum_high3*.99) and
                (dtp2*25 < price - cum_low5) and
                (sma28800*1.025 < sma360 < sma720*.99)
            ):
                return 'c11', True

        # c12
        if True:
            if (
                (sma360*1.013 < cum_high3) and
                (min(price*.025, std15*30) < cum_high3 - cum_low4) and
                (sma28800*.97 < price < sma720 - atr*5) and
                (price < cum_high3 - std15*14) and
                (cum_low5*1.0125 < sma360 < price) and
                (min(140, atr*17) < close_diff120)
            ):
                return 'c12', True

        # c13
        if True:
            if (
                (dtp2 < 10) and
                (close_diff30 < -std15*3) and
                (price - cum_low < atr*2.25) and
                (diff_sma360 < -dtp2*8) and
                (25 < tr3) and
                (close_diff360 < -max(cum_low*.0125, atr*45))
            ):
                return 'c13', True

        # c14
        if True:
            if (
                (cum_high4*.025 < cum_high4 - cum_low5 < atr*100) and
                (abs(cum_low4 - cum_low5) < atr*3) and
                (price < sma360 - atr*10) and
                (sma7200*.93 < price < sma7200*.975) and
                (price - cum_low5 < atr*.75) and
                (diff_sma360 < -std15*74) and
                (close_diff360 < -std15*15) and
                (close_diff1000 < -std15*30)
            ):
                return 'c14', True

        # c15
        if True:
            if (
                (max(sma360 + std15*5, cum_high-atr*2) < price) and
                (max(90, min(180, atr*11)) < close_diff30 < atr*40) and
                (5 <= tr3 < 8)
            ):
                return 'c15', True

        # c16
        if True:
            if (
                (sma14400 < cum_high4) and
                (price < cum_high4*.968) and
                (abs(cum_low4 - cum_low5) < atr*10) and
                (max(70, atr*9) < close_diff30)
            ):
                return 'c16', True

        # c17
        if True:
            if (
                (std15 < std15_p90) and
                (price < min(cum_low, cum_high5*.96)) and
                (close_diff1000 < -cum_high5*.06) and
                (close_diff120 < -atr*24)
            ):
                return 'c17', True

        return '', False


class RaisePosition:
    @staticmethod
    def check(trade, price, basic, reasons, *args):
        atr = trade.get('ATR', 0)
        std15 = trade.get('std15', 0)
        std_ma30 = trade.get('std_ma30', 0)
        volume_ma = trade.get('volume_ma', 0)

        vwap1200 = trade.get('vwap1200', 0)

        sma360 = trade.get('sma360', 0)
        sma720 = trade.get('sma720', 0)
        sma1000 = trade.get('sma1000', 0)
        h_sma360 = trade.get('h_sma360', 0)

        close_diff30 = trade.get('close_diff30', 0)
        close_diff60 = trade.get('close_diff60', 0)
        close_diff120 = trade.get('close_diff120', 0)
        close_diff360 = trade.get('close_diff360', 0)

        cum_high = trade.get('cum_high', 0)
        cum_high2 = trade.get('cum_high2', 0)
        cum_high3 = trade.get('cum_high3', 0)
        cum_high4 = trade.get('cum_high4', 0)
        cum_high5 = trade.get('cum_high5', 0)

        cum_low = trade.get('cum_low', 0)
        cum_low2 = trade.get('cum_low2', 0)
        cum_low3 = trade.get('cum_low3', 0)
        cum_low4 = trade.get('cum_low4', 0)
        cum_low5 = trade.get('cum_low5', 0)

        dtp2 = trade.get('DTP2', 0)
        tr1 = trade.get('trend_ratio1', 0)
        tr2 = trade.get('trend_ratio2', 0)
        tr3 = trade.get('trend_ratio3', 0)

        if tr3 < -70 and tr1 < -10 and dtp2 > 3:
            return '', False

        # c1
        if True:
            if (
                (3 < dtp2) and
                (cum_high < vwap1200 + dtp2*100) and
                (atr*2 < close_diff60 < std15*2) and
                (std15*1 <= price - cum_low3 < dtp2*20) and
                (atr*4 < cum_high - cum_low < std15*10) and
                (atr*2 < volume_ma < std15*30) and
                (0 < close_diff360 < cum_low4*.05)
            ):
                return 'c1', True

        # c2
        if True:
            if (
                (
                    ((std15 < atr) and (tr3 < 0)) or
                    ((dtp2 < 8) and (0 <= tr3))
                ) and
                (tr3 < -55) and
                (close_diff60 <= -std15*30)
            ):
                return 'c2', True

        # c3
        if True:
            if (
                (abs(std15 - std_ma30) < atr) and
                (std15*10 < close_diff360 < atr*50) and
                (max(350, std15*15) < close_diff30) and
                (cum_high - price < atr*7)
            ):
                return 'c3', True

        # c4
        if True:
            if (
                (dtp2 < 14) and
                (-80 < tr3 < 50) and
                (cum_low3*.015 < close_diff120 < cum_low3*.03) and
                (std15*2.25 < cum_high - price) and
                (dtp2*30 < cum_high3 - price < cum_high3*.045)
            ):
                return 'c4', True

        # c5
        if True:
            if (
                (price < sma360) and
                (h_sma360 < -std15*7.5) and
                (close_diff360 < -dtp2*25) and
                (cum_high - cum_low < std15*3.75) and
                (volume_ma < atr*10) and
                (std15*17.5 <= price - cum_low4 < dtp2*90)
            ):
                return 'c5', True

        # c6
        if True:
            if (
                (tr2 < 300) and
                (-dtp2*2.5 < price - sma360 < dtp2*3.8) and
                (cum_high2 - cum_low3 < std15*130) and
                (std15*35 < close_diff360 < cum_low4*.02) and
                (cum_high - price < atr*1.25) and
                (std_ma30 < atr)
            ):
                return 'c6', True

        # c7
        if True:
            if (
                (-70 < tr2 < 120) and
                (-70 < tr3 < 150) and
                (2 < dtp2 < 15) and
                (atr*(11.5 if -10 < tr2 else 11.75) < close_diff60) and
                (sma1000 + std15*7.5 < price) and
                (dtp2*27.25 < close_diff30 < dtp2*40)
            ):
                return 'c7', True

        # c8
        if True:
            if (
                (cum_low3 < cum_high2*.985) and
                (std15*4.5 < close_diff30) and
                (sma360 < sma720*.975)
            ):
                return 'c8', True

        return '', False


class StopLoss:
    @staticmethod
    def check(trade, price, basic, reasons, *args):
        atr = trade.get('ATR', 0)
        dtp = trade.get('DTP', 0)
        dtp2 = trade.get('DTP2', 0)
        std15 = trade.get('std15', 0)
        std15_p90 = trade.get('std15_p90', 0)
        # std_ma30 = trade.get('std_ma30', 0)
        volume_ma = trade.get('volume_ma', 0)

        cum_high = trade.get('cum_high', 0)
        cum_high2 = trade.get('cum_high2', 0)
        cum_high3 = trade.get('cum_high3', 0)
        cum_high4 = trade.get('cum_high4', 0)

        cum_low = trade.get('cum_low', 0)
        cum_low2 = trade.get('cum_low2', 0)
        cum_low3 = trade.get('cum_low3', 0)
        cum_low4 = trade.get('cum_low4', 0)
        cum_low5 = trade.get('cum_low5', 0)

        vwap360 = trade.get('vwap360', 0)
        vwap600 = trade.get('vwap600', 0)
        vwap28800 = trade.get('vwap28800', 0)

        sma360 = trade.get('sma360', 0)
        sma1000 = trade.get('sma1000', 0)
        sma28800 = trade.get('sma28800', 0)
        diff_sma360 = trade.get('diff_sma360', 0)
        h_sma360 = trade.get('h_sma360', 0)

        close_diff30 = trade.get('close_diff30', 0)
        close_diff60 = trade.get('close_diff60', 0)
        close_diff120 = trade.get('close_diff120', 0)
        close_diff360 = trade.get('close_diff360', 0)
        close_diff1800 = trade.get('close_diff1800', 0)

        tr2 = trade.get('trend_ratio2', 0)
        tr3 = trade.get('trend_ratio3', 0)

        if 20 < dtp and -20 < tr2 < 10:
            return '', False

        # c1
        if True:
            # 價格仍高於 360MA（中線尚未完全轉弱），但單筆虧損擴大，且價格已跌破區間低點。
            # → 屬於 區間跌破後的中高度虧損停損。
            if (
                (-atr*120 < diff_sma360 < atr*90) and
                (-800 < close_diff360 < -atr*15) and
                (sma360-std15*20 < price <= cum_low-atr*.75)
            ):
                return 'c1', True

        # # c2
        # if True:
        #     # 中期均線斜率偏弱；虧損介於 -price×1.6%, -50×ATR, -25×ATR 之間；且價格跌破區間低點。
        #     # → 屬於 中期轉弱後的區間跌破停損。
        #     if (
        #         (-atr*10 < price - cum_low2 < -atr*10) and
        #         (diff_sma360 <= std15*10) and
        #         (price <= cum_low)
        #     ):
        #         return 'c2', True

        # c3
        if True:
            # 當波動低、價格低於 1000MA 超過 200 點，且虧損介於 -5% ~ -min(900, 300×std15)。
            # → 低波動下的中長期走弱停損。
            if (
                (dtp2 < 6) and
                (cum_high*.007 < cum_high2 - price < cum_high*.04) and
                (close_diff360 <= -dtp2*190) and
                (price < vwap600)
            ):
                return 'c3', True

        # c4
        if True:
            if (
                (tr2 < 0) and
                (vwap360 < vwap600 - atr*5) and
                # (cum_high3*.03 < cum_high4 - price) and
                # (close_diff1800 < -cum_high4*.02) and
                (abs(cum_low4 - cum_low5) < atr*3) and
                (close_diff60 < -dtp2*60) and
                (close_diff360 < -dtp2*90)
            ):
                return 'c4', True

        # c5
        if True:
            # 價格在長期均線（1000MA）下方不多（< 5×std15）；距離高點在 25×ATR ~ 40×ATR 區間；目前無獲利。
            # → 漲勢乏力、回檔未止時的防守性停損。
            if (
                (max(cum_low2*.01, atr*20) < cum_high -
                 price < cum_low2*.025)
            ):
                return 'c5', True

        # c6
        if True:
            # 360 分鐘漲幅已經漲多；距離長期高點仍有下壓空間；當前虧損不大。
            # → 多頭漲多回檔初期的提前止損。
            if (
                (-std15*1 < close_diff30) and
                (max(200, atr*30) < close_diff360) and
                (max(70, atr*6) < cum_high2 - price)
            ):
                return 'c6', True

        # c7
        if True:
            # 中期轉弱；長期高點雖高於 720MA，但低點低於 720MA；價格仍在 360MA 上方；
            # 虧損介於 -25×ATR 到 -15×ATR。
            # → 反彈無力，且價格在短中期均線之間徘徊的止損。
            if (
                (-atr*32.5 < price - cum_high4 < -dtp2*5) and
                (close_diff360 < -atr*10) and
                (vwap600 + std15*15 < cum_high2) and
                (cum_low2 < vwap600 - atr*20) and
                (sma360 + std15*11 < price)
            ):
                return 'c7', True

        # c8
        if True:
            # 成交量放大；價格已低於上次進場價 超過 70 點或 10×ATR；中期漲幅偏大，但現價離長期高點仍遠。
            # → 在高檔放量回檔時的風險停損。
            if (
                (sma1000 < price) and
                (close_diff30 < -atr*4) and
                (min(20, atr*6) < cum_high3 - cum_low2) and
                (atr*35 < cum_high2 - price)
            ):
                return 'c8', True

        # c9
        if True:
            # 收盤價相對 360MA 的平均偏離過大；量能極低；30 分鐘內下跌超過 6×ATR；已有虧損。
            # → 低量急跌、均線下壓的結構性止損。
            if (
                (tr3 < 0) and
                (h_sma360 < -atr*3.5) and
                (volume_ma < dtp2*2.75) and
                (close_diff30 < -atr*4)
            ):
                return 'c9', True

        # c10
        if True:
            # 360MA 斜率轉負，現價距離長期高點超過 23×ATR；短線下跌超過 15×ATR；虧損超過 5×ATR。
            # → 中長期均線翻空時的強制停損。
            if (
                (close_diff360 < -atr*5) and
                (diff_sma360 < -atr*.5) and
                (atr*23 < cum_high2 - price) and
                (close_diff30 < -atr*15)
            ):
                return 'c10', True

        # # c11
        # if True:
        #     # 成交量低於波動標準，距離高點超過 8×ATR，價格也在 1000MA 下方；
        #     # 波動度中等偏高；整體平均報酬為 -17～-25×(ATR 或 std15)；單筆虧損在 -750 and -34×ATR 之間。
        #     # → 長期走弱、量縮下跌中的全面停損信號。
        #     if (
        #         (-cum_high2*.025 < close_diff60 <= -atr*15) and
        #         (atr*6 < cum_high - price) and
        #         # (price < sma1000 - std15*0) and
        #         (min(30, atr*2) < std15) and
        #         (-std15*25 < close_diff120 < -atr*10)
        #     ):
        #         return 'c11', True

        # c12
        if True:
            if (
                (-price*.03 < close_diff360 < -atr*30) and
                (atr*40 < cum_high2 - price) and
                (close_diff30 < -atr*10)
            ):
                return 'c12', True

        # # c13
        # if True:
        #     if (
        #         (profit < -max(10, std15)*1.25) and
        #         (close_diff60 < -atr*2.75) and
        #         (math.ceil(.6*max_qty) < total_qty) and
        #         (-atr*30 < avg_profit < std15*1) and
        #         (min(225, atr*25) < close_diff360) and
        #         (atr*3 < cum_high3 - avg_cost)
        #     ):
        #         return 'c13', True

        # c14
        if True:
            if (
                (diff_sma360 < -atr*3) and
                (close_diff60 < -std15*5.5) and
                (min(30, std15) < cum_high3 - cum_low < atr*16) and
                (atr*8 < cum_high - price) and
                (10 < tr2)
            ):
                return 'c14', True

        # # c15
        # if True:
        #     if (
        #         (atr < price - entry10['price']) and
        #         (abs(cum_high - cum_high2) < atr*30) and
        #         (max(150, atr*17) < cum_high2 - avg_cost) and
        #         (close_diff30 < -std15) and
        #         (close_diff120 < -min(150, atr*10))
        #     ):
        #         return 'c15', True

        # # c16
        # if True:
        #     if (
        #         (tr3 < -10) and
        #         (std15_p90*2 < price - cum_low3 < std15*40) and
        #         (cum_high2*.02 < cum_high2 - price) and
        #         (close_diff360 < -atr*15) and
        #         (close_diff120 < -dtp2*80) and
        #         (price < cum_high3*.96)
        #     ):
        #         return 'c16', True

        # c17
        if True:
            if (
                (cum_low-dtp2 < price) and
                (1.03 <= cum_high3/sma28800 < 1.09) and
                (1.04 < price/vwap28800) and
                (atr*3.5 < cum_high3 - price)
            ):
                return 'c17', True

        # # c18
        # if True:
        #     if (
        #         # (math.ceil(.7*max_qty) < total_qty) and
        #         (1.045 < cum_high3/sma28800) and
        #         (atr*5 < cum_high3 - price) and
        #         (atr*10 < cum_high3 - cum_low4) and
        #         (-atr*2 < close_diff120)
        #     ):
        #         return 'c18', True

        # c19
        if True:
            if (
                (atr*2.5 < std15) and
                (close_diff30 < -cum_high4*.009) and
                (-cum_high2*.02 < price - vwap360 < atr*4)
            ):
                return 'c19', True

        # # c20
        # if True:
        #     if (
        #         (now.weekday() == 4) and
        #         ((.4 if max_qty < 10 else .8)*max_qty < total_qty) and
        #         (-atr*4 < price - avg_cost < atr*10) and
        #         (volume_ma < std_ma30*3)
        #     ):
        #         return 'c20', True

        # # c21
        # if True:
        #     if (
        #         (6 < dtp2) and
        #         (tr2 < 0) and
        #         (abs(stop_profit_price - entry0['price']) < dtp*3) and
        #         (.5*max_qty < total_qty) and
        #         (-cum_high4*.02 < price - avg_cost < cum_low2*.01) and
        #         (close_diff30 < abs(tr2)*3)
        #     ):
        #         return 'c21', True

        # # c22
        # if True:
        #     if (
        #         (price < vwap600 + atr*5) and
        #         (tr2 < -35) and
        #         (abs(cum_high - cum_high2) < atr*1) and
        #         (close_diff30 < -dtp2*30) and
        #         (.8*max_qty < total_qty)
        #     ):
        #         return 'c22', True

        # c23
        if True:
            if (
                (reasons.stop_profit != '') and
                (close_diff30 < -dtp2*8)
            ):
                return 'c23', True

        # # c24
        # if True:
        #     if (
        #         (reasons.stop_loss != '') and
        #         (tr3 < -7.5) and
        #         (6 < dtp2 < 10) and
        #         (-dtp2*15 < avg_profit) and
        #         (close_diff30 < -dtp2*5) and
        #         (.6*max_qty < total_qty)
        #     ):
        #         return 'c24', True

        return '', False


class StopProfit:
    @staticmethod
    def check(trade, price, basic, reasons, *args):
        total_qty, max_qty = basic
        stop_profit_price = args[0]

        atr = trade.get('ATR', 0)
        dtp = trade.get('DTP', 0)
        dtp2 = trade.get('DTP2', 0)
        std15 = trade.get('std15', 0)
        # std_ma30 = trade.get('std_ma30', 0)
        std15_p90 = trade.get('std15_p90', 0)
        volume_ma = trade.get('volume_ma', 0)

        cum_high = trade.get('cum_high', 0)
        cum_high2 = trade.get('cum_high2', 0)
        cum_high3 = trade.get('cum_high3', 0)
        cum_high4 = trade.get('cum_high4', 0)
        cum_high5 = trade.get('cum_high5', 0)

        cum_low = trade.get('cum_low', 0)
        cum_low2 = trade.get('cum_low2', 0)
        cum_low3 = trade.get('cum_low3', 0)
        cum_low4 = trade.get('cum_low4', 0)
        cum_low5 = trade.get('cum_low5', 0)

        close_diff30 = trade.get('close_diff30', 0)
        close_diff60 = trade.get('close_diff60', 0)
        close_diff120 = trade.get('close_diff120', 0)
        close_diff360 = trade.get('close_diff360', 0)
        close_diff1000 = trade.get('close_diff1000', 0)

        vwap600 = trade.get('vwap600', 0)
        # vwap1200 = trade.get('vwap1200', 0)

        # sma720 = trade.get('sma720', 0)
        sma1000 = trade.get('sma1000', 0)
        sma28800 = trade.get('sma28800', 0)
        h_sma360 = trade.get('h_sma360', 0)
        diff_sma360 = trade.get('diff_sma360', 0)

        tr1 = trade.get('trend_ratio1', 0)
        tr2 = trade.get('trend_ratio2', 0)
        tr3 = trade.get('trend_ratio3', 0)

        if tr3 > 250 and tr2 > 100 and tr1 > 10 and dtp2 > 4:
            return '', False

        # c1
        if True:
            # 與均線的乖離大但趨勢轉緩；短中期漲幅有限；獲利已達高值；價格接近區間高點，且短線漲幅有限。
            # → 短線漲多、動能減弱時的獲利了結點。
            if (
                (abs(cum_high - cum_high2) < atr*20) and
                (max(atr*10, std15*5, price*.005) <= price - cum_low) and
                (-atr*8 < h_sma360) and
                (cum_high - std15*.25 <= price) and
                (close_diff30 < std15*9)
            ):
                return 'c1', True

        # c2
        if True:
            # 均線與中期漲幅溫和（趨勢仍多但動能放緩）；單筆獲利介於 50～max(24×ATR 或 價格×0.9%)；
            # 成交量低迷、短線漲幅極小。
            # → 漲勢減緩、量縮時分批停利。
            if (
                (10 < tr1) and
                (volume_ma < std15) and
                (0 < close_diff30 < std15) and
                (0 < diff_sma360 < std15*10) and
                (0 < close_diff360 < atr*15)
            ):
                return 'c2', True

        # c3
        if True:
            # 總報酬約為指數的 9%～22.5%；單筆獲利達指數的 2.25%～3%；價格距進場點 > 3×ATR；距高點仍有空間。
            # → 中段上漲後的階段性停利。
            if (
                (atr*3 < price - cum_low) and
                (atr*5 < cum_high2 - price) and
                (cum_low*.0225 < close_diff60 < cum_low*.03)
            ):
                return 'c3', True

        # c4
        if True:
            # 總獲利達中高區間；360 分鐘漲幅已大；波動上升。
            # → 中期漲勢過大時的階段性停利。
            if (
                (atr*1.75 < std15) and
                (atr*80 < close_diff360 < price*.2)
            ):
                return 'c4', True

        # c5
        if True:
            # 均線趨勢轉緩（斜率下降）、短期獲利達標；價格離高點仍遠、360 分鐘轉跌；但仍高於長期均線。
            # → 漲勢反轉初期的防守性停利。
            if (
                (dtp2*30 < price - cum_low) and
                (diff_sma360 < atr*2) and
                (min(210, std15*34) < cum_high - price) and
                (close_diff360 < -atr*7) and
                (sma1000 - std15*55 < price)
            ):
                return 'c5', True

        # c6
        if True:
            # 中期漲幅過大；現價已從長期高點回檔；獲利 > 5×ATR。
            # → 漲多後反轉風險高的停利。
            if (
                (atr*4 < price - cum_low3) and
                (max(230, atr*40) < close_diff360) and
                (max(70, atr*26) < cum_high2 - price)
            ):
                return 'c6', True

        # c7
        if True:
            # 短線急跌（30 分鐘下跌 >5×std15）；量縮；目前獲利在 1～7×std15。
            # → 短線急跌時的快速停利保護。
            if (
                (volume_ma < std15*2) and
                (close_diff30 < -std15*5) and
                (atr <= price - cum_low2 < std15*10)
            ):
                return 'c7', True

        # c8
        if True:
            # 波動極高；獲利已超過 min(2.5%, 14×ATR)；中期漲幅超過 600；平均報酬達 2×std15；距高點仍有空間。
            # → 高波動大漲後的獲利落袋。
            if (
                (max(60, std15_p90*1.75) < std15) and
                (min(510, price*.0325) < close_diff360) and
                (atr < cum_high - price)
            ):
                return 'c8', True

        # # c9
        # if True:
        #     # 部位超過 50% 的情況下，長期趨勢向上，但短線已經漲不動，而且最後一筆部位的獲利不大
        #     if (
        #         (atr < price*.0005) and
        #         (std15 < price*.001) and
        #         (abs(cum_high - cum_high2) < atr*4.25) and
        #         # (atr*2 < price - cum_low) and
        #         # (.5*max_qty < total_qty) and
        #         (atr*100 < close_diff360) and
        #         (atr*30 < diff_sma360) and
        #         (atr*2 < price - cum_low < atr*15) and
        #         (-atr*15 < close_diff60 < std15*5) and
        #         (sma1000 + std15*60 < price)
        #     ):
        #         return 'c9', True

        # c10
        if True:
            # 均線乖離過大；量縮；短線急跌超過 50 點或 10×std15；平均報酬已超過 100。
            # → 高報酬後的急跌保護性停利。
            if (
                (std15_p90*1 < cum_high4 - cum_low3) and
                (atr*8 < h_sma360) and
                (close_diff30 < -dtp2*30) and
                (std15*1 < cum_high2 - cum_low4)
            ):
                return 'c10', True

        # c11
        if True:
            # 成交量偏低、波動中等偏高；總損益仍在安全範圍內；價格接近長期均線下緣；距高點仍遠。
            # → 多頭轉弱前的低量保守性停利。
            if (
                (-dtp < cum_high4 - cum_low3 < atr*15) and
                (atr*.5 < std15) and
                (volume_ma < std15*15) and
                (atr*12 < cum_high - price) and
                (sma1000 - atr*10 < price < sma1000)
            ):
                return 'c11', True

        # c12
        if True:
            if (
                (price - cum_low2 < atr*7) and
                (.1*max_qty < total_qty) and
                (min(100, atr*8) < cum_high2 - cum_low4) and
                (atr*.75 < price - cum_low < atr) and
                (max(120, std15*10) < close_diff360)
            ):
                return 'c12', True

        # c13
        if True:
            if (
                (atr*3 < price - cum_low4 < atr*16) and
                (dtp2*6 < cum_high2 - cum_low5) and
                (close_diff30 < -std15*2) and
                (close_diff120 < -min(170, atr*15))
            ):
                return 'c13', True

        # c14
        if True:
            if (
                (close_diff60 < -atr*2) and
                (cum_high - cum_low < atr*2)
            ):
                return 'c14', True

        # c15
        if True:
            if (
                (vwap600 + atr*1.5 < price) and
                (atr*12 < cum_high2 - cum_low4) and
                (close_diff60 < -max(120, std15*18)) and
                (close_diff30 < -min(80, std15*4))
            ):
                return 'c15', True

        # c16
        if True:
            if (
                # (price < vwap1200) and
                (close_diff60 < -atr*4) and
                (min(20, atr) < cum_high4 - cum_low3) and
                (sma1000 < price < vwap600 + dtp2*30) and
                (atr*13 < cum_high2 - price) and
                (cum_high3 - cum_low2 < atr*15)
            ):
                return 'c16', True

        # # c17
        # if True:
        #     if (
        #         (sma7200 - std15*4 < price < sma28800) and
        #         (price - cum_low3 < atr*20) and
        #         (std15*5 < volume_ma < std15*24) and
        #         (cum_high4 < sma28800 + std15*6) and
        #         (cum_high4 - cum_low4 < std15*31) and
        #         (std15*4.25 < cum_high - price) and
        #         (close_diff60 < -max(60, std15*8)) and
        #         (close_diff60 < -std15*5)
        #     ):
        #         return 'c17', True

        # c18
        if True:
            if (
                (std15 < atr*.4) and
                (close_diff360 < -max(cum_high4*.02, atr*20)) and
                (close_diff360 < -cum_high5*.015)
            ):
                return 'c18', True

        # c19
        if True:
            if (
                (price*.0225 < close_diff1000) and
                (close_diff60 < -dtp2*3) and
                (dtp2*15 < cum_high5 - price) and
                (atr*7 < price - cum_low) and
                (dtp2*6 < close_diff360)
            ):
                return 'c19', True

        # c20
        if True:
            if (
                (sma28800 + atr*40 < price) and
                (atr*15 < close_diff60) and
                (min(1000, cum_low4*.03) < price - cum_low4) and
                (cum_high - price < atr*.5) and
                (cum_low*.03 < price - cum_low3)
            ):
                return 'c20', True

        # # c21
        # if True:
        #     if (
        #         (sma28800 < price) and
        #         (atr*3 < close_diff120 < atr*425) and
        #         (atr*.25 < price - cum_low) and
        #         (price*.0125 < close_diff360) and
        #         (close_diff60 < -cum_high*.01) and
        #         (price - cum_low2 < atr*5)
        #     ):
        #         return 'c21', True

        # c22
        if True:
            if (
                (tr2 < 0) and
                (abs(stop_profit_price - cum_low4) < dtp*5) and
                (cum_high4*.001 < price - cum_low) and
                (dtp*6 < cum_high2 - price)
            ):
                return 'c22', True

        return '', False


class StrategyConfig:

    __version__ = '2.0.0'
    name = '期貨無腦多'
    market = 'Futures'
    Targets = ['TMF']
    PositionLimit = 99
    transfer_position = True
    margin = 18000
    multipler = 50
    mode = 'long'
    scale = '1T'
    kbarScales = ['1T']
    raiseQuota = True
    open_qty = 1
    raise_qty = 2
    stop_loss_qty = 1
    stop_profit_qty = 1
    leverage = 1

    positions = None
    avg_cost = np.inf
    record_high = 0
    open_price = np.inf
    stop_profit_price = np.inf
    stop_loss_price = -np.inf

    # 過濾掉不監控的清單，沒有等號後面空白
    FILTER_OUT = [
        f'MXF{time_tool.GetDueMonth()}',
        f'TXF{time_tool.GetDueMonth()}',
        f'SRF{time_tool.GetDueMonth()}',
        # 'Put', 'Call', 'TXO', 'TX',
        '00991A'
    ]

    # 現股/融資 (Cash/MarginTrading/ShortSelling)
    ORDER_COND1 = 'MarginTrading'
    ORDER_COND2 = 'ShortSelling'

    previous_price = 0
    Features = [
        'Time', 'name', 'Open', 'High', 'Low', 'Close', 'Volume', 'Amount',
        'period', 'date',
        'yClose', 'tOpen', 'tTime',
        'close_diff30', 'close_diff60', 'close_diff120', 'close_diff360',
        'close_diff1000', 'close_diff1800',
        'std15', 'ATR', 'volume_ma', 'DTP', 'DTP2',
        'cum_low', 'cum_high', 'cum_low2', 'cum_high2', 'cum_low3', 'cum_high3',
        'cum_low4', 'cum_high4', 'cum_low5', 'cum_high5',
        'sma360', 'sma600', 'sma720', 'sma1000', 'sma7200', 'sma14400', 'sma28800',
        'vwap360', 'vwap600', 'vwap1200', 'vwap28800',
        'diff_sma360', 'std_ma30', 'h_sma360', 'std15_p10', 'std15_p90',
        'std3600_max',
        'trend_ratio1', 'trend_ratio2', 'trend_ratio3'
    ]

    def __init__(self, account_name: str, strategy: str, **kwargs):
        self.backtest = kwargs.get('backtest', False)
        self.account_name = account_name
        self.positions = Position(account_name=account_name, strategy=strategy)
        self.avg_cost = self.positions.average_cost()

        self._update_delivery_date(account_name, self.name)
        self._clean_unknown_strategy(account_name)
        self.max_qty = self._query_max_qty(account_name, self.name)
        # self.max_qty = {f'TMF{time_tool.GetDueMonth()}': 0, 'TX': 10}

        self.tempFile = f'./lib/{strategy}_temp_{account_name}.pkl'
        try:
            self.tempData = joblib.load(self.tempFile)
            self.hedge_base_price = self.tempData.get('hedge_base_price', 0)
            self.close_time = self.tempData.get('close_time', None)
            self.reasons = self.tempData.get('reasons', Reasons())
        except:
            self.hedge_base_price = 0
            self.close_time = None
            self.reasons = Reasons()
            self.dump_tempfile()

        logging.info(f'[{self.name}] Strategy Ver {self.__version__}')
        logging.info(f'[{self.name}] Max quantity: {self.max_qty}')
        logging.info(
            f"[{self.name}] Position entries: {self.positions.entries}")
        logging.info(
            f"[{self.name}] Total entry quantity: {sum([e['quantity'] for e in self.positions.entries])}")

    @staticmethod
    def _query_max_qty(account_name: str, strategy: str):
        condition = MaxQuantityList.account == account_name
        condition &= MaxQuantityList.strategy == strategy

        df = db.query(MaxQuantityList, condition)
        max_qty = df.set_index('target')['max_quantity'].to_dict()
        return max_qty

    def _clean_unknown_strategy(self, account_name: str):
        if self.backtest:
            return

        logging.info(f'[{account_name}] Cleaning unknown strategy data...')
        db.delete(
            SecurityInfo,
            SecurityInfo.account == account_name,
            SecurityInfo.strategy == 'unknown'
        )
        db.delete(
            PositionTable,
            PositionTable.account == account_name,
            PositionTable.strategy == 'unknown'
        )

    @staticmethod
    def _update_delivery_date(account_name: str, strategy: str):
        condition = MaxQuantityList.account == account_name
        condition &= MaxQuantityList.strategy == strategy
        condition &= MaxQuantityList.target.contains('TMF')

        df = db.query(MaxQuantityList, condition)

        target = f'TMF{time_tool.GetDueMonth()}'
        if df[df.target == target].empty and not df.empty:
            db.update(MaxQuantityList, {'target': target}, condition)

    @staticmethod
    def update_max_qty(account_name: str, strategy: str, target: str, max_qty: int):
        condition = MaxQuantityList.account == account_name
        condition &= MaxQuantityList.strategy == strategy
        condition &= MaxQuantityList.target == target
        db.update(MaxQuantityList, {'max_quantity': max_qty}, condition)

    def dump_tempfile(self):
        if self.backtest:
            self.tempData = {
                'hedge_base_price': self.hedge_base_price,
                'close_time': self.close_time,
            }
            return
        joblib.dump(
            {
                'hedge_base_price': self.hedge_base_price,
                'close_time': self.close_time,
                'reasons': self.reasons
            },
            self.tempFile
        )

    @staticmethod
    def add_features(df, scale='1T'):
        df['yClose'] = df.Close.shift().fillna(df.Close)
        df['tOpen'] = df.Open.shift(-1).fillna(df.Close)
        df['tTime'] = df.Time.shift(-1).fillna(df.Time)

        df['close_diff30'] = df.Close.shift().diff(30)
        df['close_diff60'] = df.Close.shift().diff(60)
        df['close_diff120'] = df.Close.shift().diff(120)
        df['close_diff360'] = df.Close.shift().diff(360)
        df['close_diff1000'] = df.Close.shift().diff(1000)
        df['close_diff1800'] = df.Close.shift().diff(1800)

        df['std15'] = df.Close.shift().rolling(15).std()
        df['std_ma30'] = df.std15.shift().rolling(30).mean()
        df['std15_p10'] = df['std15'].rolling(720).quantile(0.10)
        df['std15_p90'] = df['std15'].rolling(720).quantile(0.90)
        df['std3600_max'] = df['std15'].rolling(3600).max()
        df['ATR'] = signal.ATR(df, 15)
        df['volume_ma'] = df.Volume.shift().rolling(60).mean()

        df['cum_low'] = df.Low.shift().rolling(30).min()
        df['cum_low2'] = df.Low.shift().rolling(360).min()
        df['cum_low3'] = df.Low.shift().rolling(600).min()
        df['cum_low4'] = df.Low.shift().rolling(1440).min()
        df['cum_low5'] = df.Low.shift().rolling(4320).min()

        df['cum_high'] = df.High.shift().rolling(30).max()
        df['cum_high2'] = df.High.shift().rolling(360).max()
        df['cum_high3'] = df.High.shift().rolling(600).max()
        df['cum_high4'] = df.High.shift().rolling(1440).max()
        df['cum_high5'] = df.High.shift().rolling(4320).max()

        df['sma360'] = df.Close.shift().rolling(360).mean()
        df['sma600'] = df.Close.shift().rolling(600).mean()
        df['sma720'] = df.Close.shift().rolling(720).mean()
        df['sma1000'] = df.Close.shift().rolling(1000).mean()
        # df['sma1200'] = df.Close.shift().rolling(1200).mean()
        df['sma7200'] = df.Close.shift().rolling(7200).mean()
        df['sma14400'] = df.Close.shift().rolling(14400).mean()
        df['sma28800'] = df.Close.shift().rolling(28800).mean()
        df['diff_sma360'] = df['sma360'].shift().diff(360)
        df['h_sma360'] = (df.Close - df['sma360']).shift().rolling(120).mean()

        for window in (360, 600, 1200, 28800):
            df[f'vwap{window}'] = signal.VWAP(df, window, shift=1)

        df['DTP'] = 10000*(df.ATR/df.cum_low4)
        df['DTP2'] = 10000*(signal.ATR(df, 3600)/df.cum_low4)

        df['trend_ratio1'] = ((df.Close - df.sma600)/df.ATR).fillna(0)
        df['trend_ratio2'] = ((df.sma360 - df.sma14400)/df.ATR).fillna(0)
        df['trend_ratio3'] = ((df.sma360 - df.sma28800)/df.ATR).fillna(0)
        return df

    def examineOpen(self, trade: dict, price=None, **kwargs) -> bool:
        price = trade['tOpen'] if price is None else price

        cum_high5 = trade.get('cum_high5', 0)
        cum_low5 = trade.get('cum_low5', 0)
        sma28800 = trade.get('sma28800', 0)
        std15_p90 = trade.get('std15_p90', 0)
        dtp2 = trade.get('DTP2', 0)
        tr2 = trade.get('trend_ratio2', 0)

        if 30 < tr2 and 7 < dtp2:
            return False

        if price*.08 < cum_high5 - cum_low5 < price*.125 and abs(price - sma28800) < std15_p90*13:
            return False

        now = (trade['Time'] if 'Time' in trade else datetime.now())
        if (now.hour == 8 and now.minute < 47) or (now.hour == 15 and now.minute < 2):
            self.open_price = price

        args_ = self.open_price,
        c, check_result = ExamineOpen.check(trade, price, self.reasons, *args_)
        if check_result:
            max_qty = self.max_qty.get(trade['name'], 0)
            if c in ['c3', 'c10']:
                self.open_qty = math.ceil(.6*max_qty)
            elif c in ['c11', 'c12', 'c15', 'c17']:
                self.open_qty = math.ceil(.4*max_qty)
            elif c in ['c14', 'c16']:
                self.open_qty = math.ceil(.3*max_qty)
            elif c in ['c2'] and 5 < dtp2 and -50 < tr2:
                self.open_qty = math.ceil(.5*max_qty)
            else:
                self.open_qty = math.ceil(.1*max_qty)

            self.reasons.open = c
            self.close_time = None
            self.hedge_base_price = 0
            self.stop_profit_price = np.inf
            self.stop_loss_price = -np.inf
            self.dump_tempfile()
            return True

        self.reasons.open = ''
        return False

    @staticmethod
    def _get_position_stats(entries, price, cache):
        stats = cache.get('totals') if cache is not None else None
        if stats is None:
            # Preserve the original operations and summation order exactly.
            total_qty = sum(e['quantity'] for e in entries)
            # total_profit = sum(
            #     (price-e['price'])*e['quantity'] for e in entries)
            stats = total_qty
            if cache is not None:
                cache['totals'] = stats
        return stats

    def raise_position(self, trade: dict, entries: list, price=None, **kwargs):
        if not entries:
            return False

        price = trade['tOpen'] if price is None else price

        max_qty = self.max_qty.get(trade['name'], 0)
        base_max_qty = max_qty
        total_qty = self._get_position_stats(
            entries, price, kwargs.get('_position_stats'))

        if total_qty >= max_qty:
            return False

        sma360 = trade.get('sma360', 0)
        sma1000 = trade.get('sma1000')
        sma28800 = trade.get('sma28800')
        std_ma30 = trade.get('std_ma30')
        std15_p10 = trade.get('std15_p10')
        std15_p90 = trade.get('std15_p90')
        cum_high5 = trade.get('cum_high5')
        cum_low5 = trade.get('cum_low5')
        diff_sma360 = trade.get('diff_sma360', 0)

        dtp2 = trade.get('DTP2', 0)
        tr1 = trade.get('trend_ratio1', 0)
        tr2 = trade.get('trend_ratio2', 0)
        tr3 = trade.get('trend_ratio3', 0)

        if 20 < tr2 and 15 < tr3 and 7.5 < dtp2:
            return False

        r1 = (
            (diff_sma360 < 0) and
            (abs(price - sma28800) < std_ma30*30) and
            (std_ma30*2 < std15_p90 - std15_p10)
        )
        r4 = (
            price < min(sma360, cum_high5*.95) and
            price < cum_high5*.9 and
            price < sma360 < sma1000
        )
        r5 = (
            0 < tr3 and
            price*.05 < cum_high5 - cum_low5 < price*.08 and
            abs(price - sma28800) < std15_p90*13
        )

        if r1:
            max_qty *= .8

        if total_qty >= max_qty and (r1):
            logging.info(f'Change max quantity: {max_qty}x')
            return False

        basic = None
        args_ = ()
        c, check_result = RaisePosition.check(
            trade, price, basic, self.reasons, *args_)
        if check_result:
            qty = max(10, base_max_qty)
            if c in ['c5', 'c7', 'c4'] or r4 or r5:
                self.raise_qty = math.ceil(.4*qty)
            else:
                self.raise_qty = math.ceil(.2*qty)

            self.reasons.raise_position = c
            self.close_time = None
            self.hedge_base_price = 0
            return True

        self.reasons.raise_position = ''
        return False

    def stop_loss(self, trade: dict, entries: list, price=None, **kwargs):
        if not entries:
            logging.warning('Entries list is empty')
            return False

        price = trade['tOpen'] if price is None else price
        profit = price - entries[0]['price']

        if profit >= 0:
            self.reasons.stop_loss = ''
            return False

        max_qty = self.max_qty.get(trade['name'], 0)
        total_qty = self._get_position_stats(
            entries, price, kwargs.get('_position_stats'))

        atr = trade.get('ATR')
        std15 = trade.get('std15')
        volume_ma = trade.get('volume_ma')

        dtp2 = trade.get('DTP2', 0)
        tr2 = trade.get('trend_ratio2', 0)
        sma720 = trade.get('sma720', 0)

        if price*.0025 < std15 or (8 < dtp2 < tr2 and sma720 < price):
            self.reasons.stop_loss = ''
            return False

        basic = total_qty, max_qty
        args_ = None,
        c, check_result = StopLoss.check(
            trade, price, basic, self.reasons, *args_)
        if check_result:
            if c in ['c17'] and volume_ma < std15*3:
                self.stop_loss_qty = max(1, math.ceil(.5*max_qty))
            elif c in ['c3', 'c21', 'c8', 'c11', 'c12']:
                self.stop_loss_qty = max(1, math.ceil(.2*max_qty))
            elif c in ['c23'] and tr2 < -30:
                self.stop_loss_qty = max(1, math.ceil(.2*max_qty))
            else:
                self.stop_loss_qty = max(1, math.ceil(.1*max_qty))
            self.reasons.stop_loss = c
            self.hedge_base_price = self.avg_cost if total_qty == 10 else self.hedge_base_price
            self.close_time = (
                trade['Time'] if 'Time' in trade else datetime.now())
            self.stop_profit_price = np.inf
            self.stop_loss_price = price
            self.dump_tempfile()
            return True

        self.reasons.stop_loss = ''
        return False

    def stop_profit(self, trade: dict, entries: list, price=None, **kwargs):
        if not entries:
            logging.warning('Entries list is empty')
            return False

        price = trade['tOpen'] if price is None else price
        profit = price - entries[0]['price']

        if profit <= 0:
            self.reasons.stop_profit = ''
            return False

        max_qty = self.max_qty.get(trade['name'], 0)
        total_qty = self._get_position_stats(
            entries, price, kwargs.get('_position_stats'))

        tr2 = trade.get('trend_ratio2', 0)
        tr2 = 0 if np.isnan(tr2/100) else tr2

        basic = total_qty, max_qty
        args_ = self.stop_profit_price,
        c, check_result = StopProfit.check(
            trade, price, basic, self.reasons, *args_)
        if check_result:
            if c in ['c8'] and 10 < tr2:
                self.stop_profit_qty = max(1, math.ceil((tr2/100)*max_qty))
            elif c in ['c8', 'c22']:
                self.stop_profit_qty = max(1, math.ceil(.3*max_qty))
            elif c in ['c2', 'c12', 'c19', 'c20', 'c15']:
                self.stop_profit_qty = max(1, math.ceil((tr2/100)*max_qty))
            elif c in ['c5']:
                self.stop_profit_qty = max(1, math.ceil(.2*max_qty))
            else:
                self.stop_profit_qty = 1
            self.stop_profit_qty = math.ceil(
                self.stop_profit_qty*max_qty/10)
            self.stop_profit_qty = min(
                self.stop_profit_qty, max_qty, total_qty)

            if self.stop_profit_qty <= 0:
                self.reasons.stop_profit = ''
                return False

            self.reasons.stop_profit = c
            self.hedge_base_price = self.avg_cost if total_qty == 10 else self.hedge_base_price
            self.close_time = (
                trade['Time'] if 'Time' in trade else datetime.now())
            self.stop_profit_price = price
            self.stop_loss_price = -np.inf
            self.dump_tempfile()
            return True

        self.reasons.stop_profit = ''
        return False

    def can_check(self, now: datetime):
        # return True
        return (
            now.second < MonitorFreq and
            time_tool.is_trading_time(
                now,
                td=timedelta(seconds=MonitorFreq),
                market='Futures'
            )
        )

    def get_kbar(self, target: str, scale='1T'):
        '''Get kbar data'''

        df = TradeData.KBars.Freq[self.scale].copy()
        try:
            df = df[df.name == target].tail(1)

            if df.isnull().values.any():
                logging.warning(
                    f"Dataframe contains NaN values for stockid: {target}")
                return {}
            else:
                df = df.to_dict('records')[0]
                return df
        except:
            logging.error(
                f'{df.shape}, {df.index}, {df.columns} {df.tail().to_string()}')
            logging.exception(f'[{target}] get_kbar error:')
            return {'name': target}

    def get_data(self, target: str, price: float):
        return {
            'mode': TradeData.Account.Mode,
            'account': self.account_name,
            'strategy': self.name,
            'name': target,
            'timestamp': datetime.now(),
            'price': price
        }

    def Quantity(self, inputs: dict, **kwargs):
        '''計算建倉口數'''

        quantity = self.open_qty
        target = kwargs.get('target', f'TMF{time_tool.GetDueMonth()}')
        return quantity, self.max_qty.get(target, 0)

    def Open(self, inputs: dict, **kwargs):

        now = datetime.now()
        target = inputs['symbol']
        action = 'Buy'
        actionType = '建倉'
        base_msg = f'【{target}】{self.name} - {self.account_name} '

        if not self.can_check(now):
            return Action()

        if target not in TradeData.Quotes.NowTargets:
            logging.warning(f'{target} not in NowTargets')
            return Action()

        # examineOpen
        K1min = self.get_kbar(target)
        price = TradeDataHandler.getQuotesNow(target).get('price', 0)
        data = self.get_data(target, price)
        atr = round(K1min.get('ATR', -1), 3)
        std15 = round(K1min.get('std15', -1), 3)
        dtp = round(K1min.get('DTP2', -1), 7)
        tr2 = round(K1min.get('trend_ratio2', -1), 3)

        # 新倉
        if price > self.previous_price:
            logging.info(
                f'[Open] 當前指數: \033[91m  {int(price)}\033[0m; ATR: {atr}, STD15: {std15}, DTP: {dtp}, TR: {tr2}')
        elif price < self.previous_price:
            logging.info(
                f'[Open] 當前指數: \033[92m  {int(price)}\033[0m; ATR: {atr}, STD15: {std15}, DTP: {dtp}, TR: {tr2}')
        else:
            logging.info(
                f'[Open] 當前指數:   {int(price)}; ATR: {atr}, STD15: {std15}, DTP: {dtp}, TR: {tr2}')
        self.previous_price = price

        entries = [e for e in self.positions.entries if e['name'] == target]
        if not entries and self.examineOpen(K1min, price=price):
            data.update({
                'quantity': self.open_qty,
                'reason': '建倉'
            })
            self.avg_cost = self.positions.open(data)

            reason = f'{base_msg}|多單進場|{self.reasons.open}|{actionType}|{self.open_qty}|{int(price)}'
            return Action(action, reason, self.open_qty)

        return Action()

    def Close(self, inputs: dict, **kwargs):

        now = datetime.now()
        target = inputs['symbol']
        action = 'Sell'
        actionType = '平倉'
        base_msg = f'【{target}】{self.name} - {self.account_name} '

        if not self.can_check(now):
            return Action()

        if target not in TradeData.Quotes.NowTargets:
            logging.warning(f'{target} not in NowTargets')
            return Action()

        # examineClose
        entries = [e for e in self.positions.entries if e['name'] == target]
        if not entries:
            return Action()
        if not np.isfinite(self.avg_cost):
            self.avg_cost = self.positions.average_cost()

        K1min = self.get_kbar(target)
        price = TradeDataHandler.getQuotesNow(target).get('price', 0)
        cost_price = int(entries[0]['price'])
        profit = int(price - cost_price)
        data = self.get_data(target, price)
        atr = round(K1min.get('ATR', -1), 3)
        std15 = round(K1min.get('std15', -1), 3)
        dtp = round(K1min.get('DTP2', -1), 7)
        tr2 = round(K1min.get('trend_ratio2', -1), 3)

        if price > self.previous_price:
            logging.info(
                f'[Close] 當前指數: \033[91m  {int(price)}\033[0m; COST: {self.avg_cost}, ATR: {atr}, STD15: {std15}, DTP: {dtp}, TR: {tr2}')
        elif price < self.previous_price:
            logging.info(
                f'[Close] 當前指數: \033[92m  {int(price)}\033[0m; COST: {self.avg_cost}, ATR: {atr}, STD15: {std15}, DTP: {dtp}, TR: {tr2}')
        else:
            logging.info(
                f'[Close] 當前指數:   {int(price)}; COST: {self.avg_cost}, ATR: {atr}, STD15: {std15}, DTP: {dtp}, TR: {tr2}')
        self.previous_price = price

        # 加碼
        if self.raise_position(K1min, entries, price=price):
            total_qty = self.positions.total_qty.get(target, 0)
            max_qty = self.max_qty.get(target, 0)
            raise_qty = min(self.raise_qty, max_qty - total_qty)
            if raise_qty:
                data.update({
                    'quantity': raise_qty,
                    'reason': '加碼'
                })
                self.avg_cost = self.positions.open(data)

                reason = f'{base_msg}|多單加碼|{self.reasons.raise_position}|加倉|{raise_qty}|{int(price)}'
                return Action('Buy', reason, raise_qty, True)

        if self.stop_loss(K1min, entries, price=price):
            quantity = min(
                self.stop_loss_qty,
                self.positions.total_qty.get(target, 0)
            )
            if quantity <= 0:
                return Action()

            data.update({
                'quantity': quantity,
                'reason': '停損'
            })
            self.avg_cost = self.positions.close(data)

            reason = f'{base_msg}|多單停損|{self.reasons.stop_loss}|{actionType}|{quantity}|{int(price)}-{cost_price}|{profit}'
            return Action(action, reason, quantity)

        if self.stop_profit(K1min, entries, price=price):
            quantity = min(
                self.stop_profit_qty,
                self.positions.total_qty.get(target, 0)
            )
            data.update({
                'quantity': quantity,
                'reason': '停利'
            })
            if quantity:
                self.avg_cost = self.positions.close(data)

            reason = f'{base_msg}|多單停利|{self.reasons.stop_profit}|{actionType}|{self.stop_profit_qty}|{int(price)}-{cost_price}|{profit}'
            return Action(action, reason, self.stop_profit_qty)

        return Action()

    def transfer(self, target: str, quantity: int):
        price = TradeDataHandler.getQuotesNow(target).get('price', 0)
        for i in range(quantity):
            data = self.get_data(target, price)
            data.update({'quantity': 1, 'reason': '轉倉'})
            self.positions.open(data)
            time.sleep(0.2)

        for k, v in self.max_qty.items():
            if 'TMF' in k:
                self.max_qty[target] = v
                break
