import numpy as np
import pandas as pd
from sys import float_info

from ..config import StrategyList


def AccountingNumber(number: float):
    return f"{'{:,}'.format(number)}"


def convert_statement(df, mode='trading', **kwargs):
    def extract_strategy(msg):
        for s in StrategyList.All:
            if s in msg:
                return s
        return 'Unknown'

    if not df.shape[0]:
        return df

    init_position = kwargs.get('init_position', 1000000)
    market = kwargs.get('market', 'Stocks')
    multipler = kwargs['multipler']
    if mode == 'trading':
        df = df.rename(columns={
            'code': 'Code',
            'price': 'Price',
            'quantity': 'Quantity',
            'msg': 'Reason',
            'amount': 'Amount'
        })
        df['Strategy'] = df.Reason.apply(extract_strategy)
        df['isLong'] = df.Strategy.apply(lambda x: x in StrategyList.Long)
        df['isShort'] = df.isLong == False
        if market == 'Stocks':
            df['isLong'] = df.Strategy.apply(lambda x: x in StrategyList.Long)
            df['isShort'] = df.isLong == False
            df['isOpen'] = (
                ((df.isLong == True) & (df.action == 'Buy')) |
                ((df.isShort == True) & (df.action == 'Sell'))
            )
        else:
            df['isLong'] = (
                ((df.action == 'Buy') & (df.op_type == 'New')) |
                ((df.action == 'Sell') & (df.op_type == 'Cover'))
            )
            df['isShort'] = (
                ((df.action == 'Sell') & (df.op_type == 'New')) |
                ((df.action == 'Buy') & (df.op_type == 'Cover'))
            )
            df['isOpen'] = (df.op_type == 'New')

        target_columns1 = ['Strategy', 'Code', 'isLong', 'isShort']
        target_columns2 = ['Time', 'Price', 'Quantity', 'Amount', 'Reason']
        tb1 = df[df.isOpen == True][target_columns1 + target_columns2]
        tb1.columns = target_columns1 + ['Open' + c for c in target_columns2]

        tb2 = df[df.isOpen == False][target_columns1 + target_columns2]
        tb2.columns = target_columns1 + ['Close' + c for c in target_columns2]

        tb = pd.concat([tb1, tb2]).sort_index()
        tb.CloseAmount = tb.CloseAmount.abs()
        tb.OpenQuantity = tb.OpenQuantity.fillna(tb.CloseQuantity)
        for c in ['Time', 'Price', 'Amount', 'Reason']:
            col = f'Open{c}'
            tb[col] = tb.groupby('Code')[col].ffill()

        tb['OpenAmount'] = (tb.OpenPrice*tb.OpenQuantity).abs()
        tb['CloseAmount'] = (tb.ClosePrice*tb.CloseQuantity).abs()
        tb['profit'] = (tb.CloseAmount - tb.OpenAmount)*(tb.isShort*(-2)+1)
        totalExpense = 0
        tb.profit = tb.profit*tb.Strategy.map(multipler) - totalExpense
        if market == 'Stocks':
            tb['returns'] = 100*(tb.profit/tb.OpenAmount).round(4)
        else:
            margins = {'MX': 46000, 'TX': 167000}
            cost = tb.Code.apply(lambda x: x[:2]).map(margins)
            tb['returns'] = 100*(tb.profit/cost).round(4)
        tb['balance'] = init_position + tb.profit.cumsum()
        tb = tb.dropna().reset_index(drop=True)

        for index, row in tb.iterrows():
            sub_string = f'【{row.Code}】{row.Strategy}'
            tb.at[index, 'OpenReason'] = row.OpenReason.replace(
                sub_string, '').replace('-', '')
            tb.at[index, 'CloseReason'] = row.CloseReason.replace(
                sub_string, '').replace('-', '')
        return tb

    else:
        df.OpenAmount = df.OpenAmount.astype('int64')
        df.CloseAmount = df.CloseAmount.astype('int64')
        df.ClosePrice = df.ClosePrice.round(2)

        if market == 'Stocks':
            netOpenAmount = (df.OpenAmount + df.OpenFee)
            netCloseAmount = (df.CloseAmount - df.CloseFee - df.Tax)
            df['profit'] = (netCloseAmount - netOpenAmount).astype('int64')
            df['returns'] = (
                100*(df.CloseAmount/df.OpenAmount - 1)).round(2)
        else:
            sign = 1 if kwargs['isLong'] else -1

            df['profit'] = (df.ClosePrice - df.OpenPrice)*df.CloseQuantity
            totalExpense = (df.OpenFee + df.CloseFee + df.Tax)*sign
            df.profit = df.profit*multipler - totalExpense
            df['returns'] = (
                sign*100*((df.ClosePrice/df.OpenPrice)**sign - 1)).round(2)

        df.profit = df.profit.round()
        df['iswin'] = df.profit > 0

        if not kwargs['isLong']:
            df.profit *= -1
            df.returns *= -1
        df['balance'] = init_position + df.profit.cumsum()

        return df


def compute_profits(tb):
    win_loss = computeWinLoss(tb)
    total_profit = tb.profit.sum()
    df_profit = tb[tb.profit > 0].copy()
    df_loss = tb[tb.profit <= 0].copy()

    has_profits = df_profit.shape[0]
    has_loss = df_loss.shape[0]

    # 毛利/毛損
    gross_profit = df_profit.profit.sum() if has_profits else 0
    gross_loss = df_loss.profit.sum() if has_loss else 0

    if has_loss:
        profit_factor = round(abs(gross_profit/gross_loss), 2)
        ratio1 = round(
            abs(df_profit.profit.mean()/df_loss.profit.mean()), 2)
    else:
        profit_factor = np.inf
        ratio1 = np.inf

    if total_profit < 0:
        profit_factor *= -1

    # 平均獲利/虧損金額
    df_profit.profit /= df_profit.qty
    mean_profit = df_profit.profit.mean() if has_profits else 0
    median_profit = df_profit.profit.median() if has_profits else 0
    max_profit = df_profit.profit.max() if has_profits else 0

    df_loss.profit /= df_loss.qty
    mean_loss = df_loss.profit.mean() if has_loss else 0
    median_loss = df_loss.profit.median() if has_loss else 0
    max_loss = df_loss.profit.min() if has_loss else 0

    profits = {
        'TotalTrade': tb.shape[0],
        'Wins': win_loss[True],
        'Losses': win_loss[False],
        'WinRate': round(100*win_loss[True]/tb.shape[0], 2) if tb.shape[0] else 0,
        'TotalProfit': round(total_profit),
        'GrossProfit': round(gross_profit),
        'GrossLoss': round(gross_loss),
        'MedianProfit': round(median_profit if median_profit else 0),
        'MedianLoss': round(median_loss if median_loss else 0),
        'MeanProfit': round(mean_profit if mean_profit else 0),
        'MeanLoss': round(mean_loss if mean_loss else 0),
        'MaxProfit': round(max_profit),
        'MaxLoss': round(max_loss),
        'ProfitFactor': str(profit_factor),
        'ProfitRatio': str(ratio1)
    }

    if 'KRun' in tb.columns:
        profits.update({
            'KRunProfit': round(df_profit.KRun.mean(), 1) if has_profits else 0,
            'KRunLoss': round(df_loss.KRun.mean(), 1) if has_loss else 0
        })
    else:
        profits.update({
            'KRunProfit': None,
            'KRunLoss': None
        })

    return profits


def computeReturn(df, target1, target2):
    if df.shape[0] and target1 in df.columns and target2 in df.columns:
        start = df[target1].values[0]
        end = df[target2].values[-1]
        return 100*round(end/start - 1, 2)
    return 0


def computeWinLoss(df: pd.DataFrame):
    '''Count wins and losses'''
    win_loss = (df.profit > 0).value_counts().to_dict()
    if True not in win_loss:
        win_loss[True] = 0

    if False not in win_loss:
        win_loss[False] = 0

    return win_loss


def getMDD(df: pd.DataFrame, capital: float = None):
    '''
    ## Calculate MDD (與回測平台相同的權益 MDD 規則)
    權益＝資金＋累計已實現損益；高點取之前權益的最高值 (不低於資金)，回撤＝權益－高點，
    比例以資金為分母 (固定口數不複利，不再用 pct_change 連乘)。
    實單／舊版報表沒有 K 棒可計價持倉中的部位，所以只含已實現損益 (平倉時才反映)。
    capital 未提供時由 balance 欄位反推 (balance＝資金＋累計損益)。
    '''
    default_result = {
        'MDD': 0,
        'Start': '',
        'End': '',
        'Days': 0,
        'TotalLoss': 0
    }

    if not df.shape[0] or 'profit' not in df or 'CloseTime' not in df:
        return default_result

    tb = pd.DataFrame({'time': pd.to_datetime(df['CloseTime']), 'profit': pd.to_numeric(df['profit'], errors='coerce')})
    tb = tb.dropna().sort_values('time', kind='stable').reset_index(drop=True)
    if tb.empty:
        return default_result
    if capital is None:
        balance = pd.to_numeric(df['balance'], errors='coerce') if 'balance' in df else None
        first = df.index[0]
        capital = float(balance.loc[first] - df['profit'].loc[first]) if balance is not None and pd.notna(balance.loc[first]) else 0.
    capital = float(capital or 0.)

    equity = capital + tb.profit.cumsum()
    peak = equity.cummax().clip(lower=capital)
    drawdown = equity - peak
    if drawdown.min() >= 0:
        return default_result
    trough = int(drawdown.idxmin())
    reached = np.flatnonzero(equity.to_numpy()[:trough+1] >= peak.iloc[trough])
    start = tb.time.iloc[reached[-1]] if len(reached) else (
        pd.to_datetime(df['OpenTime']).min() if 'OpenTime' in df else tb.time.iloc[0])
    end = tb.time.iloc[trough]
    return {
        'MDD': float(drawdown.iloc[trough]/capital) if capital > 0 else 0,
        'Start': start,
        'End': end,
        'Days': end - start,
        'TotalLoss': float(drawdown.iloc[trough])
    }

    tb = df[['CloseTime', 'balance']].copy()
    tb.set_index(pd.to_datetime(tb['CloseTime']), inplace=True)
    tb.drop('CloseTime', axis=1, inplace=True)
    tb.balance = tb.balance.replace(0, float_info.epsilon)

    dr = tb.pct_change(1)
    r = dr.add(1).cumprod()
    dd = r.div(r.cummax()).sub(1)

    if dd.shape[0] > 1:
        mdd = dd.min()
        end = dd.idxmin()
        start = r.loc[:end.iloc[0]].idxmax()
        days = end - start
        loss = df[
            (df.CloseTime >= start.iloc[0]) &
            (df.CloseTime <= end.iloc[0])
        ].profit.sum()
        return {
            'MDD': mdd.iloc[0],
            'Start': start.iloc[0],
            'End': end.iloc[0],
            'Days': days.iloc[0],
            'TotalLoss': loss
        }
    return default_result
