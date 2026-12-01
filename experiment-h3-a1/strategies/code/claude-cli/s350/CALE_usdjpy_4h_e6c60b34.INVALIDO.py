import pandas as pd
import numpy as np

PARAM_SPACE = {
    "week_thr": (0.005, 0.03, "float"),   # umbral de caida semanal (en valor absoluto)
    "trend_ma": (0, 50, "int"),           # periodo SMA de tendencia; 0 = sin filtro
    "hold_bars": (2, 15, "int"),          # barras maximas en posicion
    "stop_atr": (0.5, 4.0, "float"),      # multiplo de ATR para el stop
    "atr_period": (7, 28, "int"),         # periodo del ATR
}


def _weekly_prev_return(close):
    # Retorno de la semana natural ya cerrada (viernes a viernes), alineado
    # a cada barra sin usar datos futuros: el valor de una semana solo queda
    # disponible a partir de que esa semana termina (su propio cierre de
    # viernes), y se propaga hacia adelante con ffill.
    weekly_close = close.resample("W-FRI").last()
    weekly_ret = weekly_close.pct_change()
    return weekly_ret.reindex(close.index, method="ffill")


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, week_thr, trend_ma, hold_bars, stop_atr, atr_period):
    close = df["close"]

    prev_week_ret = _weekly_prev_return(close)

    if trend_ma > 0:
        sma = close.rolling(trend_ma, min_periods=trend_ma).mean()
    else:
        sma = pd.Series(np.nan, index=df.index)

    atr = _atr(df, atr_period)

    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(
        {
            "prev_week_ret": prev_week_ret,
            "sma": sma,
            "atr": atr,
            "dayofweek": dow,
        },
        index=df.index,
    )
    return out


def generate_signals(df, week_thr, trend_ma, hold_bars, stop_atr, atr_period):
    close = df["close"]
    ind = indicators(df, week_thr, trend_ma, hold_bars, stop_atr, atr_period)

    prev_week_ret = ind["prev_week_ret"]
    atr = ind["atr"]
    dow = ind["dayofweek"]

    is_mon_tue = (dow == 0) | (dow == 1)
    weak_prev_week = prev_week_ret < -week_thr

    if trend_ma > 0:
        trend_ok = close > ind["sma"]
    else:
        trend_ok = pd.Series(True, index=df.index)

    raw_entry = is_mon_tue & weak_prev_week & trend_ok
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()
    dow_vals = dow.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    entry_price = np.nan
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            price = close_vals[i]
            stop_level = entry_price - stop_atr * atr_vals[i] if not np.isnan(atr_vals[i]) else np.nan
            hit_stop = (not np.isnan(stop_level)) and (price <= stop_level)
            hit_time = bars_in_pos >= hold_bars
            hit_thursday = dow_vals[i] == 3

            if hit_stop or hit_time or hit_thursday:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_pos = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits