import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (20, 150, "int"),
    "vol_n": (5, 30, "int"),
    "vol_lb": (30, 200, "int"),
    "ret_umbral": (0.01, 0.10, "float"),
    "vol_mult": (1.1, 2.5, "float"),
}


def indicators(df, ma_n, vol_n, vol_lb, ret_umbral, vol_mult):
    close = df["close"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    returns = close.pct_change()
    realized_vol = returns.rolling(vol_n, min_periods=vol_n).std()
    vol_median = realized_vol.rolling(vol_lb, min_periods=vol_lb).median()

    ret_window = close.pct_change(periods=ma_n if False else None) if False else None
    # retorno acumulado de las últimas ret_n barras: usamos vol_n como ventana
    # de referencia para el retroceso ordenado (reutiliza vol_n, no añade parámetro)
    ret_recent = close.pct_change(periods=vol_n)

    vol_exp_threshold = vol_median * vol_mult

    out = pd.DataFrame(
        {
            "close": close,
            "ma": ma,
            "realized_vol": realized_vol,
            "vol_median": vol_median,
            "vol_exp_threshold": vol_exp_threshold,
            "ret_recent": ret_recent,
            "ret_umbral_neg": pd.Series(-ret_umbral, index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, vol_n, vol_lb, ret_umbral, vol_mult):
    ind = indicators(df, ma_n, vol_n, vol_lb, ret_umbral, vol_mult)

    close = ind["close"]
    ma = ind["ma"]
    realized_vol = ind["realized_vol"]
    vol_median = ind["vol_median"]
    ret_recent = ind["ret_recent"]

    valid = ma.notna() & realized_vol.notna() & vol_median.notna() & ret_recent.notna()

    cond_trend = close > ma
    cond_vol_low = realized_vol < vol_median
    cond_no_crash = ret_recent > -ret_umbral

    entries = valid & cond_trend & cond_vol_low & cond_no_crash

    cond_vol_expand = realized_vol > (vol_median * vol_mult)
    cond_trend_break = close < ma

    exits = valid & (cond_vol_expand | cond_trend_break)
    exits = exits.fillna(False)
    entries = entries.fillna(False)

    return entries, exits