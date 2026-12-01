import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (18, 23, "int"),
    "hora_salida": (10, 15, "int"),
    "n_ancla": (10, 100, "int"),
    "n_vol": (5, 50, "int"),
    "pct_vol": (0.50, 0.95, "float"),
}

_VOL_WINDOW = 500
_HOLD_MAX_BARS = 30


def indicators(df, hora_cierre, hora_salida, n_ancla, n_vol, pct_vol):
    close = df["close"]

    ma_ancla = close.rolling(n_ancla, min_periods=n_ancla).mean()
    ret = close.pct_change()
    vol_std = ret.rolling(n_vol, min_periods=n_vol).std()
    min_p = max(n_vol * 2, 30)
    vol_threshold = vol_std.rolling(_VOL_WINDOW, min_periods=min_p).quantile(pct_vol)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma_ancla"] = ma_ancla
    out["close_menos_ma"] = close - ma_ancla
    out["ret"] = ret
    out["vol_std"] = vol_std
    out["vol_threshold"] = vol_threshold
    out["hour"] = hour
    return out


def generate_signals(df, hora_cierre, hora_salida, n_ancla, n_vol, pct_vol):
    ind = indicators(df, hora_cierre, hora_salida, n_ancla, n_vol, pct_vol)
    close = df["close"]
    hour = ind["hour"]

    tendencia_alcista = close > ind["ma_ancla"]
    vol_ok = ind["vol_std"] < ind["vol_threshold"]

    es_hora_cierre = hour == hora_cierre
    es_hora_salida = hour == hora_salida

    entries = (es_hora_cierre & tendencia_alcista & vol_ok).fillna(False)

    entry_group = entries.cumsum()
    bars_since_entry = entries.groupby(entry_group).cumcount()

    en_posicion_posible = entry_group > 0
    salida_por_hold = en_posicion_posible & (bars_since_entry >= _HOLD_MAX_BARS)

    exits = ((es_hora_salida | salida_por_hold) & en_posicion_posible).fillna(False)

    return entries, exits