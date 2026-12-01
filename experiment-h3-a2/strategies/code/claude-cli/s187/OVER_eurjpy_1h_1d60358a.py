import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre_tokio": (5, 8, "int"),
    "hora_reapertura": (22, 26, "int"),
    "ma_n": (30, 150, "int"),
    "ret_n": (5, 40, "int"),
}


def indicators(df, hora_cierre_tokio, hora_reapertura, ma_n, ret_n):
    hora_reap = hora_reapertura % 24

    close = df["close"]
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    ret = close.pct_change(periods=ret_n)

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["ret_n"] = ret
    out["hora"] = hora
    out["es_hora_cierre_tokio"] = (hora == hora_cierre_tokio).astype(int)
    out["es_hora_reapertura"] = (hora == hora_reap).astype(int)
    out["encima_sma"] = (close > sma).astype(int)
    out["ret_positivo"] = (ret > 0).astype(int)
    return out


def generate_signals(df, hora_cierre_tokio, hora_reapertura, ma_n, ret_n):
    hora_reap = hora_reapertura % 24

    close = df["close"]
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    ret = close.pct_change(periods=ret_n)

    hora = pd.Series(df.index.hour, index=df.index)

    es_cierre_tokio = hora == hora_cierre_tokio
    es_reapertura = hora == hora_reap

    tendencia_ok = (close > sma) & (ret > 0)

    entries = es_cierre_tokio & tendencia_ok
    exits = es_reapertura

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits