import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "ret_n": (3, 20, "int"),
    "hold_bars": (2, 12, "int"),
    "dia_entrada_code": (0, 6, "int"),
    "dos_dias": (0, 1, "int"),
}


def _dias_desde_codigo(dia_entrada_code, dos_dias):
    dia_entrada_code = int(round(dia_entrada_code)) % 7
    dias = {dia_entrada_code}
    if dos_dias >= 0.5:
        dias.add((dia_entrada_code + 3) % 7)
    return dias


def indicators(df, ma_n, ret_n, hold_bars, dia_entrada_code, dos_dias):
    close = df["close"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    ret_acum = close.pct_change(periods=ret_n)

    dias = _dias_desde_codigo(dia_entrada_code, dos_dias)
    dow = pd.Series(df.index.dayofweek, index=df.index)
    es_dia_objetivo = dow.isin(dias)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ret_acum"] = ret_acum
    out["close_sobre_ma"] = close - ma
    out["dow"] = dow
    out["es_dia_objetivo"] = es_dia_objetivo.astype(float)

    return out


def generate_signals(df, ma_n, ret_n, hold_bars, dia_entrada_code, dos_dias):
    close = df["close"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    ret_acum = close.pct_change(periods=ret_n)

    dias = _dias_desde_codigo(dia_entrada_code, dos_dias)
    dow = pd.Series(df.index.dayofweek, index=df.index)
    es_dia_objetivo = dow.isin(dias)

    close_prev = close.shift(1)
    ma_prev = ma.shift(1)
    ret_prev = ret_acum.shift(1)

    condicion_tendencia = close_prev > ma_prev
    condicion_retroceso = ret_prev < 0

    entries = es_dia_objetivo & condicion_tendencia & condicion_retroceso
    entries = entries.fillna(False)

    hold_bars_int = int(round(hold_bars))
    exits = entries.shift(hold_bars_int).fillna(False).astype(bool)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits