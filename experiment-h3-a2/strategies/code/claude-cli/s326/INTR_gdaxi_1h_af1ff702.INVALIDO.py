import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "barras_cierre": (1, 6, "int"),
    "max_caida_atr": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "ma_largo": (50, 300, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}

# Cota inferior fija (no libre) del rango de caída de jornada, en múltiplos
# del ATR diario implícito. Ancla el "hay venta pero no ruptura de régimen".
_MIN_CAIDA_ATR = 0.3


def _dias(df):
    # Día de negociación: agrupamos por fecha de calendario. No es un
    # estadístico de precio, es la estructura horaria conocida del mercado.
    return pd.Series(df.index.date, index=df.index)


def _bloques_dia(df):
    dias = _dias(df)
    grp = df.groupby(dias)
    day_open = grp["open"].transform("first")
    day_size = grp["close"].transform("size")
    day_pos = grp.cumcount()
    bars_from_end = (day_size - day_pos - 1).astype(int)
    return dias, day_open, bars_from_end


def _atr_diario_prev(df, dias, atr_n):
    # ATR diario "implícito" construido a partir de las barras horarias,
    # pero usado con un día de retraso: para cualquier barra del día D solo
    # se emplea el ATR calculado con información de días ANTERIORES a D
    # (shift(1) sobre la serie diaria), nunca del día en curso.
    daily = df.groupby(dias).agg(open=("open", "first"),
                                  high=("high", "max"),
                                  low=("low", "min"),
                                  close=("close", "last"))
    prev_close = daily["close"].shift(1)
    tr = pd.concat([
        daily["high"] - daily["low"],
        (daily["high"] - prev_close).abs(),
        (daily["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_daily_prev = atr_daily.shift(1)
    # mapeo causal: a cada barra intradía del día D le corresponde el ATR
    # calculado únicamente con días completos hasta D-1.
    atr_por_barra = atr_daily_prev.reindex(dias.values)
    atr_por_barra.index = df.index
    return atr_por_barra


def _atr_1h(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, barras_cierre, max_caida_atr, atr_n, ma_largo, stop_atr):
    dias, day_open, bars_from_end = _bloques_dia(df)

    ret_dia = df["close"] / day_open - 1.0

    atr_dia_prev = _atr_diario_prev(df, dias, atr_n)
    atr_frac = atr_dia_prev / day_open

    ma_larga = df["close"].rolling(ma_largo, min_periods=ma_largo).mean()

    atr_1h = _atr_1h(df, atr_n)

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["bars_from_end"] = bars_from_end
    out["ret_dia"] = ret_dia
    out["atr_dia_prev"] = atr_dia_prev
    out["atr_frac"] = atr_frac
    out["ma_larga"] = ma_larga
    out["atr_1h"] = atr_1h
    out["caida_min_atr"] = _MIN_CAIDA_ATR
    out["caida_max_atr"] = max_caida_atr
    out["stop_atr"] = stop_atr
    out["barras_cierre"] = barras_cierre
    return out


def generate_signals(df, barras_cierre, max_caida_atr, atr_n, ma_largo, stop_atr):
    dias, day_open, bars_from_end = _bloques_dia(df)

    ret_dia = df["close"] / day_open - 1.0

    atr_dia_prev = _atr_diario_prev(df, dias, atr_n)
    atr_frac = atr_dia_prev / day_open

    ma_larga = df["close"].rolling(ma_largo, min_periods=ma_largo).mean()

    atr_1h = _atr_1h(df, atr_n)

    # (a) tramo terminal de la sesión: últimas `barras_cierre` barras del día
    cond_tramo = bars_from_end < barras_cierre

    # (b) jornada de retroceso, controlada: caída entre 0.3 y max_caida_atr
    # veces el ATR diario implícito (calculado solo con días previos).
    caida_abs = -ret_dia
    cond_caida = (
        (ret_dia < 0)
        & atr_frac.notna()
        & (caida_abs >= _MIN_CAIDA_ATR * atr_frac)
        & (caida_abs <= max_caida_atr * atr_frac)
    )

    # (c) filtro de régimen estructural: no comprar debilidad en tendencia
    # bajista de fondo.
    cond_regimen = df["close"] > ma_larga

    entries = (cond_tramo & cond_caida & cond_regimen).fillna(False)

    # Salidas:
    # (a) cierre de la última barra del día de negociación (no se mantiene
    #     overnight: la prima de cierre se cobra y se libera en la propia
    #     sesión).
    exit_fin_dia = bars_from_end == 0

    # (b) el precio recupera el nivel de apertura del día: el desequilibrio
    #     ya se deshizo.
    exit_recupera = df["close"] >= day_open

    # (c) stop de volatilidad: caída de un cierre a otro que excede
    #     stop_atr veces el ATR(atr_n) de 1h.
    caida_barra = df["close"].shift(1) - df["close"]
    exit_stop = (atr_1h.notna()) & (caida_barra > stop_atr * atr_1h)

    exits = (exit_fin_dia | exit_recupera | exit_stop).fillna(False)

    return entries, exits