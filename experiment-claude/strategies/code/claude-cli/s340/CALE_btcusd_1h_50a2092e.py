import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (22, 26, "int"),      # hora UTC del tramo 22:00-02:00 (24,25 => 00:00,01:00)
    "lookback_bars": (2, 12, "int"),
    "hold_bars": (1, 8, "int"),
    "take_atr": (0.5, 4.0, "float"),
    "atr_period": (10, 40, "int"),
}


def _hora_utc(index):
    return index.hour


def indicators(df, hora_entrada, lookback_bars, hold_bars, take_atr, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hora_norm = hora_entrada % 24

    hora_actual = pd.Series(_hora_utc(df.index), index=df.index)
    es_hora_entrada = (hora_actual == hora_norm)

    ret_lookback = close.pct_change(lookback_bars)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["hora_utc"] = hora_actual
    out["es_hora_entrada"] = es_hora_entrada.astype(float)
    out["ret_lookback"] = ret_lookback
    out["atr"] = atr
    return out


def generate_signals(df, hora_entrada, lookback_bars, hold_bars, take_atr, atr_period):
    close = df["close"]
    ind = indicators(df, hora_entrada, lookback_bars, hold_bars, take_atr, atr_period)

    condicion_entrada = (
        (ind["es_hora_entrada"] > 0.5)
        & (ind["ret_lookback"] < 0.0)
        & ind["ret_lookback"].notna()
        & ind["atr"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = ind["atr"].values
    cond_vals = condicion_entrada.values

    en_posicion = False
    barra_entrada = -1
    precio_entrada = 0.0
    atr_entrada = 0.0

    for i in range(n):
        if not en_posicion:
            if cond_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barra_entrada = i
                precio_entrada = close_vals[i]
                atr_entrada = atr_vals[i]
        else:
            barras_transcurridas = i - barra_entrada
            ret_acumulado = (close_vals[i] - precio_entrada) / precio_entrada if precio_entrada != 0 else 0.0

            objetivo_alcanzado = False
            if atr_entrada is not None and not math.isnan(atr_entrada) and precio_entrada != 0:
                umbral_ret = take_atr * (atr_entrada / precio_entrada)
                objetivo_alcanzado = ret_acumulado >= umbral_ret

            tiempo_cumplido = barras_transcurridas >= hold_bars

            if objetivo_alcanzado or tiempo_cumplido:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1

    return entries, exits