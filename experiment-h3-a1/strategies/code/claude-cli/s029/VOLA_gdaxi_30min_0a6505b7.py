import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_slot": (10, 40, "int"),
    "k1_rango": (1.2, 3.0, "float"),
    "k2_tp_atr": (0.5, 3.0, "float"),
    "k3_sl_atr": (0.5, 3.0, "float"),
    "atr_periodo": (7, 21, "int"),
}


def _slot_time(index):
    return index.hour * 100 + index.minute


def _bar_range(df):
    return df["high"] - df["low"]


def _atr(df, atr_periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_periodo, min_periods=atr_periodo).mean()


def _slot_reference(series, slots, n_slot, agg):
    # Para cada barra, calcula un estadístico (media o mediana) de los valores
    # de esa misma serie en los últimos n_slot días que compartan el mismo
    # slot horario (hora:minuto). Solo usa historia estrictamente pasada.
    out = pd.Series(np.nan, index=series.index)
    groups = {}
    for i, (ts, slot, val) in enumerate(zip(series.index, slots, series.values)):
        hist = groups.get(slot)
        if hist is not None and len(hist) > 0:
            window = hist[-n_slot:]
            if agg == "mean":
                out.iloc[i] = sum(window) / len(window)
            elif agg == "median":
                out.iloc[i] = float(np.median(window))
        if slot not in groups:
            groups[slot] = []
        if not np.isnan(val):
            groups[slot].append(val)
    return out


def indicators(df, n_slot, k1_rango, k2_tp_atr, k3_sl_atr, atr_periodo):
    slots = _slot_time(df.index)

    bar_range = _bar_range(df)
    rango_medio_slot = _slot_reference(bar_range, slots, n_slot, "mean")

    volumen_mediano_slot = _slot_reference(df["volume"], slots, n_slot, "median")

    close_pos_en_rango = (df["close"] - df["low"]) / bar_range.replace(0, np.nan)

    atr = _atr(df, atr_periodo)

    us_open_slot = 1530
    close_eu_slot = 1730
    es_barra_apertura_us = pd.Series(slots == us_open_slot, index=df.index)
    es_barra_cierre_eu = pd.Series(slots == close_eu_slot, index=df.index)

    out = pd.DataFrame(
        {
            "bar_range": bar_range,
            "rango_medio_slot": rango_medio_slot,
            "ratio_rango": bar_range / rango_medio_slot.replace(0, np.nan),
            "volumen_mediano_slot": volumen_mediano_slot,
            "ratio_volumen": df["volume"] / volumen_mediano_slot.replace(0, np.nan),
            "close_pos_en_rango": close_pos_en_rango,
            "atr": atr,
            "es_barra_apertura_us": es_barra_apertura_us,
            "es_barra_cierre_eu": es_barra_cierre_eu,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_slot, k1_rango, k2_tp_atr, k3_sl_atr, atr_periodo):
    ind = indicators(df, n_slot, k1_rango, k2_tp_atr, k3_sl_atr, atr_periodo)

    condicion_rango = ind["ratio_rango"] > k1_rango
    condicion_cierre_bajo = ind["close_pos_en_rango"] < 0.33
    condicion_volumen = ind["ratio_volumen"] > 1.0

    entries = (
        ind["es_barra_apertura_us"]
        & condicion_rango
        & condicion_cierre_bajo
        & condicion_volumen
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_vals = ind["atr"].values
    entries_arr = entries.values
    cierre_eu_arr = ind["es_barra_cierre_eu"].values

    en_posicion = False
    precio_entrada = 0.0
    atr_entrada = 0.0

    for i in range(n):
        if not en_posicion and entries_arr[i]:
            en_posicion = True
            precio_entrada = close[i]
            atr_entrada = atr_vals[i] if not np.isnan(atr_vals[i]) else 0.0
            continue

        if en_posicion:
            salida = False

            if atr_entrada > 0:
                take_profit = precio_entrada + k2_tp_atr * atr_entrada
                stop_loss = precio_entrada - k3_sl_atr * atr_entrada
                if close[i] >= take_profit or close[i] <= stop_loss:
                    salida = True

            if cierre_eu_arr[i]:
                salida = True

            if salida:
                exits.iloc[i] = True
                en_posicion = False

    return entries, exits