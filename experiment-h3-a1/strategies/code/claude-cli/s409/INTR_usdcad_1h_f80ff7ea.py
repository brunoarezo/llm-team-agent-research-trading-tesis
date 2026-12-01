import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ancla": (10, 19, "int"),
    "tramo_barras": (2, 6, "int"),
    "desp_min": (0.3, 1.2, "float"),
    "sma_filtro": (50, 300, "int"),
    "hold_barras": (2, 8, "int"),
}


def indicators(df, hora_ancla, tramo_barras, desp_min, sma_filtro, hold_barras):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()
    atr_pct = atr / close

    ret1 = close.pct_change()
    tramo_ret = ret1.rolling(tramo_barras, min_periods=tramo_barras).sum()

    sma = close.rolling(sma_filtro, min_periods=sma_filtro).mean()

    vol_tramo_mean = volume.rolling(tramo_barras, min_periods=tramo_barras).mean()
    vol_ref_mean = volume.rolling(100, min_periods=100).mean().shift(tramo_barras)

    is_hora_ancla = (df.index.hour == hora_ancla)

    out = pd.DataFrame(index=df.index)
    out["atr_pct"] = atr_pct
    out["tramo_ret"] = tramo_ret
    out["sma"] = sma
    out["vol_tramo_mean"] = vol_tramo_mean
    out["vol_ref_mean"] = vol_ref_mean
    out["is_hora_ancla"] = is_hora_ancla
    out["close"] = close
    return out


def generate_signals(df, hora_ancla, tramo_barras, desp_min, sma_filtro, hold_barras):
    ind = indicators(df, hora_ancla, tramo_barras, desp_min, sma_filtro, hold_barras)
    close = df["close"]
    n = len(df)

    cond_hora = ind["is_hora_ancla"].fillna(False)
    cond_desplazamiento = ind["tramo_ret"] < (-desp_min * ind["atr_pct"])
    cond_no_ruptura = close > ind["sma"]
    cond_volumen = ind["vol_tramo_mean"] < (2.5 * ind["vol_ref_mean"])

    setup_valid = cond_hora & cond_desplazamiento & cond_no_ruptura & cond_volumen
    setup_valid = setup_valid.fillna(False)

    # La entrada ocurre en la barra siguiente al cierre de hora_ancla que cumple condiciones
    entry_trigger = setup_valid.shift(1).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Nivel de cierre anterior al inicio del tramo bajista (para condicion de salida b)
    # El tramo bajista abarca tramo_barras barras incluida la de hora_ancla (índice i).
    # El inicio del tramo es i - tramo_barras + 1, por lo que el cierre previo al inicio
    # es close en i - tramo_barras.
    nivel_recuperacion_ref = close.shift(tramo_barras + 1)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    nivel_recuperacion = np.nan
    stop_level = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)
    trigger_arr = entry_trigger.values
    close_arr = close.values
    atr_pct_arr = ind["atr_pct"].values
    nivel_ref_arr = nivel_recuperacion_ref.values

    for i in range(n):
        if not in_position:
            if trigger_arr[i]:
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
                entries_arr[i] = True
                nivel_recuperacion = nivel_ref_arr[i - 1] if i - 1 >= 0 else np.nan
                atr_pct_at_entry = atr_pct_arr[i - 1] if i - 1 >= 0 else np.nan
                if np.isnan(atr_pct_at_entry):
                    atr_pct_at_entry = 0.0
                stop_level = entry_price * (1 - desp_min * atr_pct_at_entry)
        else:
            bars_held = i - entry_idx
            cond_horizonte = bars_held >= hold_barras
            cond_recuperacion = (
                not np.isnan(nivel_recuperacion) and close_arr[i] >= nivel_recuperacion
            )
            cond_stop = close_arr[i] <= stop_level

            if cond_horizonte or cond_recuperacion or cond_stop:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                nivel_recuperacion = np.nan
                stop_level = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits