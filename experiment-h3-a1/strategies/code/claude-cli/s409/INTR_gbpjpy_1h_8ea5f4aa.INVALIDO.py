import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura_londres": (5, 11, "int"),
    "ventana_bars": (3, 12, "int"),
    "desp_atr": (0.5, 2.5, "float"),
    "vol_cap": (0.7, 1.5, "float"),
    "hold_max": (3, 14, "int"),
    "stop_atr": (1.0, 3.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, hora_apertura_londres, ventana_bars, desp_atr, vol_cap, hold_max, stop_atr):
    close = df["close"]
    tr = _true_range(df)

    atr24 = tr.rolling(24, min_periods=24).mean()
    tr_medio_120 = tr.rolling(120, min_periods=120).mean()

    es_apertura_londres = (df.index.hour == hora_apertura_londres)

    # retorno acumulado y rango medio de la ventana asiática inmediatamente anterior,
    # medidos EXCLUYENDO la barra actual (shift(1) sobre acumulados pasados)
    ret_ventana = close.diff(ventana_bars)
    tr_medio_ventana = tr.rolling(ventana_bars, min_periods=ventana_bars).mean()
    min_ventana = df["low"].rolling(ventana_bars, min_periods=ventana_bars).min()
    close_prev_ventana = close.shift(ventana_bars)

    desplazamiento_sigmas = -ret_ventana / atr24.replace(0, np.nan)
    ratio_rango = tr_medio_ventana / tr_medio_120.replace(0, np.nan)
    agotamiento = close - min_ventana

    out = pd.DataFrame(index=df.index)
    out["atr24"] = atr24
    out["ret_ventana"] = ret_ventana
    out["tr_medio_ventana"] = tr_medio_ventana
    out["tr_medio_120"] = tr_medio_120
    out["ratio_rango"] = ratio_rango
    out["desplazamiento_sigmas"] = desplazamiento_sigmas
    out["min_ventana"] = min_ventana
    out["agotamiento"] = agotamiento
    out["close_prev_ventana"] = close_prev_ventana
    out["es_apertura_londres"] = es_apertura_londres.astype(float)
    return out


def generate_signals(df, hora_apertura_londres, ventana_bars, desp_atr, vol_cap, hold_max, stop_atr):
    ind = indicators(df, hora_apertura_londres, ventana_bars, desp_atr, vol_cap, hold_max, stop_atr)
    close = df["close"]

    cond_apertura = df.index.hour == hora_apertura_londres
    cond_desplazamiento = (ind["ret_ventana"] < 0) & (ind["desplazamiento_sigmas"] > desp_atr)
    cond_sin_expansion = ind["ratio_rango"] <= vol_cap
    cond_agotamiento = ind["agotamiento"] > 0

    entries = (
        cond_apertura
        & cond_desplazamiento
        & cond_sin_expansion
        & cond_agotamiento
    ).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    atr_vals = ind["atr24"].to_numpy()
    target_vals = ind["close_prev_ventana"].to_numpy()

    for i in entry_idx:
        atr_i = atr_vals[i]
        if np.isnan(atr_i):
            continue
        entry_price = close_vals[i]
        target_price = target_vals[i]
        stop_price = entry_price - stop_atr * atr_i

        limite = min(i + hold_max, n - 1)
        salida_idx = limite  # por defecto, salida por tiempo máximo

        for j in range(i + 1, limite + 1):
            precio_j = close_vals[j]
            if not np.isnan(target_price) and precio_j >= target_price:
                salida_idx = j
                break
            if precio_j <= stop_price:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    return entries, exits