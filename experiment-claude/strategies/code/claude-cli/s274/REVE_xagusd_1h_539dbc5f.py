import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_desp": (2, 10, "int"),
    "k_desp": (1.0, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
    "k_obj": (0.3, 2.0, "float"),
}


def indicators(df, n_atr, n_desp, k_desp, hold_bars, k_obj):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    desp = (close - close.shift(n_desp)) / atr

    rango_barra = (high - low)
    frac_cierre_pos = (close - low) / rango_barra.replace(0, np.nan)

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["desp"] = desp
    out["frac_cierre_pos"] = frac_cierre_pos
    out["hora"] = hora
    return out


def generate_signals(df, n_atr, n_desp, k_desp, hold_bars, k_obj):
    close = df["close"]
    frac_cierre = 0.5
    h_ini = 21
    h_fin = 6

    ind = indicators(df, n_atr, n_desp, k_desp, hold_bars, k_obj)
    desp = ind["desp"]
    frac_cierre_pos = ind["frac_cierre_pos"]
    hora = ind["hora"]
    atr = ind["atr"]

    if h_ini <= h_fin:
        en_franja = (hora >= h_ini) & (hora <= h_fin)
    else:
        en_franja = (hora >= h_ini) | (hora <= h_fin)

    cond_desplazamiento = desp < -k_desp
    cond_absorcion = frac_cierre_pos > frac_cierre

    entries = (
        cond_desplazamiento
        & en_franja
        & cond_absorcion
        & atr.notna()
        & desp.notna()
        & frac_cierre_pos.notna()
    ).fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        entry_atr = atr_vals[i]
        if not np.isfinite(entry_atr):
            continue
        objetivo = entry_price + k_obj * entry_atr
        limite = min(i + hold_bars, n - 1)

        salida_idx = limite
        for j in range(i + 1, limite + 1):
            if close_vals[j] >= objetivo:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True

    return entries, exits