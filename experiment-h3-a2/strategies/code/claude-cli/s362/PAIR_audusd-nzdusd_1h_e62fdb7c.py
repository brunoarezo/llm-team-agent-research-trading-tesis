import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (20, 200, "int"),       # ventana para la media/desviacion del spread (log-ratio)
    "z_entry": (1.0, 3.0, "float"),  # umbral de cruce para entrar
    "z_exit": (0.0, 1.0, "float"),   # umbral de cruce para salir por reversion
    "z_stop": (2.5, 6.0, "float"),   # umbral de cruce para salir por stop (ensanchamiento)
    "band_max": (0.005, 0.08, "float"),  # techo de dispersion larga del spread para operar (regimen de rango)
}


def indicators(df_a, df_b, z_len, z_entry, z_exit, z_stop, band_max):
    idx = df_a.index.intersection(df_b.index)
    a_close = df_a.loc[idx, "close"]
    b_close = df_b.loc[idx, "close"]

    s = np.log(a_close) - np.log(b_close)

    mean = s.rolling(window=z_len, min_periods=z_len).mean()
    std = s.rolling(window=z_len, min_periods=z_len).std()
    z = (s - mean) / std

    anchor_len = max(int(z_len) * 4, 60)
    anchor_std = s.rolling(window=anchor_len, min_periods=anchor_len).std()
    regime_ok = (anchor_std < band_max).astype(float)

    out = pd.DataFrame(
        {
            "s": s,
            "mean": mean,
            "std": std,
            "z": z,
            "anchor_std": anchor_std,
            "regime_ok": regime_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_len, z_entry, z_exit, z_stop, band_max):
    ind = indicators(df_a, df_b, z_len, z_entry, z_exit, z_stop, band_max)
    idx = ind.index
    z = ind["z"]
    regime_ok = ind["regime_ok"]

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    hold_max = max(int(z_len) * 5, 100)  # limite temporal de permanencia, derivado de z_len

    position = 0  # 0 = plano, 1 = largo spread (A caro->comprar, B vender... en realidad largo = comprar A/vender B), -1 = corto spread
    entry_i = None

    z_vals = z.to_numpy()
    regime_vals = regime_ok.to_numpy()
    n = len(idx)

    for i in range(1, n):
        z_i = z_vals[i]
        z_prev = z_vals[i - 1]
        reg_i = regime_vals[i]

        if np.isnan(z_i) or np.isnan(z_prev) or np.isnan(reg_i):
            continue

        if position == 0:
            if z_i < -z_entry and z_prev >= -z_entry and reg_i == 1.0:
                entries_long.iloc[i] = True
                position = 1
                entry_i = i
            elif z_i > z_entry and z_prev <= z_entry and reg_i == 1.0:
                entries_short.iloc[i] = True
                position = -1
                entry_i = i
        elif position == 1:
            bars_held = i - entry_i
            if abs(z_i) < z_exit or abs(z_i) > z_stop or bars_held >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                entry_i = None
        elif position == -1:
            bars_held = i - entry_i
            if abs(z_i) < z_exit or abs(z_i) > z_stop or bars_held >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                entry_i = None

    return entries_long, exits_long, entries_short, exits_short