import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_len": (4, 24, "int"),
    "caida_pct": (1.0, 8.0, "float"),
    "tercio_umbral": (0.15, 0.5, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, ret_len, caida_pct, tercio_umbral, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_ventana = close / close.shift(ret_len) - 1.0

    rango = (high - low).replace(0.0, np.nan)
    pos_en_rango = (close - low) / rango
    pos_en_rango = pos_en_rango.fillna(1.0)

    dow = df.index.dayofweek
    es_finde = pd.Series((dow == 5) | (dow == 6), index=df.index)

    max_prev = high.shift(1).rolling(window=ret_len, min_periods=ret_len).max()

    out = pd.DataFrame(index=df.index)
    out["ret_ventana"] = ret_ventana
    out["pos_en_rango"] = pos_en_rango
    out["es_finde"] = es_finde.astype(float)
    out["max_prev_ret_len"] = max_prev
    return out


def generate_signals(df, ret_len, caida_pct, tercio_umbral, hold_max):
    ind = indicators(df, ret_len, caida_pct, tercio_umbral, hold_max)

    cond_finde = ind["es_finde"].astype(bool)
    cond_caida = ind["ret_ventana"] < (-caida_pct / 100.0)
    cond_tercio_inferior = ind["pos_en_rango"] < tercio_umbral

    entries = (cond_finde & cond_caida & cond_tercio_inferior).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    max_prev = ind["max_prev_ret_len"]

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    max_prev_vals = max_prev.to_numpy()

    ocupado_hasta = -1
    for i in entry_idx:
        if i <= ocupado_hasta:
            continue
        objetivo = max_prev_vals[i]
        limite = min(i + hold_max, n - 1)
        salida_idx = limite
        for j in range(i + 1, limite + 1):
            if not np.isnan(objetivo) and close_vals[j] > objetivo:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True
        ocupado_hasta = salida_idx

    return entries, exits