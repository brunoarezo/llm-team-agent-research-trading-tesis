import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_caida": (2, 6, "int"),
    "umbral_ret": (1.0, 6.0, "float"),
    "mult_tics": (1.2, 4.0, "float"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, barras_caida, umbral_ret, mult_tics, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret_tramo = close.pct_change(periods=barras_caida) * 100.0

    vol_mediana = volume.rolling(window=96, min_periods=96).median().shift(1)
    vol_ratio = volume / vol_mediana

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["ret_tramo"] = ret_tramo
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = vol_ratio
    out["pos_en_rango"] = pos_en_rango
    out["precio_inicio_tramo"] = close.shift(barras_caida)
    return out


def generate_signals(df, barras_caida, umbral_ret, mult_tics, hold_bars):
    ind = indicators(df, barras_caida, umbral_ret, mult_tics, hold_bars)
    close = df["close"]

    cond_caida = ind["ret_tramo"] < -umbral_ret
    cond_tics = ind["vol_ratio"] > mult_tics
    cond_tercio_inferior = ind["pos_en_rango"] <= (1.0 / 3.0)

    entries = (cond_caida & cond_tics & cond_tercio_inferior).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    precio_recuperacion = close.shift(barras_caida)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    recup_vals = precio_recuperacion.to_numpy()

    for i in entry_idx:
        nivel_recup = recup_vals[i]
        limite = min(i + hold_bars, n - 1)
        salida_idx = limite
        if not np.isnan(nivel_recup):
            for j in range(i + 1, limite + 1):
                if close_vals[j] >= nivel_recup:
                    salida_idx = j
                    break
        exits.iloc[salida_idx] = True

    return entries, exits