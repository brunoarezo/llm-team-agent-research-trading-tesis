import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (0.5, 3.0, "float"),
    "ventana_atr": (5, 30, "int"),
    "umbral_tics": (0.3, 1.0, "float"),
    "ventana_tics": (10, 60, "int"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, umbral_caida, ventana_atr, umbral_tics, ventana_tics, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=ventana_atr, min_periods=ventana_atr).mean()

    ret = close.pct_change()

    vol_media = volume.rolling(window=ventana_tics, min_periods=ventana_tics).mean()
    vol_ratio = volume / vol_media

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret"] = ret
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["pos_en_rango"] = pos_en_rango
    return out


def generate_signals(df, umbral_caida, ventana_atr, umbral_tics, ventana_tics, hold_max):
    close = df["close"]
    ind = indicators(df, umbral_caida, ventana_atr, umbral_tics, ventana_tics, hold_max)

    atr = ind["atr"]
    ret = ind["ret"]
    vol_ratio = ind["vol_ratio"]
    pos_en_rango = ind["pos_en_rango"]

    atr_pct = atr / close.shift(1)

    caida_fuerte = ret < (-umbral_caida * atr_pct)
    tics_bajos = vol_ratio < umbral_tics
    capitulacion = pos_en_rango < (1.0 / 3.0)

    condicion = caida_fuerte & tics_bajos & capitulacion
    condicion = condicion.fillna(False)

    entries = condicion.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_prev_a_caida = close.shift(1)

    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = close.to_numpy()
    nivel_objetivo_vals = close_prev_a_caida.to_numpy()

    for i in entry_idx:
        nivel_objetivo = nivel_objetivo_vals[i]
        limite = min(i + hold_max, n - 1)
        salida_idx = limite
        if not np.isnan(nivel_objetivo):
            for j in range(i + 1, limite + 1):
                if close_vals[j] >= nivel_objetivo:
                    salida_idx = j
                    break
        exits.iloc[salida_idx] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits