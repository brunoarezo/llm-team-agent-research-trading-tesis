import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (48, 192, "int"),
    "mult_rango": (1.3, 3.0, "float"),
    "frac_absorcion": (0.4, 0.85, "float"),
    "mult_vol": (0.8, 2.5, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, atr_periodo, mult_rango, frac_absorcion, mult_vol, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rango = (high - low) / close
    atr_rel = rango.rolling(atr_periodo, min_periods=atr_periodo).mean()
    vol_media = volume.rolling(atr_periodo, min_periods=atr_periodo).mean()

    rango_barra = (high - low).replace(0, np.nan)
    pos_cierre = (close - low) / rango_barra

    bajista = (close < open_).astype(float)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr_rel"] = atr_rel
    out["vol_media"] = vol_media
    out["pos_cierre"] = pos_cierre
    out["bajista"] = bajista
    out["umbral_rango"] = mult_rango * atr_rel
    out["umbral_vol"] = mult_vol * vol_media
    return out


def generate_signals(df, atr_periodo, mult_rango, frac_absorcion, mult_vol, hold_max):
    ind = indicators(df, atr_periodo, mult_rango, frac_absorcion, mult_vol, hold_max)

    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    cond_rango = ind["rango"] >= ind["umbral_rango"]
    cond_bajista = ind["bajista"] > 0
    cond_absorcion = ind["pos_cierre"] >= frac_absorcion
    cond_volumen = volume >= ind["umbral_vol"]

    entries = (cond_rango & cond_bajista & cond_absorcion & cond_volumen).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    high_vals = high.values
    close_vals = close.values

    for i in entry_idx:
        entry_high = high_vals[i]
        limite = min(i + hold_max, n - 1)
        salida_idx = limite
        for j in range(i + 1, limite + 1):
            if close_vals[j] > entry_high:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True

    return entries, exits