import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_rango": (1.5, 5.0, "float"),
    "rec_min": (0.15, 0.6, "float"),
    "n_atr": (10, 120, "int"),
    "umbral_caida": (0.003, 0.03, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, k_rango, rec_min, n_atr, umbral_caida, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low
    # ATR calculado solo con barras cerradas previas (excluye la barra actual)
    atr_prev = rango.rolling(n_atr).mean().shift(1)

    n_ret = max(int(round(hold_bars)), 1)
    ret = close / close.shift(n_ret) - 1.0

    rec_wick = (close - low) / rango.replace(0, np.nan)

    rango_rel_atr = rango / atr_prev.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr_prev"] = atr_prev
    out["rango_rel_atr"] = rango_rel_atr
    out["rec_wick"] = rec_wick
    out["ret_n"] = ret
    out["cuerpo_bajista"] = (close < open_).astype(float)
    return out


def generate_signals(df, k_rango, rec_min, n_atr, umbral_caida, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low
    atr_prev = rango.rolling(int(n_atr)).mean().shift(1)

    n_ret = max(int(round(hold_bars)), 1)
    ret = close / close.shift(n_ret) - 1.0

    rec_wick = (close - low) / rango.replace(0, np.nan)

    cond_rango = rango > (k_rango * atr_prev)
    cond_bajista = close < open_
    cond_recuperacion = rec_wick > rec_min
    cond_caida = ret < -umbral_caida

    señal_barra = cond_rango & cond_bajista & cond_recuperacion & cond_caida
    señal_barra = señal_barra.fillna(False)

    # Entrada en la apertura de la barra siguiente a la señal (barra t cerrada -> entra en t+1)
    entries = señal_barra.shift(1).fillna(False)

    # Guardamos el open de la barra de señal para la condición de salida (2)
    open_senal = open_.where(señal_barra)
    open_senal_activo = open_senal.shift(1).ffill()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    open_vals = open_.to_numpy()
    hb = max(int(round(hold_bars)), 1)

    for i in entry_idx:
        ref_open = open_senal_activo.iloc[i]
        if pd.isna(ref_open):
            continue
        limite = min(i + hb, n - 1)
        exit_j = limite  # por tiempo, por defecto
        for j in range(i, limite + 1):
            if close_vals[j] > ref_open:
                exit_j = j
                break
        exits.iloc[exit_j] = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits