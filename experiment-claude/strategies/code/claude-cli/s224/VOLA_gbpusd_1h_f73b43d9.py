import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),        # ventana para las medias de volumen y rango verdadero
    "k_vol": (1.2, 4.0, "float"),    # veces la media de volumen que dispara "actividad"
    "k_rango": (0.6, 2.5, "float"),  # veces el rango verdadero medio que NO debe superarse
    "frac_baja": (0.15, 0.45, "float"),  # fracción superior del rango que define "tercio inferior"
    "hold_max": (3, 30, "int"),      # barras máximas en posición
}


def _componentes(df, vol_n):
    """Series continuas base: rango, rango verdadero, medias desplazadas y posición del cierre."""
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    rango_barra = high - low
    tr = pd.concat(
        [
            rango_barra,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Medias calculadas SOLO con barras anteriores a la actual (shift(1)) para no mirar al futuro.
    avg_vol = volume.rolling(vol_n, min_periods=vol_n).mean().shift(1)
    avg_tr = tr.rolling(vol_n, min_periods=vol_n).mean().shift(1)

    vol_ratio = volume / avg_vol
    rango_ratio = tr / avg_tr

    rango_barra_safe = rango_barra.replace(0, np.nan)
    close_pos = (close - low) / rango_barra_safe  # 0 = cierre en el mínimo, 1 = cierre en el máximo

    return rango_barra, tr, vol_ratio, rango_ratio, close_pos


def indicators(df, vol_n, k_vol, k_rango, frac_baja, hold_max):
    rango_barra, tr, vol_ratio, rango_ratio, close_pos = _componentes(df, vol_n)

    out = pd.DataFrame(index=df.index)
    out["rango_barra"] = rango_barra
    out["rango_verdadero"] = tr
    out["vol_ratio"] = vol_ratio
    out["rango_ratio"] = rango_ratio
    out["close_pos"] = close_pos
    return out


def generate_signals(df, vol_n, k_vol, k_rango, frac_baja, hold_max):
    ind = indicators(df, vol_n, k_vol, k_rango, frac_baja, hold_max)

    # Condición de entrada en la barra ya cerrada:
    # (a) actividad de tics disparada frente a su propia media reciente
    # (b) el rango de esa barra NO se expande de forma proporcional (contención)
    # (c) el cierre quedó en el tercio (o fracción) inferior de su propio rango
    cond_entry = (
        (ind["vol_ratio"] > k_vol)
        & (ind["rango_ratio"] <= k_rango)
        & (ind["close_pos"] <= frac_baja)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    cond = cond_entry.values

    in_position = False
    entry_high = None
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if close[i] > entry_high or bars_since_entry >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_high = None
                bars_since_entry = 0
        else:
            if cond[i]:
                entries.iloc[i] = True
                in_position = True
                entry_high = high[i]
                bars_since_entry = 0

    return entries, exits