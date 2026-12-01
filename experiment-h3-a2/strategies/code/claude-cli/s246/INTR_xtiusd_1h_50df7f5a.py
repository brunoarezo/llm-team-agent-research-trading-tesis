import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_apertura_sesion": (6, 14, "int"),   # hora (según el índice de datos) de apertura de la sesión americana
    "hora_entrada": (15, 23, "int"),          # hora de evaluación/entrada, tramo previo al cierre del pit
    "k_disp": (0.3, 3.0, "float"),            # múltiplo de ATR exigido al desplazamiento acumulado
    "n_atr": (5, 30, "int"),                  # ventana del ATR
    "hold_bars": (1, 8, "int"),               # barras máximas en la posición
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hora_apertura_sesion, hora_entrada, k_disp, n_atr, hold_bars):
    idx_hour = df.index.hour

    # Precio de referencia de la sesión: close de la barra de apertura americana,
    # propagado hacia adelante (ffill = solo pasado, nunca futuro).
    is_session_open = idx_hour == hora_apertura_sesion
    anchor_raw = df["close"].where(is_session_open)
    anchor = anchor_raw.ffill()
    # Se usa desplazada 1 barra: así el ancla representa siempre "lo último
    # cerrado antes de la barra actual", incluso si la barra de apertura de
    # sesión coincidiera con la propia barra de entrada.
    anchor_known = anchor.shift(1)

    prev_close = df["close"].shift(1)
    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)
    prev_range = prev_high - prev_low

    # ATR calculado con barras cerradas y desplazado una barra, para que en
    # la barra de entrada solo se use información ya cerrada.
    tr = _true_range(df)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    atr_known = atr.shift(1)

    # Desplazamiento acumulado (en unidades de precio, igual que el ATR) desde
    # la apertura de sesión hasta la última barra cerrada.
    R_abs = prev_close - anchor_known
    threshold = k_disp * atr_known

    # Posición del cierre de la barra anterior dentro de su propio rango.
    pct_pos_prev = np.where(
        prev_range > 0, (prev_close - prev_low) / prev_range, np.nan
    )
    upper_third_level = prev_low + (2.0 / 3.0) * prev_range

    out = pd.DataFrame(index=df.index)
    out["anchor_known"] = anchor_known
    out["prev_close"] = prev_close
    out["R_abs"] = R_abs
    out["atr_known"] = atr_known
    out["threshold"] = threshold
    out["upper_third_level"] = upper_third_level
    out["pct_pos_prev"] = pct_pos_prev
    out["is_entry_hour"] = is_session_open.astype(bool) & False  # placeholder, real flag abajo
    out["is_entry_hour"] = (idx_hour == hora_entrada)
    return out


def generate_signals(df, hora_apertura_sesion, hora_entrada, k_disp, n_atr, hold_bars):
    ind = indicators(df, hora_apertura_sesion, hora_entrada, k_disp, n_atr, hold_bars)

    valid = ind["anchor_known"].notna() & ind["atr_known"].notna() & ind["prev_close"].notna()

    cond_hour = ind["is_entry_hour"]
    cond_disp_positivo = ind["R_abs"] > 0
    cond_disp_supera_atr = ind["R_abs"] > ind["threshold"]
    cond_tercio_superior = ind["prev_close"] >= ind["upper_third_level"]

    entries = (
        valid
        & cond_hour
        & cond_disp_positivo
        & cond_disp_supera_atr
        & cond_tercio_superior
    ).fillna(False)

    n = len(df)
    close = df["close"].values
    low = df["low"].values
    entries_arr = entries.values

    exits = pd.Series(False, index=df.index)
    in_position = False
    entry_pos = -1
    entry_low = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_pos
            cae_bajo_minimo = close[i] < entry_low
            cumple_hold = bars_since_entry >= hold_bars
            if cae_bajo_minimo or cumple_hold:
                exits.iloc[i] = True
                in_position = False
        else:
            if entries_arr[i]:
                in_position = True
                entry_pos = i
                entry_low = low[i]

    return entries, exits