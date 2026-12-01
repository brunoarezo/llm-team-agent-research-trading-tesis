import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_atr": (5, 30, "int"),
    "k_desc": (0.1, 2.0, "float"),
    "ma_larga": (20, 200, "int"),
    "hold_max": (2, 12, "int"),
    "hora_apertura": (9, 10, "int"),
}

def _open_session_mask(df, hora_apertura):
    return (df.index.hour == hora_apertura)

def indicators(df, vent_atr, k_desc, ma_larga, hold_max, hora_apertura):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=vent_atr, min_periods=vent_atr).mean()

    sma_larga = close.rolling(window=ma_larga, min_periods=ma_larga).mean()

    is_open_bar = _open_session_mask(df, hora_apertura)

    # nivel de referencia: close de la última barra ANTES de la apertura
    ref_close = close.shift(1).where(is_open_bar)
    ref_close = ref_close.ffill()
    # umbral de descuento sobre ese nivel, usando ATR ya cerrado (shift(1) para no usar la barra actual)
    atr_prev = atr.shift(1)
    nivel_descuento = ref_close - k_desc * atr_prev

    eps = 1e-9
    rango = (high - low) + eps
    posicion_cierre = (close - low) / rango  # punto donde cerró dentro de su rango

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma_larga"] = sma_larga
    out["ref_close"] = ref_close
    out["nivel_descuento"] = nivel_descuento
    out["posicion_cierre"] = posicion_cierre
    out["is_open_bar"] = is_open_bar.astype(float)
    return out


def generate_signals(df, vent_atr, k_desc, ma_larga, hold_max, hora_apertura):
    close = df["close"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, vent_atr, k_desc, ma_larga, hold_max, hora_apertura)
    is_open_bar = ind["is_open_bar"].astype(bool)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # condiciones evaluadas sobre la barra de apertura (ya cerrada)
    cond_descuento = low < ind["nivel_descuento"]
    cond_absorcion = ind["posicion_cierre"] > 0.5
    cond_regimen = close > ind["sma_larga"]

    senal_apertura = is_open_bar & cond_descuento & cond_absorcion & cond_regimen
    senal_apertura = senal_apertura.fillna(False)

    valid_mask = ind["nivel_descuento"].notna() & ind["sma_larga"].notna()
    senal_apertura = senal_apertura & valid_mask

    # día (fecha) de cada barra, para detectar fin de sesión de contado EE.UU.
    dias = pd.Series(df.index.date, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    ref_close_actual = np.nan
    dia_entrada = None

    idx_list = df.index

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            cierre_actual = close.iloc[i]
            dia_actual = dias.iloc[i]

            cambio_dia = dia_actual != dia_entrada
            recupero_nivel = cierre_actual > ref_close_actual
            max_hold = barras_en_pos >= hold_max

            if recupero_nivel or max_hold or cambio_dia:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0
                ref_close_actual = np.nan
                dia_entrada = None
            continue

        # buscar señal en la barra anterior (barra de apertura) para entrar en esta (segunda barra)
        if i > 0 and senal_apertura.iloc[i - 1]:
            entries.iloc[i] = True
            en_posicion = True
            barras_en_pos = 0
            ref_close_actual = ind["ref_close"].iloc[i - 1]
            dia_entrada = dias.iloc[i]

    return entries, exits