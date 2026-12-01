import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (0, 6, "int"),
    "hora_fin": (6, 12, "int"),
    "margen": (0.0, 1.0, "float"),
    "amplitud_max": (1.0, 6.0, "float"),
    "hold_barras": (2, 20, "int"),
}


def _asian_range(df, hora_inicio, hora_fin):
    horas = df.index.hour
    en_sesion = (horas >= hora_inicio) & (horas < hora_fin)
    dia = pd.Series(df.index.date, index=df.index)

    high_sesion = df["high"].where(en_sesion)
    low_sesion = df["low"].where(en_sesion)

    grp_high = high_sesion.groupby(dia)
    grp_low = low_sesion.groupby(dia)

    max_dia = grp_high.cummax()
    min_dia = grp_low.cummin()

    # Propagar el último valor conocido del día (rango ya cerrado) hacia
    # adelante, sin usar información futura: para cada barra usamos el
    # máximo/mínimo acumulado de la sesión asiática de ESE día hasta el
    # momento, y luego lo mantenemos fijo (ffill) tras el cierre de la sesión.
    rango_max = max_dia.groupby(dia).ffill()
    rango_min = min_dia.groupby(dia).ffill()

    # Solo es válido una vez que la sesión asiática de ese día ya cerró
    # (hora >= hora_fin). Antes de eso no hay rango operable.
    post_sesion = horas >= hora_fin

    return rango_max, rango_min, post_sesion, dia


def indicators(df, hora_inicio, hora_fin, margen, amplitud_max, hold_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    rango_max, rango_min, post_sesion, dia = _asian_range(df, hora_inicio, hora_fin)
    amplitud_rango = rango_max - rango_min

    dist_sobre_max = close - rango_max
    dist_en_atr = dist_sobre_max / atr
    amplitud_en_atr = amplitud_rango / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rango_max"] = rango_max
    out["rango_min"] = rango_min
    out["amplitud_rango"] = amplitud_rango
    out["amplitud_en_atr"] = amplitud_en_atr
    out["dist_sobre_max_en_atr"] = dist_en_atr
    out["post_sesion"] = post_sesion.astype(float)
    return out


def generate_signals(df, hora_inicio, hora_fin, margen, amplitud_max, hold_barras):
    close = df["close"]

    ind = indicators(df, hora_inicio, hora_fin, margen, amplitud_max, hold_barras)
    atr = ind["atr"]
    rango_max = ind["rango_max"]
    amplitud_en_atr = ind["amplitud_en_atr"]
    post_sesion = ind["post_sesion"].astype(bool)

    _, _, _, dia = _asian_range(df, hora_inicio, hora_fin)

    atr_valido = atr.notna() & (atr > 0)
    rango_valido = rango_max.notna() & amplitud_en_atr.notna()

    ruptura = close > (rango_max + margen * atr)
    rango_comprimido = amplitud_en_atr <= amplitud_max

    condicion_base = post_sesion & atr_valido & rango_valido & ruptura & rango_comprimido

    # Una sola entrada por día: solo la primera barra del día que cumple
    # la condición genera señal (basado en información ya conocida, no futura).
    primera_del_dia = ~condicion_base.groupby(dia).cumsum().shift(1).fillna(0).astype(bool)
    # shift(1) sobre el acumulado del propio grupo (mismo día) usa solo barras
    # pasadas dentro del día, no futuras.
    entradas = condicion_base & primera_del_dia
    entradas = entradas.fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    idx_entradas = np.flatnonzero(entradas.to_numpy())
    close_vals = close.to_numpy()
    rango_max_vals = rango_max.to_numpy()

    for i in idx_entradas:
        limite = min(i + hold_barras, n - 1)
        salida_idx = limite
        for j in range(i + 1, limite + 1):
            if not np.isnan(rango_max_vals[j]) and close_vals[j] < rango_max_vals[j]:
                salida_idx = j
                break
        salidas.iloc[salida_idx] = True

    return entradas, salidas