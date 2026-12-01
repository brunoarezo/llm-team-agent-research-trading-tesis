import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (18, 23, "int"),
    "hora_fin": (0, 5, "int"),
    "n_hist": (20, 90, "int"),
    "k_desplome": (1.2, 3.5, "float"),
    "hold_bars": (2, 12, "int"),
}


def _en_ventana(hours, hora_inicio, hora_fin):
    hora_inicio = int(hora_inicio)
    hora_fin = int(hora_fin)
    if hora_inicio == hora_fin:
        return pd.Series(False, index=hours.index)
    if hora_inicio < hora_fin:
        return (hours >= hora_inicio) & (hours < hora_fin)
    else:
        return (hours >= hora_inicio) | (hours < hora_fin)


def indicators(df, hora_inicio, hora_fin, n_hist, k_desplome, hold_bars):
    n_hist = int(n_hist)

    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hours = df.index.hour
    ventana = _en_ventana(pd.Series(hours, index=df.index), hora_inicio, hora_fin)

    rango_barra = (high - low).astype(float)
    desplazamiento = (open_ - close).astype(float)
    punto_medio = (high + low) / 2.0

    # Rango mediano histórico por hora del día, usando solo barras
    # cerradas anteriores a la actual (sin mirar al futuro).
    hora_serie = pd.Series(hours, index=df.index)
    rango_mediano_hora = pd.Series(index=df.index, dtype=float)

    for h in range(24):
        mask_h = (hora_serie == h).to_numpy()
        idx_h = np.where(mask_h)[0]
        if len(idx_h) == 0:
            continue
        valores_h = rango_barra.to_numpy()[idx_h]
        # mediana móvil expandida con ventana de las últimas n_hist
        # ocurrencias de esa hora, desplazada una posición (solo pasado).
        serie_h = pd.Series(valores_h)
        mediana_h = serie_h.rolling(window=n_hist, min_periods=max(5, n_hist // 3)).median().shift(1)
        rango_mediano_hora.iloc[idx_h] = mediana_h.to_numpy()

    ratio_desplome = desplazamiento / rango_mediano_hora.replace(0, np.nan)

    # posición del cierre dentro del rango de la barra (0 = mínimo, 1 = máximo)
    posicion_cierre = (close - low) / rango_barra.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ventana"] = ventana.astype(float)
    out["rango_barra"] = rango_barra
    out["desplazamiento"] = desplazamiento
    out["rango_mediano_hora"] = rango_mediano_hora
    out["ratio_desplome"] = ratio_desplome
    out["posicion_cierre"] = posicion_cierre
    out["punto_medio_barra"] = punto_medio

    return out


def generate_signals(df, hora_inicio, hora_fin, n_hist, k_desplome, hold_bars):
    hold_bars = int(hold_bars)

    ind = indicators(df, hora_inicio, hora_fin, n_hist, k_desplome, hold_bars)

    close = df["close"]
    open_ = df["open"]

    condicion_ventana = ind["ventana"] == 1.0
    condicion_bajista = close < open_
    condicion_desplome = ind["ratio_desplome"] > k_desplome
    condicion_tercio_inferior = ind["posicion_cierre"] <= (1.0 / 3.0)

    entradas = (
        condicion_ventana
        & condicion_bajista
        & condicion_desplome
        & condicion_tercio_inferior
    ).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    idx_entradas = np.where(entradas.to_numpy())[0]
    high_arr = df["high"].to_numpy()
    punto_medio_arr = ind["punto_medio_barra"].to_numpy()

    for pos in idx_entradas:
        objetivo_recuperacion = punto_medio_arr[pos]
        limite = min(pos + hold_bars, n - 1)
        salida_idx = limite
        for j in range(pos + 1, limite + 1):
            if high_arr[j] >= objetivo_recuperacion:
                salida_idx = j
                break
        salidas.iloc[salida_idx] = True

    return entradas, salidas