import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_asia_fin": (3, 11, "int"),
    "hora_cierre": (13, 22, "int"),
    "r_max": (1.0, 4.0, "float"),
    "tp_mult": (0.5, 3.0, "float"),
    "buffer_atr": (0.1, 1.0, "float"),
}


def indicators(df, hora_asia_fin, hora_cierre, r_max, tp_mult, buffer_atr):
    # Constantes fijas (no son parámetros libres): inicio de sesión asiática
    # y ventana del ATR de referencia.
    hora_asia_ini = 0
    n_atr = 14

    idx = df.index
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hour_s = pd.Series(idx.hour, index=idx)
    date = idx.normalize()

    # Rango de la sesión asiática: solo barras cerradas dentro de la ventana
    # [hora_asia_ini, hora_asia_fin). Se calcula con máximo/mínimo acumulado
    # por día y se propaga hacia adelante (ffill), de forma puramente causal.
    asia_mask = (hour_s >= hora_asia_ini) & (hour_s < hora_asia_fin)

    high_masked = high.where(asia_mask)
    low_masked = low.where(asia_mask)

    asia_high = high_masked.groupby(date).cummax()
    asia_high = asia_high.groupby(date).ffill()

    asia_low = low_masked.groupby(date).cummin()
    asia_low = asia_low.groupby(date).ffill()

    rango_asia = asia_high - asia_low

    # ATR causal (true range de la barra actual y anteriores, media móvil).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    ratio_rango_atr = rango_asia / atr

    nivel_ruptura = asia_high
    tp_level = nivel_ruptura + tp_mult * rango_asia
    sl_level = nivel_ruptura - buffer_atr * atr

    out = pd.DataFrame(index=idx)
    out["asia_high"] = asia_high
    out["asia_low"] = asia_low
    out["rango_asia"] = rango_asia
    out["atr"] = atr
    out["ratio_rango_atr"] = ratio_rango_atr
    out["tp_level"] = tp_level
    out["sl_level"] = sl_level
    return out


def generate_signals(df, hora_asia_fin, hora_cierre, r_max, tp_mult, buffer_atr):
    ind = indicators(df, hora_asia_fin, hora_cierre, r_max, tp_mult, buffer_atr)

    idx = df.index
    close = df["close"]
    hour_s = pd.Series(idx.hour, index=idx)
    date = idx.normalize()

    asia_high = ind["asia_high"]
    rango_asia = ind["rango_asia"]
    atr = ind["atr"]
    tp_level = ind["tp_level"]
    sl_level = ind["sl_level"]

    # Ventana de entrada: tras el cierre de la sesión asiática y antes del
    # cierre forzado de la posición.
    en_ventana_entrada = (hour_s >= hora_asia_fin) & (hour_s < hora_cierre)

    # Filtro de rango estrecho: la ruptura solo es informativa si la sesión
    # asiática cotizó en un rango comprimido frente al ATR de referencia.
    rango_valido = rango_asia.notna() & atr.notna() & (rango_asia <= r_max * atr)

    breakout_raw = (en_ventana_entrada & rango_valido & (close > asia_high)).fillna(False)

    # Una sola entrada por día: solo la primera barra del día que cumple la
    # condición de ruptura.
    cum_por_dia = breakout_raw.astype(int).groupby(date).cumsum()
    entries = (breakout_raw & (cum_por_dia == 1)).fillna(False).astype(bool)

    # Salidas: ruptura falsa (retroceso por debajo del nivel menos buffer),
    # objetivo alcanzado, o cierre forzado al llegar a hora_cierre.
    salida_falsa = (close < sl_level).fillna(False)
    salida_tp = (close >= tp_level).fillna(False)
    salida_forzada = hour_s >= hora_cierre

    exits = (salida_falsa | salida_tp | salida_forzada).astype(bool)

    return entries, exits