import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 10, "int"),
    "caida_umbral": (1.0, 3.5, "float"),
    "recup_frac": (0.15, 0.85, "float"),
    "hold_max": (4, 30, "int"),
}


def indicators(df, drop_bars, caida_umbral, recup_frac, hold_max):
    close = df["close"]
    low = df["low"]

    # Caída respecto a drop_bars barras atrás, usando solo barras cerradas
    caida = (close / close.shift(drop_bars) - 1.0)
    caida_closed = caida.shift(1)

    # Volatilidad de la caída de drop_bars barras sobre 200 barras (usando
    # únicamente retornos ya cerrados)
    vol_drop = caida_closed.rolling(200, min_periods=30).std()

    # Caída normalizada en desviaciones típicas
    caida_norm = caida_closed / vol_drop.replace(0.0, np.nan)

    # Marca de capitulación: caída severa respecto a su volatilidad histórica
    capitulacion = caida_norm < -caida_umbral

    # Volumen de tics (barra cerrada)
    volumen_cerrado = df["volume"].shift(1)

    out = pd.DataFrame(index=df.index)
    out["caida"] = caida_closed
    out["vol_drop"] = vol_drop
    out["caida_norm"] = caida_norm
    out["capitulacion"] = capitulacion.astype(float)
    out["volumen_cerrado"] = volumen_cerrado
    return out


def generate_signals(df, drop_bars, caida_umbral, recup_frac, hold_max):
    close = df["close"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]
    n = len(df)

    ind = indicators(df, drop_bars, caida_umbral, recup_frac, hold_max)
    caida_closed = ind["caida"]
    vol_drop = ind["vol_drop"]
    caida_norm = ind["caida_norm"]

    # Trabajamos con valores de la barra ANTERIOR (cerrada) para decidir sobre
    # la barra actual, evitando cualquier look-ahead.
    close_shift1 = close.shift(1)
    low_shift1 = low.shift(1)
    volume_shift1 = volume.shift(1)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    state = 0  # 0 = buscando capitulación, 1 = esperando decaimiento de actividad, 2 = en posición
    idx_capitulacion = -1
    vol_capitulacion = np.nan
    min_capitulacion = np.nan
    close_pre_caida = np.nan
    entry_idx = -1

    caida_norm_arr = caida_norm.values
    volume_arr = volume_shift1.values
    close_arr = close_shift1.values
    low_arr = low_shift1.values

    for i in range(n):
        if state == 0:
            # Barra i decide usando datos cerrados hasta i-1 (shift ya aplicado
            # dentro de indicators / shift1 arriba). Usamos la barra anterior
            # como la "barra de capitulación" candidata.
            val = caida_norm_arr[i]
            if not np.isnan(val) and val < -caida_umbral:
                # La barra anterior (i-1) es la barra de capitulación.
                cap_idx = i - 1
                if cap_idx - drop_bars >= 0:
                    idx_capitulacion = cap_idx
                    vol_capitulacion = volume.iloc[cap_idx] if cap_idx >= 0 else np.nan
                    min_capitulacion = low.iloc[cap_idx] if cap_idx >= 0 else np.nan
                    pre_idx = cap_idx - drop_bars
                    close_pre_caida = close.iloc[pre_idx] if pre_idx >= 0 else np.nan
                    state = 1
        elif state == 1:
            # Buscamos la primera barra posterior (cerrada, usando su propio
            # cierre ya conocido al cierre de la barra) con volumen inferior
            # al de la barra de capitulación y cierre superior al mínimo de
            # dicha barra. Se evalúa en el cierre de la barra actual i,
            # usando solo datos de la propia barra i (ya cerrada en ese
            # instante de decisión).
            if i > idx_capitulacion:
                vol_i = volume.iloc[i]
                close_i = close.iloc[i]
                if (not np.isnan(vol_capitulacion) and vol_i < vol_capitulacion
                        and not np.isnan(min_capitulacion) and close_i > min_capitulacion):
                    entries.iloc[i] = True
                    entry_idx = i
                    state = 2
        elif state == 2:
            # Gestión de salida
            rango = close_pre_caida - min_capitulacion
            close_i = close.iloc[i]
            salida_objetivo = min_capitulacion + recup_frac * rango if rango > 0 else np.inf
            tiempo_transcurrido = i - entry_idx
            if (not np.isnan(salida_objetivo) and close_i >= salida_objetivo) or (tiempo_transcurrido >= hold_max):
                exits.iloc[i] = True
                state = 0
                idx_capitulacion = -1
                vol_capitulacion = np.nan
                min_capitulacion = np.nan
                close_pre_caida = np.nan
                entry_idx = -1

    return entries, exits