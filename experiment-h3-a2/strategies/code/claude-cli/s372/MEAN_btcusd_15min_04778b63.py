import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "n_barras": (2, 10, "int"),
    "umbral_sigma": (1.0, 4.0, "float"),
    "mult_tics": (1.1, 4.0, "float"),
    "frac_absorcion": (0.05, 0.6, "float"),
    "hold_bars": (4, 40, "int"),
}

# Constantes internas de diseño (no son parámetros libres porque no alteran
# el sentido de la tesis, solo fijan el horizonte de medición y el stop):
_VENTANA_VOL = 192          # ~2 días en barras de 15min: ventana para estimar dispersión y mediana de tics
_STOP_ATR_MULT = 3.0        # múltiplo de ATR(14) para el stop de invalidación


def indicators(df, n_barras, umbral_sigma, mult_tics, frac_absorcion, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    min_periods_vol = min(_VENTANA_VOL, 40)

    # (a) caída acumulada en n_barras y su anomalía respecto a la dispersión histórica
    ret_n = close / close.shift(n_barras) - 1.0
    std_roll = ret_n.rolling(_VENTANA_VOL, min_periods=min_periods_vol).std()
    umbral_abs = umbral_sigma * std_roll

    # (b) pico de actividad: volumen de tics acumulado en la misma ventana vs su mediana histórica
    vol_sum = volume.rolling(n_barras, min_periods=n_barras).sum()
    vol_med = vol_sum.rolling(_VENTANA_VOL, min_periods=min_periods_vol).median()
    vol_umbral = mult_tics * vol_med

    # (c) absorción en la última barra cerrada: cuánto se alejó el close de su propio mínimo
    rng = (high - low)
    rng_safe = rng.where(rng > 0)
    absorcion_frac = (close - low) / rng_safe

    # ATR(14) clásico (true range suavizado con media simple) para el stop de invalidación
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    # nivel de referencia para la "reversión completa": el close previo al inicio de la caída
    close_pre_caida = close.shift(n_barras)

    cond_a = (ret_n < 0) & (ret_n.abs() > umbral_abs)
    cond_b = vol_sum > vol_umbral
    cond_c = absorcion_frac > frac_absorcion

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["std_roll"] = std_roll
    out["umbral_abs"] = umbral_abs
    out["vol_sum"] = vol_sum
    out["vol_med"] = vol_med
    out["vol_umbral"] = vol_umbral
    out["absorcion_frac"] = absorcion_frac
    out["atr14"] = atr14
    out["close_pre_caida"] = close_pre_caida
    out["cond_a"] = cond_a.astype(float)
    out["cond_b"] = cond_b.astype(float)
    out["cond_c"] = cond_c.astype(float)
    return out


def generate_signals(df, n_barras, umbral_sigma, mult_tics, frac_absorcion, hold_bars):
    ind = indicators(df, n_barras, umbral_sigma, mult_tics, frac_absorcion, hold_bars)

    close = df["close"]

    señal_cascada = (
        (ind["cond_a"] > 0.5) & (ind["cond_b"] > 0.5) & (ind["cond_c"] > 0.5)
    ).fillna(False)

    atr_arr = ind["atr14"].to_numpy()
    objetivo_arr = ind["close_pre_caida"].to_numpy()
    close_arr = close.to_numpy()
    señal_arr = señal_cascada.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_trade = 0
    precio_objetivo = np.nan
    precio_stop = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_trade += 1
            precio = close_arr[i]

            toco_objetivo = precio >= precio_objetivo
            toco_stop = precio <= precio_stop
            cumplio_plazo = barras_en_trade >= hold_bars

            if toco_objetivo or toco_stop or cumplio_plazo:
                exits[i] = True
                en_posicion = False
                barras_en_trade = 0
                precio_objetivo = np.nan
                precio_stop = np.nan
            continue

        if señal_arr[i]:
            atr_i = atr_arr[i]
            obj_i = objetivo_arr[i]
            if not math.isnan(atr_i) and not math.isnan(obj_i) and atr_i > 0:
                entries[i] = True
                en_posicion = True
                barras_en_trade = 0
                precio_entrada = close_arr[i]
                precio_objetivo = obj_i
                precio_stop = precio_entrada - _STOP_ATR_MULT * atr_i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits