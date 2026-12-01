import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_stop": (2.0, 5.0, "float"),
    "hold_max": (4, 96, "int"),
}


def _normalizado(df, ventana):
    log_close = np.log(df["close"].astype(float)).copy()
    media = log_close.rolling(window=ventana, min_periods=ventana).mean()
    std = log_close.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    x = (log_close - media) / std.replace(0.0, np.nan)
    return x


def _volumen_ok(df, ventana_vol=100):
    vol = df["volume"].astype(float).copy()
    mediana = vol.rolling(window=ventana_vol, min_periods=ventana_vol).median()
    return vol > mediana


def indicators(df_a, df_b, ventana, umbral_z, umbral_stop, hold_max):
    x_a = _normalizado(df_a, ventana)
    x_b = _normalizado(df_b, ventana)

    e = (x_b - x_a).astype(float)

    vol_a_ok = _volumen_ok(df_a)
    vol_b_ok = _volumen_ok(df_b)
    ambos_liquidos = (vol_a_ok & vol_b_ok).astype(bool)

    out = pd.DataFrame(index=df_a.index.copy())
    out["x_eurusd"] = x_a
    out["x_gbpusd"] = x_b
    out["spread_e"] = e
    out["umbral_entrada"] = float(umbral_z)
    out["umbral_salida_stop"] = float(umbral_stop)
    out["liquidez_ok"] = ambos_liquidos
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_stop, hold_max):
    # df_a = eurusd, df_b = gbpusd (orden según lista de instrumentos)
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_stop, hold_max)
    e = ind["spread_e"]
    liquidez_ok = ind["liquidez_ok"]

    n = len(e)
    idx = e.index

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    e_vals = e.to_numpy(copy=True)
    liq_vals = liquidez_ok.to_numpy(copy=True)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        val = e_vals[i]
        liq = bool(liq_vals[i]) if not pd.isna(liq_vals[i]) else False

        if math.isnan(val):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if liq and val < -umbral_z:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif liq and val > umbral_z:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            cruce_cero = val >= 0.0
            ruptura = abs(val) > umbral_stop
            agotado = barras_en_pos >= hold_max
            if cruce_cero or ruptura or agotado:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            cruce_cero = val <= 0.0
            ruptura = abs(val) > umbral_stop
            agotado = barras_en_pos >= hold_max
            if cruce_cero or ruptura or agotado:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto