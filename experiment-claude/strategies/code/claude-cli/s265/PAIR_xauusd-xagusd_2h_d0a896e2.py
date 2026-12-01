import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (100, 800, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 80, "int"),
    "stop_extra": (0.5, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, stop_extra):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(a)
    log_b = np.log(b)
    spread = log_a - log_b

    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    # Desfase de propagación: misma barra, mismo signo, magnitudes distintas.
    same_direction = (ret_a * ret_b) >= 0
    silver_ahead = same_direction & (ret_b > ret_a)   # xagusd se adelanta a xauusd
    gold_ahead = same_direction & (ret_a > ret_b)     # xauusd se adelanta a xagusd

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["silver_ahead"] = silver_ahead
    out["gold_ahead"] = gold_ahead
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, stop_extra):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, stop_extra)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = ind["zscore"]
    silver_ahead = ind["silver_ahead"]
    gold_ahead = ind["gold_ahead"]

    stop_nivel = umbral_entrada + stop_extra

    posicion = 0  # 0 sin posición, 1 largo spread (largo A / corto B), -1 corto spread
    barras_en_pos = 0

    for i in range(len(idx)):
        zi = z.iloc[i]

        if zi is None or (isinstance(zi, float) and math.isnan(zi)):
            continue

        if posicion == 0:
            if zi < -umbral_entrada and bool(silver_ahead.iloc[i]):
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_entrada and bool(gold_ahead.iloc[i]):
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                salir = (abs(zi) < umbral_salida) or (barras_en_pos >= hold_max) or (zi < -stop_nivel)
                if salir:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                salir = (abs(zi) < umbral_salida) or (barras_en_pos >= hold_max) or (zi > stop_nivel)
                if salir:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto