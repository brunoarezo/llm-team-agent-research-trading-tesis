import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_hold": (10, 60, "int"),
    "percentil_rango": (70.0, 95.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_hold, percentil_rango):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    tr_a = pd.concat(
        [
            df_a["high"] - df_a["low"],
            (df_a["high"] - df_a["close"].shift(1)).abs(),
            (df_a["low"] - df_a["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_rel_a = (tr_a / close_a.shift(1)).rolling(ventana, min_periods=ventana).mean()

    tr_b = pd.concat(
        [
            df_b["high"] - df_b["low"],
            (df_b["high"] - df_b["close"].shift(1)).abs(),
            (df_b["low"] - df_b["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_rel_b = (tr_b / close_b.shift(1)).rolling(ventana, min_periods=ventana).mean()

    vol_conjunta = (atr_rel_a + atr_rel_b) / 2.0

    ventana_pct = 250
    umbral_vol = vol_conjunta.rolling(ventana_pct, min_periods=ventana_pct).quantile(
        percentil_rango / 100.0
    )
    filtro_vol_ok = vol_conjunta < umbral_vol

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_conjunta"] = vol_conjunta
    out["umbral_vol"] = umbral_vol
    out["filtro_vol_ok"] = filtro_vol_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_hold, percentil_rango):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_hold, percentil_rango)
    z = ind["z"]
    filtro_vol_ok = ind["filtro_vol_ok"].fillna(False)

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    filtro_vals = filtro_vol_ok.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        filtro_ok = filtro_vals[i]
        z_valido = not np.isnan(zi)

        if posicion == 0:
            if z_valido and filtro_ok:
                if zi < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = False
            if z_valido and abs(zi) < umbral_salida:
                salir = True
            elif z_valido and zi < -3.0:
                salir = True
            elif barras_en_pos >= max_hold:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if z_valido and abs(zi) < umbral_salida:
                salir = True
            elif z_valido and zi > 3.0:
                salir = True
            elif barras_en_pos >= max_hold:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto