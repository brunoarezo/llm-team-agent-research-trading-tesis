import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "n_vol": (10, 100, "int"),
    "k_band": (1.0, 3.0, "float"),
    "hold_max": (12, 168, "int"),
}


def _spread_stats(df_a, df_b, n_media, n_vol):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media_movil = spread.rolling(n_media, min_periods=n_media).mean()
    desviacion = spread - media_movil

    vol_diff = spread.diff().rolling(n_vol, min_periods=n_vol).std()
    banda = vol_diff * np.sqrt(n_media)

    return spread, media_movil, desviacion, banda


def indicators(df_a, df_b, n_media, n_vol, k_band, hold_max):
    spread, media_movil, desviacion, banda = _spread_stats(df_a, df_b, n_media, n_vol)

    banda_superior = k_band * banda
    banda_inferior = -k_band * banda

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_movil"] = media_movil
    out["desviacion"] = desviacion
    out["banda"] = banda
    out["banda_superior"] = banda_superior
    out["banda_inferior"] = banda_inferior
    return out


def generate_signals(df_a, df_b, n_media, n_vol, k_band, hold_max):
    spread, media_movil, desviacion, banda = _spread_stats(df_a, df_b, n_media, n_vol)

    banda_superior = k_band * banda
    banda_inferior = -k_band * banda

    valido = desviacion.notna() & banda.notna()

    barato = valido & (desviacion < banda_inferior)
    caro = valido & (desviacion > banda_superior)

    signo_prev = pd.Series(0, index=desviacion.index)
    signo_actual = np.sign(desviacion)
    signo_prev.iloc[1:] = signo_actual.shift(1).iloc[1:].fillna(0)
    cruce_cero = valido & (signo_prev != 0) & (np.sign(desviacion) != signo_prev)

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    barato_arr = barato.to_numpy()
    caro_arr = caro.to_numpy()
    cruce_arr = cruce_cero.to_numpy()

    for i in range(n):
        if posicion == 0:
            if barato_arr[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_arr[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = cruce_arr[i] or (barras_en_pos >= hold_max)
            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto