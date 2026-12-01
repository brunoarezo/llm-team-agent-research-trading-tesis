import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_barras": (2, 20, "int"),        # nº de barras de 30min para medir el retorno de cada pata
    "vol_ventana": (20, 200, "int"),   # ventana para la desviación reciente del diferencial de retornos
    "entrada_z": (1.0, 3.0, "float"),  # umbral de z-score para entrar en el spread
    "hold_max": (5, 60, "int"),        # nº máximo de barras en posición antes de forzar salida
    "banda_pct": (5.0, 40.0, "float"), # ancho (en %) de la banda de percentiles excluida en cada extremo
}


def indicators(df_a, df_b, k_barras, vol_ventana, entrada_z, hold_max, banda_pct):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Retorno de k barras de cada pata (solo usa datos hasta t)
    r_a = np.log(close_a / close_a.shift(k_barras))
    r_b = np.log(close_b / close_b.shift(k_barras))

    # Diferencial de retornos: velocidad relativa de una pata frente a la otra
    d = r_a - r_b

    # Dispersión reciente del diferencial (dislocación típica de las últimas horas)
    std_d = d.rolling(vol_ventana, min_periods=vol_ventana).std()

    # z-score causal: cuánto se ha separado el spread en unidades de su propia dislocación típica
    z = d / std_d

    # Percentiles (últimas 500 barras) de la propia dispersión reciente, calculados solo con el pasado
    q_low = banda_pct / 100.0
    q_high = 1.0 - q_low
    low_thresh = std_d.rolling(500, min_periods=vol_ventana).quantile(q_low)
    high_thresh = std_d.rolling(500, min_periods=vol_ventana).quantile(q_high)

    # Filtro de régimen: ni muerto (sin flujo que rezagar) ni en choque extremo
    filtro_ok = (std_d > low_thresh) & (std_d < high_thresh)

    out = pd.DataFrame(
        {
            "r_a": r_a,
            "r_b": r_b,
            "d": d,
            "std_d": std_d,
            "z": z,
            "low_thresh": low_thresh,
            "high_thresh": high_thresh,
            "filtro_ok": filtro_ok,
        },
        index=close_a.index,
    )
    return out


def generate_signals(df_a, df_b, k_barras, vol_ventana, entrada_z, hold_max, banda_pct):
    ind = indicators(df_a, df_b, k_barras, vol_ventana, entrada_z, hold_max, banda_pct)

    idx = ind.index
    z_vals = ind["z"].values
    filtro_vals = ind["filtro_ok"].values
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if position == 0:
            # Solo se puede entrar con z válido y régimen filtrado ok
            if not np.isnan(zi) and fi:
                if zi < -entrada_z:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > entrada_z:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1

            crossed_zero = False
            if not np.isnan(zi):
                if position == 1 and zi >= 0:
                    crossed_zero = True
                elif position == -1 and zi <= 0:
                    crossed_zero = True

            if crossed_zero or bars_in_pos >= hold_max:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto