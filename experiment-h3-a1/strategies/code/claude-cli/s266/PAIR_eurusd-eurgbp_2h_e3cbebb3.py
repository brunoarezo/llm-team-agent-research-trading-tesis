import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_ancla": (200, 800, "int"),
    "ventana_z": (10, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _log_ratio(df_a, df_b):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    log_a = np.log(close_a)
    log_b = np.log(close_b)
    return log_a - log_b


def indicators(df_a, df_b, ventana_ancla, ventana_z, umbral_z, hold_max):
    ratio = _log_ratio(df_a, df_b)
    ratio = ratio.reindex(df_a.index)

    min_periods_ancla = max(2, ventana_ancla // 4)
    media_ancla = ratio.rolling(window=ventana_ancla, min_periods=min_periods_ancla).mean()

    spread = ratio - media_ancla

    min_periods_z = max(2, ventana_z // 4)
    media_z = spread.rolling(window=ventana_z, min_periods=min_periods_z).mean()
    desv_z = spread.rolling(window=ventana_z, min_periods=min_periods_z).std()

    zscore = (spread - media_z) / desv_z.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = ratio
    out["media_ancla"] = media_ancla
    out["spread"] = spread
    out["media_z"] = media_z
    out["desv_z"] = desv_z
    out["zscore"] = zscore
    out["umbral_z"] = umbral_z
    return out


def generate_signals(df_a, df_b, ventana_ancla, ventana_z, umbral_z, hold_max):
    ind = indicators(df_a, df_b, ventana_ancla, ventana_z, umbral_z, hold_max)
    z = ind["zscore"]
    n = len(z)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        z_prev = z_vals[i - 1] if i > 0 else np.nan

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruzo_cero = False
            if not np.isnan(z_prev):
                if posicion == 1 and (z_prev < 0 <= zi):
                    cruzo_cero = True
                elif posicion == -1 and (z_prev > 0 >= zi):
                    cruzo_cero = True

            agoto_tiempo = barras_en_pos >= hold_max

            if posicion == 1 and (cruzo_cero or agoto_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (cruzo_cero or agoto_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto