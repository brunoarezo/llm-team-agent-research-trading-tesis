import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "percentil_vol_max": (0.5, 0.95, "float"),
}


def _compute_core(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv.replace(0.0, np.nan)

    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, percentil_vol_max):
    spread, media, desv, z = _compute_core(df_a, df_b, ventana)

    # Percentil rodante de la desviación estándar sobre una ventana de ~6 meses
    # de barras de 4h (6 * 30 * 6 = 1080 barras), usando solo datos pasados.
    ventana_regimen = 1080
    min_periodos_regimen = max(ventana, 30)

    def _percentil_actual(x):
        ultimo = x[-1]
        if np.isnan(ultimo):
            return np.nan
        return (x <= ultimo).mean()

    desv_percentil = desv.rolling(
        window=ventana_regimen, min_periods=min_periodos_regimen
    ).apply(_percentil_actual, raw=True)

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["media_spread"] = media
    df["desv_spread"] = desv
    df["z_score"] = z
    df["desv_percentil"] = desv_percentil
    df["filtro_regimen_ok"] = desv_percentil < percentil_vol_max

    return df


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, percentil_vol_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, percentil_vol_max)

    z = ind["z_score"]
    filtro_ok = ind["filtro_regimen_ok"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    filtro_vals = filtro_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido and filtro_vals[i]:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_reversion = valido and abs(zi) < umbral_salida
            salir_por_tiempo = barras_en_posicion >= hold_max

            if posicion == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto