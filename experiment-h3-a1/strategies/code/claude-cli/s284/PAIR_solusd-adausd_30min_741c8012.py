import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 0.75, "float"),
    "hold_max": (4, 96, "int"),
    "hora_corte": (4, 12, "int"),
}


def _ventana_baja_liquidez(index, hora_corte):
    dow = index.dayofweek  # 0=lunes ... 5=sabado, 6=domingo
    es_finde = (dow == 5) | (dow == 6)
    hora = index.hour
    es_hora_asiatica = hora < hora_corte
    return es_finde | es_hora_asiatica


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, hora_corte):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    std = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / std.replace(0, np.nan)

    ventana_baja_liq = pd.Series(
        _ventana_baja_liquidez(idx, hora_corte), index=idx
    )

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "std_spread": std,
            "z": z,
            "ventana_baja_liquidez": ventana_baja_liq,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, hora_corte):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, hora_corte)
    idx = ind.index
    z = ind["z"]
    ventana_ok = ind["ventana_baja_liquidez"]

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    ventana_vals = ventana_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0
    barras_desde_fin_ventana = None  # cuenta barras desde que terminó la ventana estando en posicion

    for i in range(n):
        zi = z_vals[i]
        en_ventana = bool(ventana_vals[i])
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido and en_ventana:
                if zi < -umbral_z:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_pos = 0
                    barras_desde_fin_ventana = 0
                elif zi > umbral_z:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_pos = 0
                    barras_desde_fin_ventana = 0
        else:
            barras_en_pos += 1
            if not en_ventana:
                barras_desde_fin_ventana = (barras_desde_fin_ventana or 0) + 1
            else:
                barras_desde_fin_ventana = 0

            cruce_cero = valido and (abs(zi) < umbral_salida)
            forzar_salida = (barras_en_pos >= hold_max) or (
                barras_desde_fin_ventana is not None and barras_desde_fin_ventana >= hold_max
            )

            if posicion == 1 and (cruce_cero or forzar_salida):
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
                barras_desde_fin_ventana = None
            elif posicion == -1 and (cruce_cero or forzar_salida):
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0
                barras_desde_fin_ventana = None

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto