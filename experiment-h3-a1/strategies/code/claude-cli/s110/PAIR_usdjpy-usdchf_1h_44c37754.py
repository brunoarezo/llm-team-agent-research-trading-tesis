import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_estabilidad": (0.5, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_estabilidad, hold_max):
    """
    df_a = usdjpy, df_b = usdchf (mismo indice, marco 1h).
    Spread = log(close_usdjpy) - log(close_usdchf). Ambos pares comparten el
    dolar en el numerador, asi que el spread aisla el diferencial JPY vs CHF
    como divisas refugio.
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = spread.rolling(window=ventana_z, min_periods=ventana_z).std()

    desv_segura = desv.replace(0.0, np.nan)
    z = (spread - media) / desv_segura

    ventana_estab = ventana_z * 4
    desv_mediana = desv.rolling(window=ventana_estab, min_periods=ventana_estab).median()
    ratio_estabilidad = desv / desv_mediana
    estable = ratio_estabilidad <= umbral_estabilidad

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "z": z,
            "desv_mediana": desv_mediana,
            "ratio_estabilidad": ratio_estabilidad,
            "estable": estable.astype(float),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_estabilidad, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_estabilidad, hold_max)

    z = ind["z"]
    estable = ind["estable"].fillna(0.0).astype(bool)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    estable_vals = estable.to_numpy()

    # Simulacion secuencial: en cada barra solo se usa z y estable de esa
    # misma barra (ambos calculados con datos hasta t), nunca informacion
    # posterior. El estado (posicion, barras en posicion) es necesario para
    # implementar la salida por cruce de cero o por hold_max.
    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        sti = estable_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if sti and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif sti and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if zi >= 0.0 or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if zi <= 0.0 or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto