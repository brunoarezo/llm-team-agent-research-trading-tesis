import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "umbral_pendiente": (0.1, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _construir_indicadores(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_pendiente, hold_max):
    """Calcula el spread log(eurjpy)-log(audjpy), su z-score y un filtro de
    pendiente (deriva estructural), usando solo información hasta la barra
    actual (rolling hacia atrás, sin center ni shift negativo)."""
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a["close"].reindex(idx).astype(float)
    close_b = df_b["close"].reindex(idx).astype(float)

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    sigma_seguro = sigma.replace(0.0, np.nan)

    z = (spread - media) / sigma_seguro

    # Pendiente estructural: cambio del spread a lo largo de "ventana" barras,
    # normalizado por la desviación esperada bajo un paseo aleatorio (sigma*sqrt(n)).
    # Si es grande, el residuo está derivando y no conviene apostar a reversión.
    delta = spread - spread.shift(ventana)
    pendiente_norm = delta.abs() / (sigma_seguro * np.sqrt(ventana))

    salida = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "z": z,
            "pendiente_norm": pendiente_norm,
        },
        index=idx,
    )
    return salida


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_pendiente, hold_max):
    return _construir_indicadores(
        df_a, df_b, ventana, umbral_z, umbral_salida, umbral_pendiente, hold_max
    )


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_pendiente, hold_max):
    ind = _construir_indicadores(
        df_a, df_b, ventana, umbral_z, umbral_salida, umbral_pendiente, hold_max
    )
    idx = ind.index
    z_vals = ind["z"].values
    pend_vals = ind["pendiente_norm"].values
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # 0 = plano, 1 = largo el spread (largo eurjpy / corto audjpy),
    # -1 = corto el spread (corto eurjpy / largo audjpy)
    estado = 0
    barras_en_operacion = 0

    for i in range(n):
        zi = z_vals[i]
        pi = pend_vals[i]

        if np.isnan(zi) or np.isnan(pi):
            continue

        if estado == 0:
            if zi < -umbral_z and pi < umbral_pendiente:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_operacion = 0
            elif zi > umbral_z and pi < umbral_pendiente:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_operacion = 0

        elif estado == 1:
            barras_en_operacion += 1
            if abs(zi) < umbral_salida or barras_en_operacion >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_operacion = 0

        elif estado == -1:
            barras_en_operacion += 1
            if abs(zi) < umbral_salida or barras_en_operacion >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_operacion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto