import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "entrada_z": (1.0, 3.0, "float"),
    "salida_z": (0.1, 1.0, "float"),
    "max_barras": (10, 48, "int"),
    "stop_z": (2.5, 5.0, "float"),
}


def indicators(df_a, df_b, ventana, entrada_z, salida_z, max_barras, stop_z):
    idx = df_a.index

    # Spread en log-precio, sin ratio de cobertura (50/50 implícito).
    spread = np.log(df_a["close"]) - np.log(df_b["close"])

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    sigma_valida = sigma.replace(0.0, np.nan)

    z = (spread - media) / sigma_valida
    z_prev = z.shift(1)

    # Sesión de caja EE.UU. 09:30-16:00 (hora ya asumida como hora de mercado
    # en el índice, según la barra de la que provienen los datos).
    hora = idx.hour
    minuto = idx.minute
    sesion_valida = (
        ((hora == 9) & (minuto >= 30))
        | ((hora > 9) & (hora < 16))
        | ((hora == 16) & (minuto == 0))
    )

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "sigma_spread": sigma,
            "z": z,
            "z_prev": z_prev,
            "sesion_valida": sesion_valida.astype(int),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entrada_z, salida_z, max_barras, stop_z):
    ind = indicators(df_a, df_b, ventana, entrada_z, salida_z, max_barras, stop_z)

    z = ind["z"].to_numpy()
    z_prev = ind["z_prev"].to_numpy()
    sesion = ind["sesion_valida"].to_numpy().astype(bool)

    n = len(df_a)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z[i]
        zpi = z_prev[i]

        if math.isnan(zi) or math.isnan(zpi):
            continue

        if posicion == 0:
            if not sesion[i]:
                continue

            # SPREAD BARATO: comprar ndx, vender sp500. La divergencia deja
            # de ampliarse cuando z de la barra previa <= z actual.
            if zi < -entrada_z and zpi <= zi:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            # SPREAD CARO: vender ndx, comprar sp500. Condición simétrica.
            elif zi > entrada_z and zpi >= zi:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < salida_z or barras_en_posicion >= max_barras or abs(zi) > stop_z:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < salida_z or barras_en_posicion >= max_barras or abs(zi) > stop_z:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=df_a.index, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=df_a.index, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=df_a.index, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=df_a.index, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto