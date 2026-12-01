import numpy as np
import pandas as pd

# Ventana fija (no parametrizable) para el percentil de volatilidad del
# residuo: exige que la dispersión reciente no esté en mínimos históricos
# antes de operar la dislocación. 500 barras en 1h ~ 3 semanas de contexto.
_VENTANA_PERCENTIL_VOL = 500

PARAM_SPACE = {
    "ventana": (20, 200, "int"),           # anclaje corto del residuo (media/desv. móvil)
    "umbral_entrada": (1.0, 3.0, "float"), # z-score mínimo para considerar dislocado el spread
    "umbral_salida": (0.1, 1.0, "float"),  # z-score de reversión que cierra la posición
    "max_barras": (10, 150, "int"),        # barras máximas en posición antes de forzar salida
    "percentil_vol": (10, 40, "int"),      # percentil mínimo de desv. típica móvil para operar
}


def _alinear(df_a, df_b):
    idx = df_a.index.intersection(df_b.index).sort_values()
    return df_a.loc[idx], df_b.loc[idx]


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, percentil_vol):
    # umbral_entrada, umbral_salida y max_barras no participan en el cálculo
    # de los valores continuos (solo gobiernan la lógica de señales), pero se
    # declaran para que la firma coincida exactamente con PARAM_SPACE.
    a, b = _alinear(df_a, df_b)

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])

    spread = log_a - log_b
    spread_media = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()

    residuo = spread - spread_media
    zscore = residuo / spread_std

    q = max(0.0, min(1.0, percentil_vol / 100.0))
    min_periods_vol = max(ventana, 50)
    vol_umbral = spread_std.rolling(
        _VENTANA_PERCENTIL_VOL, min_periods=min_periods_vol
    ).quantile(q)

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "spread_media": spread_media,
            "spread_std": spread_std,
            "zscore": zscore,
            "vol_umbral": vol_umbral,
        },
        index=a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, percentil_vol):
    ind = indicators(
        df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, percentil_vol
    )

    z = ind["zscore"].values
    std = ind["spread_std"].values
    vol_umbral = ind["vol_umbral"].values
    n = len(ind)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo el spread (comprar A / vender B), -1 = corto el spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z[i]
        std_i = std[i]
        vu_i = vol_umbral[i]

        valido = not (np.isnan(zi) or np.isnan(std_i) or np.isnan(vu_i))
        dislocado_ok = valido and (std_i > vu_i)

        if posicion == 0:
            if dislocado_ok and zi < -umbral_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif dislocado_ok and zi > umbral_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            reversion_completa = valido and (abs(zi) < umbral_salida)
            tiempo_agotado = barras_en_posicion >= max_barras

            if posicion == 1 and (reversion_completa or tiempo_agotado):
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (reversion_completa or tiempo_agotado):
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    idx = ind.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )