import numpy as np
import pandas as pd
import math

# ---------------------------------------------------------------------------
# Reversion del spread eurjpy-audjpy en 30min con anclaje de horas
# y filtro de regimen de dispersion.
#
# La pata comun (yen) hace que el residuo efectivo del par sea un cruce
# euro-aud sin mercado spot propio: el flujo forzado (coberturas de
# exportadores japoneses, ajustes de books de carry) descuadra una sola
# pata y el mercado tarda varias barras en devolver el spread a su media.
# ---------------------------------------------------------------------------

# Ventana horaria fija del solape de liquidez europea (hora UTC de la barra).
# No es un parametro libre porque no aporta un grado de libertad adicional
# relevante para la busqueda: fija el regimen en el que se permite operar.
_HORA_INI = 7
_HORA_FIN = 16

# Percentil minimo de dispersion (sobre las ultimas 500 barras) exigido
# para considerar valida una senal: evita operar cuando la volatilidad
# del spread esta comprimida de forma degenerada.
_PCT_DISP = 0.30
_VENTANA_DISP = 500


PARAM_SPACE = {
    "z_n": (10, 100, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_y_zscore(df_a, df_b, z_n):
    """Alinea las dos patas y calcula el spread log y su z-score causal."""
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx).astype(float)
    close_b = df_b["close"].reindex(idx).astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=z_n, min_periods=z_n).mean()
    sigma = spread.rolling(window=z_n, min_periods=z_n).std()

    sigma_valida = sigma.where(sigma > 0)
    z = (spread - media) / sigma_valida

    return idx, spread, media, sigma_valida, z


def indicators(df_a, df_b, z_n, z_entrada, z_salida, z_stop, hold_max):
    idx, spread, media, sigma, z = _spread_y_zscore(df_a, df_b, z_n)

    min_periodos_disp = max(z_n, 30)

    def _rango_percentil(ventana):
        actual = ventana[-1]
        if np.isnan(actual):
            return np.nan
        return float(np.mean(ventana <= actual))

    disp_rank = sigma.rolling(
        window=_VENTANA_DISP, min_periods=min_periodos_disp
    ).apply(_rango_percentil, raw=True)

    horas = pd.Series(idx.hour, index=idx)
    en_ventana_horaria = (horas >= _HORA_INI) & (horas <= _HORA_FIN)
    dispersion_valida = disp_rank > _PCT_DISP

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "z": z,
            "disp_rank": disp_rank,
            "hora": horas,
            "en_ventana_horaria": en_ventana_horaria,
            "dispersion_valida": dispersion_valida,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, z_stop, hold_max)
    idx = ind.index
    n = len(idx)

    # Copias explicitas a arrays de numpy propios (no vistas de pandas)
    # para evitar arrays de solo lectura al escribir en el bucle de estado.
    z_arr = ind["z"].to_numpy(dtype=float, copy=True)
    filtro_ok = (
        ind["en_ventana_horaria"].to_numpy(dtype=bool, copy=True)
        & ind["dispersion_valida"].fillna(False).to_numpy(dtype=bool, copy=True)
    )

    base_entrada_largo = np.zeros(n, dtype=bool)
    base_entrada_corto = np.zeros(n, dtype=bool)
    validos = ~np.isnan(z_arr)
    base_entrada_largo[validos] = (z_arr[validos] < -z_entrada) & filtro_ok[validos]
    base_entrada_corto[validos] = (z_arr[validos] > z_entrada) & filtro_ok[validos]

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        z_i = z_arr[i]

        if posicion == 0:
            if base_entrada_largo[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif base_entrada_corto[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False

            if not np.isnan(z_i):
                abs_z = abs(z_i)
                if abs_z < z_salida:
                    salir = True
                elif abs_z > z_stop:
                    salir = True

            if barras_en_posicion >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo_s = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo_s = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto_s = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto_s = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s