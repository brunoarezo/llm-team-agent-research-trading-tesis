import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_media": (20, 200, "int"),
    "ventana_vol": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.2, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}

_PASO_SESION = 7  # barras de 1h aproximadas por sesión regular
_DISLOC_MAX = 2.5  # tope de ensanchamiento del residuo vs su mediana histórica
_Z_STOP = 4.0  # dislocación extrema: se corta la posición


def _preparar(df_a, df_b, ventana_media, ventana_vol):
    a = df_a[["close"]].rename(columns={"close": "close_a"})
    b = df_b[["close"]].rename(columns={"close": "close_b"})
    datos = a.join(b, how="inner")

    s = np.log(datos["close_a"]) - np.log(datos["close_b"])
    media = s.rolling(window=ventana_media, min_periods=ventana_media).mean()
    d = s - media

    incrementos = s - s.shift(_PASO_SESION)
    sigma = incrementos.rolling(window=ventana_vol, min_periods=ventana_vol).std()

    mediana_sigma = sigma.expanding(min_periods=ventana_vol).median()

    z = d / sigma

    return datos, s, media, d, sigma, mediana_sigma, z


def indicators(df_a, df_b, ventana_media, ventana_vol, z_entry, z_exit, hold_max):
    datos, s, media, d, sigma, mediana_sigma, z = _preparar(
        df_a, df_b, ventana_media, ventana_vol
    )

    out = pd.DataFrame(index=datos.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desviacion"] = d
    out["sigma_residuo"] = sigma
    out["mediana_sigma"] = mediana_sigma
    out["z"] = z
    out["regimen_ok"] = sigma <= (_DISLOC_MAX * mediana_sigma)
    return out


def generate_signals(df_a, df_b, ventana_media, ventana_vol, z_entry, z_exit, hold_max):
    datos, s, media, d, sigma, mediana_sigma, z = _preparar(
        df_a, df_b, ventana_media, ventana_vol
    )
    idx = datos.index
    n = len(idx)

    regimen_ok = (sigma <= (_DISLOC_MAX * mediana_sigma)).to_numpy()
    z_vals = z.to_numpy()
    valido = ~np.isnan(z_vals) & ~np.isnan(mediana_sigma.to_numpy())

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if not valido[i]:
            if posicion == 1:
                salidas_largo[i] = True
            elif posicion == -1:
                salidas_corto[i] = True
            posicion = 0
            barras_en_posicion = 0
            continue

        zt = z_vals[i]

        if posicion == 0:
            if regimen_ok[i]:
                if zt < -z_entry:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zt > z_entry:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False
            if abs(zt) < z_exit:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True
            elif abs(zt) > _Z_STOP:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto