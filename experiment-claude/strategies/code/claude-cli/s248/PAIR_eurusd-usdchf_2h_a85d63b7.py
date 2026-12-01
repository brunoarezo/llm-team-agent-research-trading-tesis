import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (10, 120, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "z_stop": (2.0, 5.0, "float"),
    "hold_max": (10, 150, "int"),
}

_VENTANA_REGIMEN = 250
_PERCENTIL_MAX_REGIMEN = 0.90


def indicators(df_a, df_b, ventana_z, z_in, z_out, z_stop, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    # log-spread ~ log(eurchf) salvo constante (eurusd / usdchf)
    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = spread.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)
    desv_segura = desv.mask(desv == 0.0, np.nan)
    z = (spread - media) / desv_segura

    # rango percentil (causal) de la desviación dentro de su historia reciente,
    # para evitar entrar cuando la ventana está en pleno rompimiento de régimen
    min_periods_regimen = min(_VENTANA_REGIMEN, max(ventana_z, 30))

    def _rango_percentil(valores):
        actual = valores[-1]
        if np.isnan(actual):
            return np.nan
        validos = valores[~np.isnan(valores)]
        if validos.size == 0:
            return np.nan
        return float((validos <= actual).mean())

    desv_percentil = desv.rolling(
        window=_VENTANA_REGIMEN, min_periods=min_periods_regimen
    ).apply(_rango_percentil, raw=True)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["desv_percentil"] = desv_percentil
    return out


def generate_signals(df_a, df_b, ventana_z, z_in, z_out, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana_z, z_in, z_out, z_stop, hold_max)
    z = ind["z"]
    desv_percentil = ind["desv_percentil"]

    regimen_estable = (desv_percentil <= _PERCENTIL_MAX_REGIMEN).fillna(False)

    idx = z.index
    n = len(idx)
    z_vals = z.to_numpy()
    ok_vals = regimen_estable.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if estado != 0:
                barras_en_posicion += 1
            continue

        ok = bool(ok_vals[i])

        if estado == 0:
            if zi < -z_in and ok:
                estado = 1
                barras_en_posicion = 0
                entradas_largo[i] = True
            elif zi > z_in and ok:
                estado = -1
                barras_en_posicion = 0
                entradas_corto[i] = True

        elif estado == 1:
            barras_en_posicion += 1
            if zi > -z_out or zi < -z_stop or barras_en_posicion >= hold_max:
                estado = 0
                barras_en_posicion = 0
                salidas_largo[i] = True

        elif estado == -1:
            barras_en_posicion += 1
            if zi < z_out or zi > z_stop or barras_en_posicion >= hold_max:
                estado = 0
                barras_en_posicion = 0
                salidas_corto[i] = True

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto