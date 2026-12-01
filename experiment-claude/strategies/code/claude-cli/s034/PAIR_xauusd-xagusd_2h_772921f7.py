import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (50, 250, "int"),
    "z_in": (0.6, 2.6, "float"),
    "z_out": (0.05, 0.45, "float"),
    "z_stop": (2.5, 5.5, "float"),
    "max_barras": (20, 140, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, max_barras):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    desv_segura = desv.replace(0.0, np.nan)
    zscore = (spread - media) / desv_segura

    # Filtro de régimen: volatilidad realizada del spread (20 barras)
    # comparada de forma causal con su historia de 250 barras.
    vol_ventana = 20
    vol_historia = 250
    spread_ret = spread.diff()
    vol_realizada = spread_ret.rolling(vol_ventana, min_periods=vol_ventana).std()

    def _percentil_causal(arr):
        actual = arr[-1]
        if np.isnan(actual):
            return np.nan
        return np.mean(arr <= actual)

    vol_percentil = vol_realizada.rolling(
        vol_historia, min_periods=vol_historia
    ).apply(_percentil_causal, raw=True)

    vol_ok = vol_percentil <= 0.90

    df = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "zscore": zscore,
            "vol_realizada": vol_realizada,
            "vol_percentil": vol_percentil,
            "vol_ok": vol_ok,
        },
        index=df_a.index,
    )
    return df


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, max_barras):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop, max_barras)
    z = ind["zscore"]
    vol_ok = ind["vol_ok"]

    idx = z.index
    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue
        vol_permite = bool(vol_ok_vals[i]) if not pd.isna(vol_ok_vals[i]) else False

        if posicion == 0:
            if zi < -z_in and vol_permite:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_in and vol_permite:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -z_out or abs(zi) > z_stop or barras_en_posicion >= max_barras:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= z_out or abs(zi) > z_stop or barras_en_posicion >= max_barras:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto