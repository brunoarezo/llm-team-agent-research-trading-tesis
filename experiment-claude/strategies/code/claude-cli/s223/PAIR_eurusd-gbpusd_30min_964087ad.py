import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "vol_pct": (0.5, 0.95, "float"),
}


def _core(df_a, df_b, z_n, vol_pct):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = (log_a - log_b).reindex(df_a.index)

    media = r.rolling(z_n, min_periods=z_n).mean()
    desv = r.rolling(z_n, min_periods=z_n).std(ddof=0)
    z = (r - media) / desv.replace(0.0, np.nan)

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    diff_ret = ret_a - ret_b
    vol_reciente = diff_ret.rolling(z_n, min_periods=z_n).std(ddof=0)

    # Percentil expansivo (solo pasado) de la volatilidad reciente, sin usar
    # información futura: en cada barra se compara contra el historial hasta esa barra.
    vol_percentil = vol_reciente.expanding(min_periods=z_n).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    return r, media, desv, z, vol_reciente, vol_percentil


def indicators(df_a, df_b, z_n, z_in, z_out, hold_max, vol_pct):
    r, media, desv, z, vol_reciente, vol_percentil = _core(df_a, df_b, z_n, vol_pct)

    out = pd.DataFrame(index=df_a.index)
    out["spread_log"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_reciente"] = vol_reciente
    out["vol_percentil"] = vol_percentil
    out["filtro_regimen_ok"] = vol_percentil < vol_pct
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, hold_max, vol_pct):
    r, media, desv, z, vol_reciente, vol_percentil = _core(df_a, df_b, z_n, vol_pct)

    idx = df_a.index
    n = len(idx)

    filtro_ok = (vol_percentil < vol_pct).fillna(False)
    z_valid = z.fillna(0.0)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_stop = z_in + 1.5  # umbral de ruptura de relación, por encima de z_in

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_arr = z_valid.to_numpy()
    filtro_arr = filtro_ok.to_numpy()
    z_isna = z.isna().to_numpy()

    for i in range(n):
        zi = z_arr[i]
        ok = filtro_arr[i] and not z_isna[i]

        if posicion == 0:
            if ok and zi < -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif ok and zi > z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max or abs(zi) > z_stop:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max or abs(zi) > z_stop:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto