import pandas as pd
import numpy as np

PARAM_SPACE = {
    "acum_win": (4, 24, "int"),
    "vol_win": (10, 60, "int"),
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "act_win": (10, 60, "int"),
}


def _norm_returns(df, acum_win, vol_win):
    log_ret = np.log(df["close"]).diff()
    acum = log_ret.rolling(acum_win, min_periods=acum_win).sum()
    vol = log_ret.rolling(vol_win, min_periods=vol_win).std()
    r = acum / vol
    return r.replace([np.inf, -np.inf], np.nan)


def indicators(df_a, df_b, acum_win, vol_win, z_win, z_in, act_win):
    r_a = _norm_returns(df_a, acum_win, vol_win)
    r_b = _norm_returns(df_b, acum_win, vol_win)

    d = r_a - r_b
    media_d = d.rolling(z_win, min_periods=z_win).mean()
    desv_d = d.rolling(z_win, min_periods=z_win).std()
    z = (d - media_d) / desv_d
    z = z.replace([np.inf, -np.inf], np.nan)
    z_prev = z.shift(1)

    med_vol_a = df_a["volume"].rolling(act_win, min_periods=act_win).median()
    med_vol_b = df_b["volume"].rolling(act_win, min_periods=act_win).median()
    activo = (df_a["volume"] > med_vol_a) & (df_b["volume"] > med_vol_b)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["media_d"] = media_d
    out["desv_d"] = desv_d
    out["z"] = z
    out["z_prev"] = z_prev
    out["activo"] = activo
    return out


def generate_signals(df_a, df_b, acum_win, vol_win, z_win, z_in, act_win):
    ind = indicators(df_a, df_b, acum_win, vol_win, z_win, z_in, act_win)
    z = ind["z"]
    z_prev = ind["z_prev"]
    activo = ind["activo"]

    validos = z.notna() & z_prev.notna()

    barato = (z < -z_in) & (z_prev <= z) & activo & validos
    caro = (z > z_in) & (z_prev >= z) & activo & validos

    entradas_largo = barato & ~caro
    entradas_corto = caro & ~barato

    cruce_cero = ((z >= 0) & (z_prev < 0)) | ((z <= 0) & (z_prev > 0))
    salida_por_cruce = cruce_cero & validos

    salidas_largo = salida_por_cruce.copy()
    salidas_corto = salida_por_cruce.copy()

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto