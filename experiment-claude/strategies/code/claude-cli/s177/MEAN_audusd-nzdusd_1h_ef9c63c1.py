import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_ancla": (15, 23, "int"),      # hora UTC del cierre de NY (libro profundo) usada como ancla diaria
    "horas_ventana": (3, 11, "int"),    # nº de barras horarias tras el ancla que forman la ventana Asia delgada
    "vol_n": (10, 60, "int"),           # barras para estimar la volatilidad horaria de r = log(a)-log(b)
    "entry_z": (1.0, 3.0, "float"),     # z-score mínimo para considerar el spread dislocado
    "stop_z": (2.0, 5.0, "float"),      # z-score a partir del cual se asume repreciado real y se corta
}


def _prepare(df_a, df_b, hora_ancla, horas_ventana, vol_n):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    r = np.log(close_a) - np.log(close_b)
    dr = r.diff()
    vol = dr.rolling(vol_n, min_periods=vol_n).std()

    horas = pd.Series(idx.hour, index=idx)
    es_ancla = (horas == hora_ancla)

    # id de "día operativo": se incrementa en cada barra ancla
    grupo = es_ancla.astype(int).cumsum()
    # barras transcurridas desde el ancla (la propia barra ancla vale 0)
    bars_since = grupo.groupby(grupo).cumcount()
    bars_since = pd.Series(bars_since.values, index=idx)
    # si aún no ha aparecido ningún ancla, invalidar
    bars_since = bars_since.where(grupo > 0)

    a = r.where(es_ancla).ffill()
    a = a.where(grupo > 0)  # nada de ancla antes de la primera ocurrencia

    d = r - a

    denom = vol * np.sqrt(bars_since.where(bars_since > 0))
    z = d / denom
    z = z.where((bars_since > 0) & (denom > 0))

    en_ventana = (bars_since >= 1) & (bars_since <= horas_ventana)
    fin_ventana = (bars_since == (horas_ventana + 1))

    out = pd.DataFrame(
        {
            "r": r,
            "a": a,
            "d": d,
            "vol": vol,
            "bars_since_anchor": bars_since,
            "z": z,
            "en_ventana": en_ventana,
            "fin_ventana": fin_ventana,
        },
        index=idx,
    )
    return out.reindex(df_a.index)


def indicators(df_a, df_b, hora_ancla, horas_ventana, vol_n, entry_z, stop_z):
    df = _prepare(df_a, df_b, hora_ancla, horas_ventana, vol_n)
    exit_z = 0.3 * entry_z
    df["entry_z"] = entry_z
    df["exit_z"] = exit_z
    df["stop_z"] = stop_z
    return df


def generate_signals(df_a, df_b, hora_ancla, horas_ventana, vol_n, entry_z, stop_z):
    df = _prepare(df_a, df_b, hora_ancla, horas_ventana, vol_n)
    z = df["z"]
    en_ventana = df["en_ventana"].fillna(False)
    fin_ventana = df["fin_ventana"].fillna(False)

    exit_z = 0.3 * entry_z

    z_valid = z.notna()

    entradas_largo = en_ventana & z_valid & (z < -entry_z)
    entradas_corto = en_ventana & z_valid & (z > entry_z)

    salidas_largo = fin_ventana | (z_valid & (z > -exit_z)) | (z_valid & (z < -stop_z))
    salidas_corto = fin_ventana | (z_valid & (z < exit_z)) | (z_valid & (z > stop_z))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # exclusividad estricta largo/corto en la misma barra
    conflicto_entrada = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto_entrada
    entradas_corto = entradas_corto & ~conflicto_entrada

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto