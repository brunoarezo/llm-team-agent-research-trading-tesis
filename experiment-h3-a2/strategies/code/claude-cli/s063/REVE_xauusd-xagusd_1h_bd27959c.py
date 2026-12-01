import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "k_ret": (2, 40, "int"),
    "entrada_z": (1.0, 3.0, "float"),
    "salida_z": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _log_ret_k(close, k):
    log_close = np.log(close)
    return log_close - log_close.shift(k)


def indicators(df_a, df_b, ventana, k_ret, entrada_z, salida_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    ret_a = _log_ret_k(close_a, k_ret)
    ret_b = _log_ret_k(close_b, k_ret)

    d = ret_a - ret_b

    media = d.rolling(ventana, min_periods=ventana).mean()
    desv = d.rolling(ventana, min_periods=ventana).std()

    z = (d - media) / desv.replace(0.0, np.nan)

    lookback_vol = max(ventana * 3, 60)
    desv_mediana = desv.rolling(lookback_vol, min_periods=max(ventana, 20)).median()
    vol_max = 2.5
    regimen_ok = desv <= (vol_max * desv_mediana)

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["media_d"] = media
    out["desv_d"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["regimen_ok"] = regimen_ok
    return out


def generate_signals(df_a, df_b, ventana, k_ret, entrada_z, salida_z, hold_max):
    ind = indicators(df_a, df_b, ventana, k_ret, entrada_z, salida_z, hold_max)
    idx = ind.index

    z = ind["z"]
    regimen_ok = ind["regimen_ok"].fillna(False)
    valid = z.notna() & regimen_ok

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    valid_vals = valid.values

    for i in range(len(idx)):
        zi = z_vals[i]
        vi = valid_vals[i]

        if en_largo:
            barras_en_pos += 1
            salir = (not np.isnan(zi) and abs(zi) < salida_z) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
                continue

        if en_corto:
            barras_en_pos += 1
            salir = (not np.isnan(zi) and abs(zi) < salida_z) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
                continue

        if not en_largo and not en_corto and vi:
            if zi < -entrada_z:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi > entrada_z:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto