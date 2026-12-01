import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_len": (10, 120, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "barras_apertura": (1, 6, "int"),
}


def _session_info(df_a, df_b):
    idx = df_a.index
    dates = pd.Series(idx.date, index=idx)
    # posición de la barra dentro de su sesión (0 = primera barra del día)
    bar_in_session = dates.groupby(dates).cumcount()
    # id de sesión creciente (0, 1, 2, ...) para comparar "sesión siguiente"
    session_id = pd.Series(pd.factorize(dates.values)[0], index=idx)
    return bar_in_session, session_id


def indicators(df_a, df_b, z_len, z_entrada, z_salida, barras_apertura):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=z_len, min_periods=z_len).mean()
    desv = log_ratio.rolling(window=z_len, min_periods=z_len).std(ddof=0)
    zscore = (log_ratio - media) / desv.replace(0.0, np.nan)

    bar_in_session, session_id = _session_info(df_a, df_b)
    en_apertura = bar_in_session <= (barras_apertura - 1)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["bar_in_session"] = bar_in_session
    out["session_id"] = session_id
    out["en_apertura"] = en_apertura
    return out


def generate_signals(df_a, df_b, z_len, z_entrada, z_salida, barras_apertura):
    ind = indicators(df_a, df_b, z_len, z_entrada, z_salida, barras_apertura)
    zscore = ind["zscore"]
    en_apertura = ind["en_apertura"]
    session_id = ind["session_id"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    apertura_vals = en_apertura.to_numpy()
    session_vals = session_id.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread.
    estado = 0
    sesion_entrada = -1

    for i in range(n):
        z = z_vals[i]
        if np.isnan(z):
            continue

        if estado == 0:
            if apertura_vals[i] and z <= -z_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                sesion_entrada = session_vals[i]
            elif apertura_vals[i] and z >= z_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                sesion_entrada = session_vals[i]
        elif estado == 1:
            fin_ventana = session_vals[i] > sesion_entrada + 1
            if abs(z) <= z_salida or fin_ventana:
                salidas_largo.iloc[i] = True
                estado = 0
                sesion_entrada = -1
        elif estado == -1:
            fin_ventana = session_vals[i] > sesion_entrada + 1
            if abs(z) <= z_salida or fin_ventana:
                salidas_corto.iloc[i] = True
                estado = 0
                sesion_entrada = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto