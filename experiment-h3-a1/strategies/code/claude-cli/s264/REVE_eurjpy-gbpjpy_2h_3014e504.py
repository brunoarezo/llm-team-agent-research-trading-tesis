import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (300, 800, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 0.5, "float"),
    "coh_n": (3, 20, "int"),
    "k_mov": (0.2, 2.0, "float"),
}


def _spread_y_z(df_a, df_b, z_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b
    media = s.rolling(window=z_n, min_periods=z_n).mean()
    desv = s.rolling(window=z_n, min_periods=z_n).std()
    z = (s - media) / desv
    return log_a, log_b, s, media, desv, z


def indicators(df_a, df_b, z_n, z_entrada, z_salida, coh_n, k_mov):
    log_a, log_b, s, media, desv, z = _spread_y_z(df_a, df_b, z_n)

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    ret_a_win = ret_a.rolling(window=coh_n, min_periods=coh_n).sum()
    ret_b_win = ret_b.rolling(window=coh_n, min_periods=coh_n).sum()

    std_a = ret_a.rolling(window=coh_n, min_periods=coh_n).std()
    std_b = ret_b.rolling(window=coh_n, min_periods=coh_n).std()

    mismo_signo = (np.sign(ret_a_win) == np.sign(ret_b_win)) & (np.sign(ret_a_win) != 0)
    umbral_a = k_mov * std_a
    umbral_b = k_mov * std_b
    supera_umbral = (ret_a_win.abs() > umbral_a) & (ret_b_win.abs() > umbral_b)

    coherencia_yen = (mismo_signo & supera_umbral).fillna(False)

    df = pd.DataFrame(index=df_a.index)
    df["log_eurjpy"] = log_a
    df["log_gbpjpy"] = log_b
    df["spread"] = s
    df["media_spread"] = media
    df["desv_spread"] = desv
    df["z"] = z
    df["ret_eurjpy_ventana"] = ret_a_win
    df["ret_gbpjpy_ventana"] = ret_b_win
    df["std_ret_eurjpy"] = std_a
    df["std_ret_gbpjpy"] = std_b
    df["coherencia_yen"] = coherencia_yen

    return df


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, coh_n, k_mov):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, coh_n, k_mov)

    z = ind["z"]
    coherencia = ind["coherencia_yen"]
    valido = z.notna() & coherencia

    entradas_largo = valido & (z < -z_entrada)
    entradas_corto = valido & (z > z_entrada)

    dentro_banda = z.abs() < z_salida
    salidas_largo = dentro_banda.fillna(False)
    salidas_corto = dentro_banda.fillna(False)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto