import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ventana": (10, 100, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "mult_disp": (1.0, 3.0, "float"),
}


def indicators(df_a, df_b, n_ventana, z_entrada, z_stop, mult_disp):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    r_a = log_a - log_a.shift(n_ventana)
    r_b = log_b - log_b.shift(n_ventana)
    d = r_a - r_b

    media_d = d.rolling(n_ventana).mean()
    std_d = d.rolling(n_ventana).std()
    z = (d - media_d) / std_d

    disp_mediana = std_d.rolling(250, min_periods=50).median()
    ratio_disp = std_d / disp_mediana

    out = pd.DataFrame(
        {
            "r_a": r_a,
            "r_b": r_b,
            "d": d,
            "media_d": media_d,
            "std_d": std_d,
            "z": z,
            "disp_mediana": disp_mediana,
            "ratio_disp": ratio_disp,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_ventana, z_entrada, z_stop, mult_disp):
    ind = indicators(df_a, df_b, n_ventana, z_entrada, z_stop, mult_disp)

    z = ind["z"]
    z_prev = z.shift(1)
    filtro_ok = (ind["ratio_disp"] < mult_disp).fillna(False)

    entradas_largo = ((z < -z_entrada) & filtro_ok).fillna(False)
    entradas_corto = ((z > z_entrada) & filtro_ok).fillna(False)

    cruce_desde_abajo = (z_prev < 0) & (z >= 0)
    cruce_desde_arriba = (z_prev > 0) & (z <= 0)

    salidas_largo = (cruce_desde_abajo | (z < -z_stop)).fillna(False)
    salidas_corto = (cruce_desde_arriba | (z > z_stop)).fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto