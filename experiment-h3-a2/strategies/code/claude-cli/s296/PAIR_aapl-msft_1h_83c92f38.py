import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ma_a = log_a.rolling(ventana).mean()
    ma_b = log_b.rolling(ventana).mean()

    norm_a = log_a - ma_a
    norm_b = log_b - ma_b

    spread = norm_a - norm_b

    spread_mean = spread.rolling(ventana).mean().shift(1)
    spread_std = spread.rolling(ventana).std().shift(1)

    z_spread = (spread - spread_mean) / spread_std.replace(0, np.nan)

    session_date = pd.Series(df_a.index.date, index=df_a.index)
    is_first_bar = session_date.ne(session_date.shift(1))

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z_spread"] = z_spread
    out["is_first_bar"] = is_first_bar

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida)

    z = ind["z_spread"]
    not_first_bar = ~ind["is_first_bar"]
    valid = z.notna()

    entradas_largo = (z < -z_entrada) & not_first_bar & valid
    entradas_corto = (z > z_entrada) & not_first_bar & valid

    dentro_banda = z.abs() < z_salida
    salidas_largo = dentro_banda & valid
    salidas_corto = dentro_banda & valid

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto