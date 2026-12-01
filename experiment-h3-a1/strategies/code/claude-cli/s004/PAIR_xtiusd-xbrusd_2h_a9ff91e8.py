import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_len": (3, 21, "int"),      # barras para el retorno logarítmico acumulado
    "z_len": (10, 90, "int"),       # ventana para media/desviación del spread de retornos
    "z_in": (1.0, 3.0, "float"),    # umbral de entrada del z-score
    "z_out": (0.1, 1.0, "float"),   # umbral de salida (z-score cerca de cero)
    "hold_max": (10, 90, "int"),    # barras máximas en posición (salida de seguridad)
}


def _spread_frame(df_a, df_b, ret_len, z_len):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ret_a = np.log(close_a).diff()
    log_ret_b = np.log(close_b).diff()

    cum_ret_a = log_ret_a.rolling(ret_len).sum()
    cum_ret_b = log_ret_b.rolling(ret_len).sum()

    spread_ret = cum_ret_a - cum_ret_b
    spread_mean = spread_ret.rolling(z_len).mean()
    spread_std = spread_ret.rolling(z_len).std()
    zscore = (spread_ret - spread_mean) / spread_std.replace(0.0, np.nan)

    # Sesión europea/americana (UTC, aprox 07:00-21:00). Excluye la franja
    # asiática (21:00-07:00 UTC) donde ambos crudos cotizan con poca
    # profundidad y el spread es ruido de cotización, no desacople real.
    hour = pd.Series(idx.hour, index=idx)
    session_ok = (hour >= 7) & (hour < 21)

    out = pd.DataFrame(
        {
            "cum_ret_a": cum_ret_a,
            "cum_ret_b": cum_ret_b,
            "spread_ret": spread_ret,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "session_ok": session_ok,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ret_len, z_len, z_in, z_out, hold_max):
    return _spread_frame(df_a, df_b, ret_len, z_len)


def generate_signals(df_a, df_b, ret_len, z_len, z_in, z_out, hold_max):
    ind = _spread_frame(df_a, df_b, ret_len, z_len)
    idx = ind.index

    z = ind["zscore"].to_numpy()
    session_ok = ind["session_ok"].to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if session_ok[i] and zi < -z_in:
                entradas_largo[i] = True
                position = 1
                entry_bar = i
            elif session_ok[i] and zi > z_in:
                entradas_corto[i] = True
                position = -1
                entry_bar = i
        elif position == 1:
            bars_held = i - entry_bar
            if zi > -z_out or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                entry_bar = -1
        elif position == -1:
            bars_held = i - entry_bar
            if zi < z_out or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                entry_bar = -1

    entradas_largo = pd.Series(entradas_largo, index=idx).reindex(df_a.index, fill_value=False)
    salidas_largo = pd.Series(salidas_largo, index=idx).reindex(df_a.index, fill_value=False)
    entradas_corto = pd.Series(entradas_corto, index=idx).reindex(df_a.index, fill_value=False)
    salidas_corto = pd.Series(salidas_corto, index=idx).reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto