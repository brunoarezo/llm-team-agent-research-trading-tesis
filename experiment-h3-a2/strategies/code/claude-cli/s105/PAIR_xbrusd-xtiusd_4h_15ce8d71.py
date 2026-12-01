import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (5, 40, "int"),
    "ventana_z": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_ret, ventana_z, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    rB = np.log(close_a / close_a.shift(n_ret))
    rT = np.log(close_b / close_b.shift(n_ret))

    d = rB - rT
    media_d = d.rolling(ventana_z).mean()
    std_d = d.rolling(ventana_z).std()
    z = (d - media_d) / std_d

    out = pd.DataFrame(
        {
            "rB": rB,
            "rT": rT,
            "d": d,
            "media_d": media_d,
            "std_d": std_d,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_ret, ventana_z, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, n_ret, ventana_z, umbral_entrada, umbral_salida, hold_max)

    z = ind["z"].to_numpy(dtype=float, copy=True)
    n = z.shape[0]

    cond_long_raw = z < -umbral_entrada
    cond_short_raw = z > umbral_entrada
    cond_exit_z = np.abs(z) < umbral_salida

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if position == 0:
            prev_long_raw = cond_long_raw[i - 1] if i > 0 else False
            prev_short_raw = cond_short_raw[i - 1] if i > 0 else False

            if cond_long_raw[i] and not prev_long_raw:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif cond_short_raw[i] and not prev_short_raw:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if cond_exit_z[i] or bars_in_pos >= hold_max:
                    exits_long[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if cond_exit_z[i] or bars_in_pos >= hold_max:
                    exits_short[i] = True
                    position = 0
                    bars_in_pos = 0

    idx = ind.index
    entries_long_s = pd.Series(entries_long, index=idx)
    exits_long_s = pd.Series(exits_long, index=idx)
    entries_short_s = pd.Series(entries_short, index=idx)
    exits_short_s = pd.Series(exits_short, index=idx)

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s