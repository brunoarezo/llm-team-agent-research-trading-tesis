import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "min_cross": (1, 10, "int"),
    "hold_max": (5, 60, "int"),
}


def _align(df_a, df_b):
    common_index = df_a.index.intersection(df_b.index).sort_values()
    return df_a.loc[common_index], df_b.loc[common_index]


def _compute(df_a, df_b, ventana, entry_z, exit_z, min_cross, hold_max):
    a, b = _align(df_a, df_b)

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desvio

    # Marca de cruce: el residuo (spread - media) cambia de signo respecto a la barra anterior.
    residuo = spread - media
    residuo_prev = residuo.shift(1)
    cruce = (residuo * residuo_prev) < 0
    cruce = cruce.fillna(False)

    cruces = cruce.rolling(window=ventana, min_periods=ventana).sum()

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desvio": desvio,
            "zscore": zscore,
            "cruces": cruces,
        },
        index=spread.index,
    )

    entry_cond_largo = (zscore < -entry_z) & (cruces >= min_cross)
    entry_cond_corto = (zscore > entry_z) & (cruces >= min_cross)
    exit_cond_z = zscore.abs() < exit_z

    out["entry_cond_largo"] = entry_cond_largo.fillna(False)
    out["entry_cond_corto"] = entry_cond_corto.fillna(False)
    out["exit_cond_z"] = exit_cond_z.fillna(False)

    return out


def indicators(df_a, df_b, ventana, entry_z, exit_z, min_cross, hold_max):
    out = _compute(df_a, df_b, ventana, entry_z, exit_z, min_cross, hold_max)
    return out[["spread", "media", "desvio", "zscore", "cruces"]]


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, min_cross, hold_max):
    calc = _compute(df_a, df_b, ventana, entry_z, exit_z, min_cross, hold_max)
    idx = calc.index
    n = len(idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    zscore_valid = calc["zscore"].notna().to_numpy()
    cruces_valid = calc["cruces"].notna().to_numpy()
    long_cond = calc["entry_cond_largo"].to_numpy()
    short_cond = calc["entry_cond_corto"].to_numpy()
    exit_cond_z = calc["exit_cond_z"].to_numpy()

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        if not (zscore_valid[i] and cruces_valid[i]):
            continue

        if state == 0:
            if long_cond[i]:
                entries_long[i] = True
                state = 1
                bars_in_pos = 0
            elif short_cond[i]:
                entries_short[i] = True
                state = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir = exit_cond_z[i] or bars_in_pos >= hold_max
            if state == 1 and salir:
                exits_long[i] = True
                state = 0
                bars_in_pos = 0
            elif state == -1 and salir:
                exits_short[i] = True
                state = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto