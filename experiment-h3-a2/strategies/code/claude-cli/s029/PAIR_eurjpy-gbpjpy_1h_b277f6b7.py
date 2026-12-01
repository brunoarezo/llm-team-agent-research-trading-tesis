import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_stop):
    idx = df_a.index

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - spread_mean) / spread_std
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    hour = pd.Series(idx.hour, index=idx)
    is_asian = (hour >= 0) & (hour < 8)
    exit_time = hour >= 12

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["hour"] = hour
    out["is_asian"] = is_asian
    out["exit_time"] = exit_time
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_stop):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_stop)
    idx = ind.index

    z = ind["zscore"]
    z_prev = z.shift(1)
    is_asian = ind["is_asian"]
    exit_time = ind["exit_time"]

    z_valid = z.notna() & z_prev.notna()

    cross_up = z_valid & (z_prev < 0) & (z >= 0)
    cross_down = z_valid & (z_prev > 0) & (z <= 0)

    cond_entry_long = is_asian & z.notna() & (z < -z_entrada) & (z >= -z_stop)
    cond_entry_short = is_asian & z.notna() & (z > z_entrada) & (z <= z_stop)
    cond_stop_long = z.notna() & (z < -z_stop)
    cond_stop_short = z.notna() & (z > z_stop)
    cond_exit_time_long = exit_time & z.notna() & (z < 0)
    cond_exit_time_short = exit_time & z.notna() & (z >= 0)

    # Prioridad estricta: cada barra cae en una única categoria, lo que
    # garantiza la exclusividad mutua de las cuatro series de salida.
    conditions = [
        cond_entry_long,
        cond_entry_short,
        cond_stop_long,
        cond_stop_short,
        cross_up,
        cross_down,
        cond_exit_time_long,
        cond_exit_time_short,
    ]
    choices = [
        "entry_long",
        "entry_short",
        "exit_long",
        "exit_short",
        "exit_long",
        "exit_short",
        "exit_long",
        "exit_short",
    ]

    action = np.select(conditions, choices, default="none")
    action = pd.Series(action, index=idx)

    entradas_largo = action == "entry_long"
    entradas_corto = action == "entry_short"
    salidas_largo = action == "exit_long"
    salidas_corto = action == "exit_short"

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto