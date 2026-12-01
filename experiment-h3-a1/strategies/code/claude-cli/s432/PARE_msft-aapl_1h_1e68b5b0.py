import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_len": (40, 500, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.0, 0.75, "float"),
    "drift_len": (5, 30, "int"),
    "jump_frac": (0.35, 0.9, "float"),
}


def _spread_and_z(df_a, df_b, z_len):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    s = log_a - log_b

    mean_s = s.rolling(window=z_len, min_periods=z_len).mean()
    std_s = s.rolling(window=z_len, min_periods=z_len).std(ddof=0)

    z = (s - mean_s) / std_s.replace(0.0, np.nan)

    return s, mean_s, std_s, z


def indicators(df_a, df_b, z_len, z_in, z_out, drift_len, jump_frac):
    s, mean_s, std_s, z = _spread_and_z(df_a, df_b, z_len)

    # cambio barra a barra del spread (usa solo datos cerrados, sin look-ahead)
    ds = s.diff()

    # máximo cambio absoluto en una sola barra dentro de la ventana de drift
    max_abs_step = ds.abs().rolling(window=drift_len, min_periods=drift_len).max()

    # movimiento acumulado total del spread en la ventana de drift (puede cancelarse si hay idas y vueltas)
    total_move = s.diff(drift_len).abs()

    # fracción que una sola barra aportó al movimiento acumulado total
    jump_ratio = max_abs_step / total_move.replace(0.0, np.nan)

    gradual = jump_ratio <= jump_frac

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["mean_spread"] = mean_s
    out["std_spread"] = std_s
    out["z"] = z
    out["max_abs_step"] = max_abs_step
    out["total_move"] = total_move
    out["jump_ratio"] = jump_ratio
    out["gradual"] = gradual

    return out


def generate_signals(df_a, df_b, z_len, z_in, z_out, drift_len, jump_frac):
    ind = indicators(df_a, df_b, z_len, z_in, z_out, drift_len, jump_frac)

    z = ind["z"]
    gradual = ind["gradual"].fillna(False)

    valid = z.notna() & ind["jump_ratio"].notna()

    long_entries = valid & gradual & (z < -z_in)
    short_entries = valid & gradual & (z > z_in)

    # las salidas no requieren el filtro de gradualidad: cuando el z vuelve
    # al centro, se cierra sin condiciones adicionales
    long_exits = z.notna() & (z >= -z_out)
    short_exits = z.notna() & (z <= z_out)

    # exclusividad estricta entre las cuatro señales en la misma barra
    long_entries = long_entries & ~short_entries
    short_entries = short_entries & ~long_entries

    long_exits = long_exits & ~long_entries
    short_exits = short_exits & ~short_entries

    long_entries = long_entries.fillna(False)
    long_exits = long_exits.fillna(False)
    short_entries = short_entries.fillna(False)
    short_exits = short_exits.fillna(False)

    return long_entries, long_exits, short_entries, short_exits