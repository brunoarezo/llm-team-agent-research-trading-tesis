import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "z_n": (20, 150, "int"),
    "entry_z": (1.2, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (2.5, 5.0, "float"),
}


def _spread_and_z(df_a, df_b, lookback, z_n):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    ret_a = np.log(close_a / close_a.shift(lookback))
    ret_b = np.log(close_b / close_b.shift(lookback))
    spread = ret_a - ret_b

    spread_std = spread.rolling(window=z_n, min_periods=z_n).std()
    z = spread / spread_std

    return spread, spread_std, z


def indicators(df_a, df_b, lookback, z_n, entry_z, exit_z, stop_z):
    spread, spread_std, z = _spread_and_z(df_a, df_b, lookback, z_n)
    spread_diff = spread.diff()

    out = pd.DataFrame({
        "spread": spread,
        "spread_std": spread_std,
        "z": z,
        "spread_diff": spread_diff,
    })
    return out


def generate_signals(df_a, df_b, lookback, z_n, entry_z, exit_z, stop_z):
    spread, spread_std, z = _spread_and_z(df_a, df_b, lookback, z_n)
    spread_diff = spread.diff()

    valid = z.notna() & spread_diff.notna()

    # Largo el spread: spread barato (z muy negativo) y dejando de ampliarse
    # (empieza a subir de nuevo, es decir el spread crece: spread_diff > 0)
    entries_long = valid & (z < -entry_z) & (spread_diff > 0)

    # Corto el spread: spread caro (z muy positivo) y dejando de ampliarse
    # hacia arriba (spread_diff < 0)
    entries_short = valid & (z > entry_z) & (spread_diff < 0)

    # Salidas por reversión al equilibrio o por stop (dislocación idiosincrática)
    exits_long = valid & ((z > -exit_z) | (z < -stop_z))
    exits_short = valid & ((z < exit_z) | (z > stop_z))

    # Asegurar exclusividad mutua entre entradas largo/corto
    conflict = entries_long & entries_short
    entries_long = entries_long & ~conflict
    entries_short = entries_short & ~conflict

    entries_long = entries_long.fillna(False)
    exits_long = exits_long.fillna(False)
    entries_short = entries_short.fillna(False)
    exits_short = exits_short.fillna(False)

    return entries_long, exits_long, entries_short, exits_short