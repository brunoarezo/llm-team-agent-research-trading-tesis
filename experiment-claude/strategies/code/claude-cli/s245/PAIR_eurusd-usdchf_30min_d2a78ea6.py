import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (8, 60, "int"),
    "z_n": (40, 300, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}

_VOL_WINDOW = 500
_VOL_QUANTILE = 0.20
_FORCE_EXIT_Z = 4.0


def indicators(df_a, df_b, ma_n, z_n, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Medias móviles de normalización (solo pasado, trailing)
    ma_a = close_a.rolling(ma_n, min_periods=ma_n).mean()
    ma_b = close_b.rolling(ma_n, min_periods=ma_n).mean()

    log_a = np.log(close_a / ma_a)
    log_b = np.log(close_b / ma_b)

    # Spread sintético euro-franco (ambas patas cortas de USD)
    spread = log_a + log_b

    spread_mean = spread.rolling(z_n, min_periods=z_n).mean()
    spread_std = spread.rolling(z_n, min_periods=z_n).std()

    z = (spread - spread_mean) / spread_std

    # Filtro de volatilidad mínima: desvest debe superar su propio
    # percentil 20 de las últimas _VOL_WINDOW barras (evita disparar en calma)
    min_periods_vol = min(100, _VOL_WINDOW)
    vol_p20 = spread_std.rolling(_VOL_WINDOW, min_periods=min_periods_vol).quantile(
        _VOL_QUANTILE
    )
    vol_filter = spread_std > vol_p20

    out = pd.DataFrame(
        {
            "close_a": close_a,
            "close_b": close_b,
            "ma_a": ma_a,
            "ma_b": ma_b,
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "z": z,
            "vol_p20": vol_p20,
            "vol_filter": vol_filter,
        },
        index=close_a.index,
    )
    return out


def generate_signals(df_a, df_b, ma_n, z_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ma_n, z_n, z_in, z_out, hold_max)

    idx = ind.index
    z_vals = ind["z"].to_numpy()
    vol_vals = ind["vol_filter"].to_numpy()

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if vi and zi < -z_in:
                entries_long[i] = True
                position = 1
                bars_in_trade = 0
            elif vi and zi > z_in:
                entries_short[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            revert_exit = abs(zi) < z_out
            time_exit = bars_in_trade >= hold_max
            force_exit = abs(zi) > _FORCE_EXIT_Z

            if position == 1 and (revert_exit or time_exit or force_exit):
                exits_long[i] = True
                position = 0
                bars_in_trade = 0
            elif position == -1 and (revert_exit or time_exit or force_exit):
                exits_short[i] = True
                position = 0
                bars_in_trade = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short