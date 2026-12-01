import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (50, 300, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "vol_window": (10, 100, "int"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, z_window, entry_z, exit_z, vol_window, hold_max):
    # df_a = eurusd, df_b = usdjpy (según orden de "Instrumentos" del contrato)
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    # Retorno logarítmico de cada pata. Para usdjpy invertimos el signo:
    # así la pata queda expresada como "fuerza del yen frente al dólar",
    # comparable con la fuerza del euro frente al dólar (retorno de eurusd).
    ret_a = np.log(close_a / close_a.shift(1))
    ret_b_inv = -np.log(close_b / close_b.shift(1))

    # Retornos acumulados normalizados (arrancan en 0) de cada pata.
    cum_a = ret_a.cumsum()
    cum_b_inv = ret_b_inv.cumsum()

    # Spread = eur fuerte/débil relativo al yen (ambos frente al dólar).
    spread = cum_a - cum_b_inv

    spread_mean = spread.rolling(window=z_window, min_periods=z_window).mean()
    spread_std = spread.rolling(window=z_window, min_periods=z_window).std()
    zscore = (spread - spread_mean) / spread_std

    # Volatilidad realizada del spread y su mediana histórica causal
    # (solo usa datos hasta la barra actual, nunca futuros).
    spread_chg = spread.diff()
    realized_vol = spread_chg.rolling(window=vol_window, min_periods=vol_window).std()
    vol_median_hist = realized_vol.expanding(min_periods=vol_window).median()
    low_vol_regime = realized_vol < vol_median_hist

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b_inv": ret_b_inv,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "realized_vol": realized_vol,
            "vol_median_hist": vol_median_hist,
            "low_vol_regime": low_vol_regime,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_window, entry_z, exit_z, vol_window, hold_max):
    ind = indicators(df_a, df_b, z_window, entry_z, exit_z, vol_window, hold_max)
    idx = ind.index
    zscore = ind["zscore"]
    low_vol = ind["low_vol_regime"]

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = largo spread (largo EUR / largo JPY), -1 = corto spread
    bars_in_pos = 0

    for i in range(len(idx)):
        z_i = zscore.iloc[i]
        vol_ok = low_vol.iloc[i]

        if pd.isna(z_i) or pd.isna(vol_ok):
            continue

        if position == 0:
            if z_i < -entry_z and bool(vol_ok):
                position = 1
                bars_in_pos = 0
                long_entries.iloc[i] = True
            elif z_i > entry_z and bool(vol_ok):
                position = -1
                bars_in_pos = 0
                short_entries.iloc[i] = True
        else:
            bars_in_pos += 1
            exit_now = (abs(z_i) < exit_z) or (bars_in_pos >= hold_max)
            if position == 1 and exit_now:
                long_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and exit_now:
                short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits