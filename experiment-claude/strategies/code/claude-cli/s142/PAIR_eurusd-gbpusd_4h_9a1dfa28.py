import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
    "regime_lookback": (100, 400, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max, regime_lookback):
    # df_a = eurusd, df_b = gbpusd
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Spread log-ratio eurusd/gbpusd (~ eurgbp), anclado por diferencial BCE-BoE
    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - spread_mean) / spread_std

    # Filtro de régimen de rango: ATR14/close de eurusd, suavizado 10 barras,
    # comparado contra su propia mediana móvil de las últimas regime_lookback barras.
    high_a = df_a["high"]
    low_a = df_a["low"]
    prev_close_a = close_a.shift(1)
    tr = pd.concat(
        [
            high_a - low_a,
            (high_a - prev_close_a).abs(),
            (low_a - prev_close_a).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()
    atr_ratio_raw = atr14 / close_a
    atr_ratio = atr_ratio_raw.rolling(10, min_periods=10).mean()
    atr_ratio_median = atr_ratio.rolling(
        regime_lookback, min_periods=regime_lookback
    ).median()
    regime_ok = atr_ratio > atr_ratio_median

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "z": z,
            "atr14": atr14,
            "atr_ratio": atr_ratio,
            "atr_ratio_median": atr_ratio_median,
            "regime_ok": regime_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max, regime_lookback):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max, regime_lookback)
    z = ind["z"]
    regime_ok = ind["regime_ok"]

    n = len(z)
    idx = z.index
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    regime_vals = regime_ok.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        regime_i = regime_vals[i]

        if position == 0:
            if pd.notna(zi) and pd.notna(regime_i) and bool(regime_i):
                if zi <= -z_entry:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi >= z_entry:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_by_z = pd.notna(zi) and abs(zi) <= z_exit
            exit_by_time = bars_in_pos >= hold_max
            if exit_by_z or exit_by_time:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short