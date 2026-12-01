import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
    "vol_lookback": (100, 750, "int"),
}


def _spread_ohlc(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]
    spread_close = np.log(a["close"]) + np.log(b["close"])
    spread_high = np.log(a["high"]) + np.log(b["high"])
    spread_low = np.log(a["low"]) + np.log(b["low"])
    return idx, spread_close, spread_high, spread_low


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_lookback):
    idx, spread, spread_high, spread_low = _spread_ohlc(df_a, df_b)

    prev_close = spread.shift(1)
    tr = pd.concat(
        [
            (spread_high - spread_low).abs(),
            (spread_high - prev_close).abs(),
            (spread_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(z_win, min_periods=z_win).mean()
    atr_median = atr.rolling(vol_lookback, min_periods=vol_lookback).median()
    vol_ok = atr > atr_median  # NaN > NaN / NaN > x evalua a False, sin lookahead

    spread_mean = spread.rolling(z_win, min_periods=z_win).mean()
    spread_std = spread.rolling(z_win, min_periods=z_win).std().replace(0.0, np.nan)
    zscore = (spread - spread_mean) / spread_std

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_lookback):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_lookback)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = ind["zscore"].to_numpy()
    vol_ok_vals = ind["vol_ok"].to_numpy()

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    for i in range(len(idx)):
        zi = z_vals[i]
        zi_valid = not np.isnan(zi)
        oki = bool(vol_ok_vals[i])

        if position == 0:
            if zi_valid and oki:
                if zi < -z_entry:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_entry:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = bars_in_pos >= hold_max
            if zi_valid and abs(zi) < z_exit:
                exit_now = True
            if exit_now:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto