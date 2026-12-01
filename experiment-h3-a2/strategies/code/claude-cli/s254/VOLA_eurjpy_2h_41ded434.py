import numpy as np
import pandas as pd

PARAM_SPACE = {
    "bb_n": (10, 40, "int"),          # periodo de la banda de Bollinger / media móvil
    "pct_squeeze": (0.05, 0.50, "float"),  # percentil máximo de ancho de banda para considerar "squeeze"
    "hold_max": (5, 60, "int"),       # barras máximas en posición
    "k_stop": (1.0, 4.0, "float"),    # multiplicador de ATR para el stop
}

_LOOKBACK_PCTILE = 200  # ventana fija para el percentil del ancho de banda (no es parámetro libre)
_ATR_N = 14             # ATR fijo a 14 según especificación


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _rolling_pctile_rank(series, window):
    def _rank(x):
        last = x[-1]
        if np.isnan(last):
            return np.nan
        valid = x[~np.isnan(x)]
        if valid.size == 0:
            return np.nan
        return (valid <= last).mean()

    return series.rolling(window, min_periods=max(10, window // 4)).apply(_rank, raw=True)


def indicators(df, bb_n, pct_squeeze, hold_max, k_stop):
    close = df["close"]

    bb_mid = close.rolling(bb_n, min_periods=bb_n).mean()
    bb_std = close.rolling(bb_n, min_periods=bb_n).std()
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_width = (bb_upper - bb_lower) / bb_mid

    bb_width_pctile = _rolling_pctile_rank(bb_width, _LOOKBACK_PCTILE)

    tr = _true_range(df)
    atr = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()

    out = pd.DataFrame(
        {
            "bb_mid": bb_mid,
            "bb_upper": bb_upper,
            "bb_lower": bb_lower,
            "bb_width": bb_width,
            "bb_width_pctile": bb_width_pctile,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, bb_n, pct_squeeze, hold_max, k_stop):
    ind = indicators(df, bb_n, pct_squeeze, hold_max, k_stop)

    close = df["close"]
    bb_mid = ind["bb_mid"]
    bb_upper = ind["bb_upper"]
    atr = ind["atr"]

    # Compresión medida en la barra anterior a la de expansión, para no usar
    # el propio ensanchamiento de la barra de ruptura como evidencia de squeeze.
    squeeze_prev = ind["bb_width_pctile"].shift(1) <= pct_squeeze
    squeeze_prev = squeeze_prev.fillna(False)

    expansion = close > bb_upper
    above_mid = close > bb_mid

    entry_signal = (squeeze_prev & expansion & above_mid).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    bb_mid_vals = bb_mid.values
    atr_vals = atr.values
    entry_signal_vals = entry_signal.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i] and not np.isnan(atr_vals[i]):
                entries.iat[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            c = close_vals[i]
            mid = bb_mid_vals[i]

            cond_mean_revert = (not np.isnan(mid)) and (c < mid)
            cond_hold_max = bars_in_pos >= hold_max
            stop_price = entry_price - k_stop * entry_atr
            cond_stop = c < stop_price

            if cond_mean_revert or cond_hold_max or cond_stop:
                exits.iat[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_pos = 0

    return entries, exits