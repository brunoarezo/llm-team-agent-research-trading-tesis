import pandas as pd
import numpy as np

PARAM_SPACE = {
    "s": (2, 6, "int"),        # barras usadas para medir el retorno de shock
    "k": (0.5, 2.5, "float"),  # múltiplo de ATR para calificar el shock bajista
    "v": (1.0, 3.0, "float"),  # múltiplo de volumen medio para confirmar capitulación
    "t": (0.2, 1.8, "float"),  # múltiplo de ATR para el objetivo de beneficio
    "m": (8, 40, "int"),       # ventana (barras) para esperar reversión y salida por tiempo
}


def indicators(df, s, k, v, t, m):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    ret_s = close - close.shift(s)
    vol_sum_s = volume.rolling(s, min_periods=s).sum()
    vol_ma100 = volume.rolling(100, min_periods=100).mean()

    shock_flag = (ret_s < -k * atr) & (vol_sum_s > v * vol_ma100)
    higher_low = low > low.shift(1)
    bull_bar = close > open_

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_s"] = ret_s
    out["vol_sum_s"] = vol_sum_s
    out["vol_ma100"] = vol_ma100
    out["shock_flag"] = shock_flag.astype(float)
    out["higher_low"] = higher_low.astype(float)
    out["bull_bar"] = bull_bar.astype(float)
    return out


def generate_signals(df, s, k, v, t, m):
    ind = indicators(df, s, k, v, t, m)

    close = df["close"].values
    open_ = df["open"].values
    low = df["low"].values
    atr = ind["atr"].values
    shock_flag = ind["shock_flag"].astype(bool).values
    higher_low = ind["higher_low"].astype(bool).values
    bull_bar = ind["bull_bar"].astype(bool).values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    shock_low = np.nan
    bars_in_trade = 0

    bars_since_shock = None
    waiting_shock_low = np.nan

    for i in range(1, n):
        if not in_position:
            # Un nuevo shock (re)inicia la ventana de espera de reversión.
            if shock_flag[i] and not np.isnan(atr[i]):
                waiting_shock_low = low[i]
                bars_since_shock = 0
            elif bars_since_shock is not None:
                bars_since_shock += 1
                if bars_since_shock > m:
                    bars_since_shock = None
                    waiting_shock_low = np.nan

            # La entrada solo se evalúa en barras POSTERIORES al shock,
            # nunca en la propia barra de shock (que es bajista por definición).
            if (
                bars_since_shock is not None
                and bars_since_shock >= 1
                and not np.isnan(atr[i])
                and higher_low[i]
                and bull_bar[i]
            ):
                entries.iloc[i] = True
                in_position = True
                entry_price = close[i]
                shock_low = waiting_shock_low
                bars_in_trade = 0
                bars_since_shock = None
                waiting_shock_low = np.nan
        else:
            bars_in_trade += 1

            take_profit = entry_price + t * atr[i] if not np.isnan(atr[i]) else np.nan
            stop_level = shock_low - 0.5 * atr[i] if not np.isnan(atr[i]) else np.nan

            hit_tp = (not np.isnan(take_profit)) and close[i] >= take_profit
            hit_stop = (not np.isnan(stop_level)) and close[i] < stop_level
            hit_time = bars_in_trade >= m

            if hit_tp or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                shock_low = np.nan
                bars_in_trade = 0

    return entries, exits