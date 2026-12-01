import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_rollover": (17, 23, "int"),
    "n_tendencia": (50, 200, "int"),
    "hold_bars": (4, 24, "int"),
    "tp_atr": (0.5, 5.0, "float"),
    "sl_atr": (0.5, 5.0, "float"),
}


def indicators(df, hora_rollover, n_tendencia, hold_bars, tp_atr, sl_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media estructural larga, causal (solo pasado)
    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    # ATR(14) causal, sin usar información futura
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    # Hora de la barra (según índice de tiempo del propio df)
    hour_of_bar = pd.Series(df.index.hour, index=df.index)

    es_barra_rollover = (hour_of_bar == hora_rollover).astype(int)
    en_tendencia_alcista = (close > sma_tendencia).astype(int)

    out = pd.DataFrame(
        {
            "sma_tendencia": sma_tendencia,
            "atr14": atr14,
            "hour_of_bar": hour_of_bar,
            "es_barra_rollover": es_barra_rollover,
            "en_tendencia_alcista": en_tendencia_alcista,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_rollover, n_tendencia, hold_bars, tp_atr, sl_atr):
    ind = indicators(df, hora_rollover, n_tendencia, hold_bars, tp_atr, sl_atr)

    close = df["close"].to_numpy()
    sma = ind["sma_tendencia"].to_numpy()
    atr = ind["atr14"].to_numpy()
    es_rollover = ind["es_barra_rollover"].to_numpy().astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_idx = -1
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            valid_filtro = (
                es_rollover[i]
                and not np.isnan(sma[i])
                and not np.isnan(atr[i])
                and close[i] > sma[i]
            )
            if valid_filtro:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_idx = i
                entry_atr = atr[i]
        else:
            bars_held = i - entry_idx
            cum_return = close[i] - entry_price

            tp_hit = (not np.isnan(entry_atr)) and cum_return >= tp_atr * entry_atr
            sl_hit = (not np.isnan(entry_atr)) and cum_return <= -sl_atr * entry_atr
            tiempo_agotado = bars_held >= hold_bars

            if tp_hit or sl_hit or tiempo_agotado:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1
                entry_atr = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s