import pandas as pd
import numpy as np

PARAM_SPACE = {
    "K": (5, 30, "int"),          # ventana corta: ATR corto y rango de ruptura
    "L": (50, 200, "int"),        # ventana larga: ATR de referencia para la compresión
    "c": (0.3, 0.9, "float"),     # umbral de compresión: ATR_corto/ATR_largo
    "atr_mult": (1.0, 5.0, "float"),  # multiplicador de ATR para el stop desde la entrada
    "hold_max": (5, 50, "int"),   # barras máximas sin nueva máxima antes de salir
}


def indicators(df, K, L, c, atr_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_short = tr.rolling(K).mean()
    atr_long = tr.rolling(L).mean()
    atr_ratio = atr_short / atr_long

    # Máximo/mínimo de las últimas K barras EXCLUYENDO la barra actual.
    roll_high_k = high.rolling(K).max().shift(1)
    roll_low_k = low.rolling(K).min().shift(1)

    compressed = (atr_ratio < c).astype(float)
    # Compresión sostenida: todas las K barras previas (sin incluir la actual)
    # cumplen atr_ratio < c.
    compressed_sustained = (compressed.rolling(K).sum().shift(1) >= K).astype(float)

    out = pd.DataFrame(
        {
            "atr_short": atr_short,
            "atr_long": atr_long,
            "atr_ratio": atr_ratio,
            "roll_high_k": roll_high_k,
            "roll_low_k": roll_low_k,
            "compressed_sustained": compressed_sustained,
        },
        index=df.index,
    )
    return out


def generate_signals(df, K, L, c, atr_mult, hold_max):
    ind = indicators(df, K, L, c, atr_mult, hold_max)

    close_vals = df["close"].values
    atr_short_vals = ind["atr_short"].values
    roll_high_vals = ind["roll_high_k"].values
    roll_low_vals = ind["roll_low_k"].values
    sustained_vals = ind["compressed_sustained"].fillna(0).astype(bool).values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    stop_price = np.nan
    running_max_close = np.nan
    bars_since_new_high = 0

    for i in range(n):
        if not in_position:
            cond_sustained = sustained_vals[i]
            rh = roll_high_vals[i]
            atr_i = atr_short_vals[i]
            if (
                cond_sustained
                and not np.isnan(rh)
                and not np.isnan(atr_i)
                and close_vals[i] > rh
            ):
                entries.iloc[i] = True
                in_position = True
                stop_price = close_vals[i] - atr_mult * atr_i
                running_max_close = close_vals[i]
                bars_since_new_high = 0
        else:
            exit_now = False

            rl = roll_low_vals[i]
            if not np.isnan(rl) and close_vals[i] < rl:
                exit_now = True

            if close_vals[i] < stop_price:
                exit_now = True

            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]
                bars_since_new_high = 0
            else:
                bars_since_new_high += 1
                if bars_since_new_high >= hold_max:
                    exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                stop_price = np.nan
                running_max_close = np.nan
                bars_since_new_high = 0

    return entries, exits