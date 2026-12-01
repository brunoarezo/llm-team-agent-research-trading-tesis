import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "pct": (5.0, 30.0, "float"),
    "compress_bars": (3, 20, "int"),
    "exit_ma": (5, 40, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, atr_n, pct, compress_bars, exit_ma):
    atr = _atr(df, atr_n)
    range_n = atr / df["close"]

    # Percentil rolling (histórico, sin usar información futura): para cada
    # barra se calcula qué percentil ocupa el valor actual dentro de sus
    # últimas 250 barras (incluida ella misma).
    window = 250

    def rolling_rank_pct(x):
        return pd.Series(x).rank(pct=True).iloc[-1] * 100.0

    rank_pct = range_n.rolling(window, min_periods=window).apply(
        rolling_rank_pct, raw=False
    )

    is_compressed = rank_pct <= pct

    # Número de barras consecutivas comprimidas hasta la barra actual (incluida).
    grp = (~is_compressed).cumsum()
    compressed_run = is_compressed.groupby(grp).cumcount() + 1
    compressed_run = compressed_run.where(is_compressed, 0)

    in_compression_phase = compressed_run >= compress_bars

    # Máximo de highs durante la fase de compresión vigente (solo pasado,
    # calculado de forma incremental/expandible dentro de cada racha).
    high_in_run = df["high"].groupby(grp).cummax()
    compression_high = high_in_run.where(is_compressed)
    # Solo válido cuando la racha ya alcanzó compress_bars barras.
    compression_high = compression_high.where(in_compression_phase)

    exit_sma = df["close"].rolling(exit_ma, min_periods=exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range_n"] = range_n
    out["rank_pct"] = rank_pct
    out["is_compressed"] = is_compressed
    out["compressed_run"] = compressed_run
    out["in_compression_phase"] = in_compression_phase
    out["compression_high"] = compression_high
    out["exit_sma"] = exit_sma
    return out


def generate_signals(df, atr_n, pct, compress_bars, exit_ma):
    ind = indicators(df, atr_n, pct, compress_bars, exit_ma)

    close = df["close"]
    atr = ind["atr"]
    compression_high = ind["compression_high"]
    exit_sma = ind["exit_sma"]

    # Nivel de ruptura: el máximo de la fase de compresión vigente en la
    # barra ANTERIOR (evita usar el high de la propia barra de entrada como
    # parte del nivel que ella misma rompe).
    breakout_level = compression_high.shift(1)

    entries = (close > breakout_level) & breakout_level.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    running_max = np.nan

    close_vals = close.values
    exit_sma_vals = exit_sma.values
    atr_vals = atr.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            if not np.isnan(close_vals[i]):
                if np.isnan(running_max):
                    running_max = close_vals[i]
                else:
                    running_max = max(running_max, close_vals[i])

            sma_exit = (
                not np.isnan(exit_sma_vals[i]) and close_vals[i] < exit_sma_vals[i]
            )
            trail_exit = (
                not np.isnan(atr_vals[i])
                and not np.isnan(running_max)
                and close_vals[i] <= running_max - 2.0 * atr_vals[i]
            )

            if sma_exit or trail_exit:
                exits.iloc[i] = True
                in_position = False
                running_max = np.nan
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            running_max = close_vals[i]

    return entries, exits