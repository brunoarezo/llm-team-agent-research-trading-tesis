import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_corta": (20, 100, "int"),
    "ma_larga": (150, 450, "int"),
    "pullback_n": (2, 8, "int"),
    "atr_n": (10, 40, "int"),
    "contrac": (0.3, 0.9, "float"),
}


def indicators(df, ma_corta, ma_larga, pullback_n, atr_n, contrac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Medias que definen el régimen de tendencia multi-semana
    sma_corta = close.rolling(ma_corta).mean()
    sma_larga = close.rolling(ma_larga).mean()

    # Rango verdadero y su media móvil (amplitud de mercado)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Racha de barras consecutivas con cierre a la baja (retroceso dentro de tendencia)
    down = (close < prev_close).astype(int)
    groups = (down != down.shift()).cumsum()
    streak = down.groupby(groups).cumcount() + 1
    pullback_streak = streak.where(down == 1, 0)

    out = pd.DataFrame(
        {
            "sma_corta": sma_corta,
            "sma_larga": sma_larga,
            "atr": atr,
            "pullback_streak": pullback_streak.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_corta, ma_larga, pullback_n, atr_n, contrac):
    ind = indicators(df, ma_corta, ma_larga, pullback_n, atr_n, contrac)
    close = df["close"]
    sma_larga = ind["sma_larga"]
    atr = ind["atr"]
    streak = ind["pullback_streak"]
    regime_up = ind["sma_corta"] > ind["sma_larga"]

    raw_entry = regime_up & (streak >= pullback_n) & (close > sma_larga)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    atr_entry = np.nan

    close_vals = close.to_numpy()
    sma_larga_vals = sma_larga.to_numpy()
    atr_vals = atr.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    for i in range(n):
        if not in_position:
            if (
                raw_entry_vals[i]
                and not np.isnan(atr_vals[i])
                and not np.isnan(sma_larga_vals[i])
            ):
                entries.iloc[i] = True
                in_position = True
                atr_entry = atr_vals[i]
        else:
            exit_cond = False

            atr_now = atr_vals[i]
            if not np.isnan(atr_now) and not np.isnan(atr_entry):
                if atr_now < contrac * atr_entry:
                    exit_cond = True

            sma_l_now = sma_larga_vals[i]
            if not np.isnan(sma_l_now) and close_vals[i] < sma_l_now:
                exit_cond = True

            if exit_cond:
                exits.iloc[i] = True
                in_position = False
                atr_entry = np.nan

    return entries, exits