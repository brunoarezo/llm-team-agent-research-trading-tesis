import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_median": (100, 300, "int"),
    "r_vol": (1.5, 5.0, "float"),
    "atr_period": (10, 30, "int"),
    "range_mult": (1.2, 3.5, "float"),
    "max_hold": (5, 30, "int"),
}


def indicators(df, n_median, r_vol, atr_period, range_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # ATR calculado hasta la barra anterior (excluye la barra actual del propio umbral)
    atr = tr.rolling(atr_period).mean().shift(1)

    # Mediana de volumen de tics de las n barras previas (excluye la barra actual)
    vol_median = volume.rolling(n_median).median().shift(1)
    vol_ratio = volume / vol_median

    bar_range = high - low
    range_ratio = bar_range / atr

    is_bearish = close < open_
    close_pos = (close - low) / bar_range.replace(0, np.nan)  # 0=mínimo, 1=máximo

    # Barra de capitulación: pico de tics + vela bajista amplia + cierre en tercio inferior
    signal_bar = (
        (vol_ratio > r_vol)
        & is_bearish
        & (range_ratio > range_mult)
        & (close_pos <= (1.0 / 3.0))
    )

    signal_low = low.shift(1)
    signal_high = high.shift(1)
    signal_mid = (signal_high + signal_low) / 2.0
    prev_signal = signal_bar.shift(1).fillna(False)

    # Confirmación: la barra siguiente a la de señal abre y cierra por encima del mínimo de esa barra
    confirm = prev_signal & (open_ > signal_low) & (close > signal_low)

    entry_low_level = pd.Series(
        np.where(confirm, signal_low, np.nan), index=df.index
    ).ffill()
    entry_mid_level = pd.Series(
        np.where(confirm, signal_mid, np.nan), index=df.index
    ).ffill()

    entry_group = confirm.cumsum()
    bar_pos = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_entry = bar_pos.groupby(entry_group).transform(lambda x: x - x.iloc[0])

    out = pd.DataFrame(
        {
            "vol_median": vol_median,
            "vol_ratio": vol_ratio,
            "atr": atr,
            "range_ratio": range_ratio,
            "close_pos": close_pos,
            "is_bearish": is_bearish.astype(float),
            "signal_bar": signal_bar.astype(float),
            "confirm": confirm.astype(float),
            "entry_low_level": entry_low_level,
            "entry_mid_level": entry_mid_level,
            "bars_since_entry": bars_since_entry.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_median, r_vol, atr_period, range_mult, max_hold):
    ind = indicators(df, n_median, r_vol, atr_period, range_mult, max_hold)

    entries = ind["confirm"].fillna(0).astype(bool)

    has_level = ind["entry_low_level"].notna()
    exit_take = df["close"] >= ind["entry_mid_level"]
    exit_time = ind["bars_since_entry"] >= max_hold
    exit_stop = df["close"] < ind["entry_low_level"]

    exits = (exit_take | exit_time | exit_stop) & has_level
    exits = exits.fillna(False).astype(bool)

    return entries, exits