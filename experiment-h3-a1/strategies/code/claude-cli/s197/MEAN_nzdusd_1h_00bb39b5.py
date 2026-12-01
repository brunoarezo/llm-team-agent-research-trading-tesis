import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "rango_mult": (1.2, 3.0, "float"),
    "rango_n": (10, 40, "int"),
    "close_quartil": (0.10, 0.40, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def _atr14(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14, min_periods=14).mean()


def _signal_bar_flags(df, rango_mult, rango_n, close_quartil):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low
    # promedios calculados SOLO con barras anteriores a t (shift(1)) para evitar autorreferencia/lookahead
    avg_rng = rng.rolling(rango_n, min_periods=rango_n).mean().shift(1)
    avg_vol = volume.rolling(rango_n, min_periods=rango_n).mean().shift(1)

    rng_safe = rng.replace(0.0, np.nan)
    close_pos = (close - low) / rng_safe

    condA = rng > (rango_mult * avg_rng)
    condB = close_pos < close_quartil
    condC = volume > avg_vol

    signal_t = (condA & condB & condC).fillna(False)
    return signal_t, rng, avg_rng, avg_vol, close_pos


def indicators(df, rango_mult, rango_n, close_quartil, stop_atr, hold_max):
    signal_t, rng, avg_rng, avg_vol, close_pos = _signal_bar_flags(
        df, rango_mult, rango_n, close_quartil
    )
    volume = df["volume"]
    atr14 = _atr14(df)

    # confirmación de contracción de tics en t+1 (usa volumen de t+1 vs t, ambas barras cerradas)
    cond_d_t1 = (volume < volume.shift(1)).fillna(False)

    # señal confirmada al cierre de t+1
    confirmed_t1 = (signal_t.shift(1).fillna(False)) & cond_d_t1

    # niveles de referencia de la barra de señal t, materializados en la barra de entrada t+2
    entries = confirmed_t1.shift(1).fillna(False)

    ref_high_raw = df["high"].shift(2).where(entries)
    ref_low_raw = df["low"].shift(2).where(entries)
    ref_atr_raw = atr14.shift(2).where(entries)

    ref_high = ref_high_raw.ffill()
    ref_low = ref_low_raw.ffill()
    ref_atr = ref_atr_raw.ffill()

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["avg_range"] = avg_rng
    out["avg_volume"] = avg_vol
    out["close_pos_in_range"] = close_pos
    out["atr14"] = atr14
    out["signal_bar_t"] = signal_t.astype(float)
    out["confirmed_t1"] = confirmed_t1.astype(float)
    out["entry_flag"] = entries.astype(float)
    out["ref_high"] = ref_high
    out["ref_low"] = ref_low
    out["ref_atr"] = ref_atr
    return out


def generate_signals(df, rango_mult, rango_n, close_quartil, stop_atr, hold_max):
    signal_t, rng, avg_rng, avg_vol, close_pos = _signal_bar_flags(
        df, rango_mult, rango_n, close_quartil
    )
    volume = df["volume"]
    close = df["close"]
    atr14 = _atr14(df)

    cond_d_t1 = (volume < volume.shift(1)).fillna(False)
    confirmed_t1 = (signal_t.shift(1).fillna(False)) & cond_d_t1
    entries = confirmed_t1.shift(1).fillna(False)

    ref_high_raw = df["high"].shift(2).where(entries)
    ref_low_raw = df["low"].shift(2).where(entries)
    ref_atr_raw = atr14.shift(2).where(entries)

    ref_high = ref_high_raw.ffill()
    ref_low = ref_low_raw.ffill()
    ref_atr = ref_atr_raw.ffill()

    entry_count = entries.astype(int)
    trade_id = entry_count.cumsum()
    bars_since_entry = df.groupby(trade_id).cumcount()
    has_active_trade = trade_id > 0

    exit_target = (close > ref_high).fillna(False)
    stop_level = ref_low - (stop_atr * ref_atr)
    exit_stop = (close < stop_level).fillna(False)
    exit_hold = (bars_since_entry >= hold_max) & has_active_trade

    exits = (exit_target | exit_stop | exit_hold) & has_active_trade

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits