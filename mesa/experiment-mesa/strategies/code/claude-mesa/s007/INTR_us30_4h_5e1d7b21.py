import pandas as pd
import numpy as np

PARAM_SPACE = {
    "loc_max": (0.15, 0.50, "float"),
    "loc_min": (0.02, 0.15, "float"),
    "n_ref": (5, 30, "int"),
    "stop_atr": (2.5, 6.0, "float"),
}

_P_CAP = 1.15          # participacion maxima, constante del dia (no se optimiza)
_ATR_PERIOD = 14
_HOLD_BARS = 12        # 12 barras despues de la entrada = 13 barras tenidas en total
_SIGNAL_HOUR = 16
_ENTRY_HOUR = 20


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, loc_max, loc_min, n_ref, stop_atr):
    hour = df.index.hour
    weekday = df.index.weekday

    is_signal_bar = hour == _SIGNAL_HOUR
    is_entry_bar = hour == _ENTRY_HOUR

    rng = df["high"] - df["low"]
    loc_raw = (df["close"] - df["low"]) / rng.replace(0.0, np.nan)
    loc = loc_raw.where(is_signal_bar)

    # participacion: volumen del bloque de 16:00 / mediana de sus ultimas n_ref
    # apariciones PREVIAS (sin mirar el valor actual)
    vol_signal = df["volume"].where(is_signal_bar)
    compact_vol = vol_signal.dropna()
    median_prior = compact_vol.shift(1).rolling(n_ref, min_periods=n_ref).median()
    p_compact = compact_vol / median_prior

    participation = pd.Series(np.nan, index=df.index)
    participation.loc[p_compact.index] = p_compact.values

    atr14 = _atr(df, _ATR_PERIOD)
    atr_signal = atr14.where(is_signal_bar)

    valid_day = pd.Series(weekday, index=df.index).isin([0, 1, 2])

    cond_signal_bar = (
        is_signal_bar
        & valid_day
        & rng.gt(0)
        & loc.le(loc_max)
        & loc.ge(loc_min)
        & participation.le(_P_CAP)
    ).fillna(False)

    # valores trasladados al bloque de entrada (20:00 del mismo dia, barra siguiente)
    atr_at_entry = atr_signal.shift(1)
    stop_level_dist = stop_atr * atr_at_entry
    stop_level_dist = stop_level_dist.where(is_entry_bar)

    out = pd.DataFrame(
        {
            "loc": loc,
            "participation": participation,
            "atr14": atr14,
            "cond_signal_bar": cond_signal_bar.astype(float),
            "stop_dist_at_entry": stop_level_dist,
        },
        index=df.index,
    )
    return out


def generate_signals(df, loc_max, loc_min, n_ref, stop_atr):
    hour = df.index.hour
    weekday = df.index.weekday

    is_signal_bar = hour == _SIGNAL_HOUR
    is_entry_bar = hour == _ENTRY_HOUR

    rng = df["high"] - df["low"]
    loc_raw = (df["close"] - df["low"]) / rng.replace(0.0, np.nan)
    loc = loc_raw.where(is_signal_bar)

    vol_signal = df["volume"].where(is_signal_bar)
    compact_vol = vol_signal.dropna()
    median_prior = compact_vol.shift(1).rolling(n_ref, min_periods=n_ref).median()
    p_compact = compact_vol / median_prior

    participation = pd.Series(np.nan, index=df.index)
    participation.loc[p_compact.index] = p_compact.values

    atr14 = _atr(df, _ATR_PERIOD)
    atr_signal = atr14.where(is_signal_bar)

    valid_day = pd.Series(weekday, index=df.index).isin([0, 1, 2])

    cond_signal_bar = (
        is_signal_bar
        & valid_day
        & rng.gt(0)
        & loc.le(loc_max)
        & loc.ge(loc_min)
        & participation.le(_P_CAP)
    ).fillna(False)

    # la condicion se evalua al cierre del bloque de 16:00; la entrada ocurre
    # en la barra siguiente (apertura del bloque de 20:00 del mismo dia)
    entries = cond_signal_bar.shift(1, fill_value=False) & is_entry_bar

    # --- salida por vencimiento de calendario fijo (13 barras de 4h tenidas) ---
    exit_fixed = entries.shift(_HOLD_BARS, fill_value=False)

    # --- stop de proteccion ---
    atr_at_entry = atr_signal.shift(1)
    entry_price = pd.Series(np.nan, index=df.index)
    entry_price[entries] = df["open"][entries]

    stop_dist = pd.Series(np.nan, index=df.index)
    stop_dist[entries] = (stop_atr * atr_at_entry)[entries]

    entry_price_ff = entry_price.ffill(limit=_HOLD_BARS)
    stop_dist_ff = stop_dist.ffill(limit=_HOLD_BARS)
    stop_level = entry_price_ff - stop_dist_ff

    stop_hit = (df["low"] < stop_level) & stop_level.notna()

    exits = (exit_fixed | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits