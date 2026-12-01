import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),       # ventana para ATR diario
    "k_atr": (0.3, 2.5, "float"),        # múltiplo de ATR exigido en el gap de apertura
    "hold_bars": (3, 8, "int"),          # barras máximas en la posición (tope de la propia sesión)
    "max_entry_bar": (1, 3, "int"),      # nº de barras iniciales de la sesión elegibles para entrar (1,2,3)
    "vol_lookback": (10, 30, "int"),     # sesiones usadas para la mediana de volumen por hora del día
}


def _session_date(df):
    return pd.Series(df.index.date, index=df.index)


def indicators(df, atr_period, k_atr, hold_bars, max_entry_bar, vol_lookback):
    date = _session_date(df)

    daily = df.groupby(date).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )

    prev_close_daily = daily["close"].shift(1)

    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close_daily).abs(),
            (daily["low"] - prev_close_daily).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(atr_period, min_periods=atr_period).mean()
    # ATR y cierre previo deben estar disponibles ANTES de que empiece la sesión actual
    atr_for_session = atr_daily.shift(1)
    prev_close_for_session = prev_close_daily

    prev_close_map = date.map(prev_close_for_session)
    atr_map = date.map(atr_for_session)

    bar_num = df.groupby(date).cumcount()

    mid = (df["high"] + df["low"]) / 2.0

    tod = pd.Series(df.index.time, index=df.index)
    vol_median_tod = df["volume"].groupby(tod).transform(
        lambda s: s.shift(1).rolling(vol_lookback, min_periods=max(5, vol_lookback // 2)).median()
    )

    atr_safe = atr_map.replace(0, np.nan)
    gap_distance_atr = (prev_close_map - df["low"]) / atr_safe

    out = pd.DataFrame(index=df.index)
    out["prev_close"] = prev_close_map
    out["atr_session"] = atr_map
    out["gap_distance_atr"] = gap_distance_atr
    out["bar_mid"] = mid
    out["close_vs_mid"] = df["close"] - mid
    out["bar_num"] = bar_num
    out["vol_median_tod"] = vol_median_tod
    out["vol_vs_median"] = df["volume"] - vol_median_tod
    return out


def generate_signals(df, atr_period, k_atr, hold_bars, max_entry_bar, vol_lookback):
    ind = indicators(df, atr_period, k_atr, hold_bars, max_entry_bar, vol_lookback)
    date = _session_date(df)

    cond_a = ind["gap_distance_atr"] >= k_atr
    cond_b = ind["close_vs_mid"] > 0
    cond_c = ind["vol_vs_median"] > 0
    eligible_bar = ind["bar_num"] < max_entry_bar

    raw_signal = (
        cond_a
        & cond_b
        & cond_c
        & eligible_bar
        & ind["atr_session"].notna()
        & ind["vol_median_tod"].notna()
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dates_arr = date.to_numpy()
    closes = df["close"].to_numpy()
    lows = df["low"].to_numpy()
    prevclose_arr = ind["prev_close"].to_numpy()
    raw_arr = raw_signal.to_numpy()

    in_pos = False
    entry_low = None
    entry_session = None
    bars_held = 0

    for i in range(n):
        cur_date = dates_arr[i]

        if in_pos:
            bars_held += 1
            session_ended = (i == n - 1) or (dates_arr[i + 1] != cur_date)
            stop_hit = closes[i] < entry_low
            pc = prevclose_arr[i]
            recovered = (not np.isnan(pc)) and (closes[i] >= pc)
            timeout = bars_held >= hold_bars

            if cur_date != entry_session:
                # salvaguarda: nunca debería quedar abierta fuera de su sesión
                in_pos = False
            elif stop_hit or recovered or timeout or session_ended:
                exits.iloc[i] = True
                in_pos = False
        else:
            if raw_arr[i]:
                entries.iloc[i] = True
                in_pos = True
                entry_low = lows[i]
                entry_session = cur_date
                bars_held = 0

    return entries, exits