import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 40, "int"),          # ventana del ATR (razonable ~14)
    "drop_mult": (0.5, 2.0, "float"), # caida minima desde el maximo de sesion, en ATR (razonable ~1.2)
    "tp_mult": (0.3, 1.5, "float"),   # objetivo de beneficio en ATR (razonable ~0.8)
    "sl_mult": (0.5, 2.0, "float"),   # stop de seguridad en ATR (razonable ~1.0)
    "trend_n": (100, 1000, "int"),    # media de tendencia estructural (razonable ~500)
}

_SESSION_START_HOUR = 14  # aprox. 14:00 UTC apertura NY (hedging de dealers SPX activo)
_SESSION_END_HOUR = 21    # aprox. 21:00 UTC cierre NY


def _session_mask(index):
    hours = index.hour
    return (hours >= _SESSION_START_HOUR) & (hours < _SESSION_END_HOUR)


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1)


def indicators(df, atr_n, drop_mult, tp_mult, sl_mult, trend_n):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    in_session = pd.Series(_session_mask(df.index), index=df.index)
    session_date = pd.Series(df.index.normalize(), index=df.index)

    # maximo acumulado desde el inicio de la sesion americana en curso
    high_masked = df["high"].where(in_session)
    session_running_high = high_masked.groupby(session_date).cummax()

    drop_atr = (session_running_high - df["close"]) / atr
    upper_half_level = df["low"] + 0.5 * (df["high"] - df["low"])
    sma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["in_session"] = in_session.astype(float)
    out["session_running_high"] = session_running_high
    out["drop_atr"] = drop_atr
    out["upper_half_level"] = upper_half_level
    out["sma_trend"] = sma_trend
    out["drop_threshold_atr"] = float(drop_mult)
    out["tp_target_dist"] = tp_mult * atr
    out["sl_target_dist"] = sl_mult * atr
    return out


def generate_signals(df, atr_n, drop_mult, tp_mult, sl_mult, trend_n):
    ind = indicators(df, atr_n, drop_mult, tp_mult, sl_mult, trend_n)

    entries_raw = (
        (ind["in_session"] > 0.5)
        & (ind["drop_atr"] >= drop_mult)
        & (df["close"] > ind["upper_half_level"])
        & (df["close"] > ind["sma_trend"])
    ).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr = ind["atr"].to_numpy()
    in_session = (ind["in_session"] > 0.5).to_numpy()
    session_date = df.index.normalize().to_numpy()
    entries_raw_arr = entries_raw.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    holding = False
    entry_price = np.nan
    entry_low = np.nan
    entry_session = None

    for i in range(n):
        if holding:
            exit_now = False

            # (a) objetivo de beneficio: la reversion de cobertura ya pago
            if not np.isnan(atr[i]) and close[i] > entry_price + tp_mult * atr[i]:
                exit_now = True

            # (b) cierre de la sesion americana en curso: la prima es intradia
            if not exit_now:
                same_session = in_session[i] and session_date[i] == entry_session
                if same_session:
                    is_last_bar = (
                        i == n - 1
                        or not in_session[i + 1]
                        or session_date[i + 1] != entry_session
                    )
                    if is_last_bar:
                        exit_now = True
                elif session_date[i] != entry_session:
                    # red de seguridad: la sesion de entrada ya quedo atras
                    exit_now = True

            # (c) stop: la descarga continua, no era mecanica
            if not exit_now and not np.isnan(atr[i]) and close[i] < entry_low - sl_mult * atr[i]:
                exit_now = True

            if exit_now:
                exits[i] = True
                holding = False
                entry_price = np.nan
                entry_low = np.nan
                entry_session = None
        else:
            if entries_raw_arr[i]:
                entries[i] = True
                holding = True
                entry_price = close[i]
                entry_low = low[i]
                entry_session = session_date[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits