import pandas as pd
import numpy as np

# Convención de huso horario: velas en hora del servidor/UTC.
# Tokio opera 00:xx-07:xx y Londres abre a partir de las 08:xx.
TOKYO_OPEN_HOUR = 0
LONDON_OPEN_HOUR = 8
RANGE_LOOKBACK = 20  # sesiones para el filtro "no es el rango mayor" (fijo, según la idea)

PARAM_SPACE = {
    "k": (0.3, 3.0, "float"),           # umbral del desplazamiento bajista en múltiplos de sigma
    "sigma_window": (20, 90, "int"),    # sesiones para estimar sigma de R_tokio
    "hold": (2, 12, "int"),             # barras máximas en posición
    "ret_target": (0.2, 1.5, "float"),  # fracción de |R_tokio| que debe recuperar el precio
    "stop_k": (0.5, 3.0, "float"),      # stop en múltiplos de sigma
}


def _session_stats(df, sigma_window):
    idx = df.index
    hour = idx.hour
    day = pd.Series(idx.normalize(), index=idx)

    tokyo_mask = (hour >= TOKYO_OPEN_HOUR) & (hour < LONDON_OPEN_HOUR)
    london_mask = hour >= LONDON_OPEN_HOUR

    tok = df.loc[tokyo_mask]
    tok_day = day.loc[tokyo_mask]
    grp = tok.groupby(tok_day)

    open_first = grp["open"].first()
    close_last = grp["close"].last()
    high_max = grp["high"].max()
    low_min = grp["low"].min()

    r_tokio = np.log(close_last) - np.log(open_first)
    rng = high_max - low_min

    min_p_sigma = max(5, sigma_window // 4)
    sigma = r_tokio.rolling(sigma_window, min_periods=min_p_sigma).std()

    min_p_range = max(3, RANGE_LOOKBACK // 4)
    range_max = rng.rolling(RANGE_LOOKBACK, min_periods=min_p_range).max()

    session = pd.DataFrame({
        "r_tokio": r_tokio,
        "range": rng,
        "sigma": sigma,
        "range_max": range_max,
    })

    # Primera barra de cada dia con hora >= apertura de Londres: ahi se evalua/entra.
    lon_day = day.loc[london_mask]
    first_london_ts = idx.to_series().loc[london_mask].groupby(lon_day).first()

    return session, day, first_london_ts


def indicators(df, k, sigma_window, hold, ret_target, stop_k):
    session, day, _ = _session_stats(df, sigma_window)

    r_tokio_bar = day.map(session["r_tokio"])
    sigma_bar = day.map(session["sigma"])
    range_bar = day.map(session["range"])
    range_max_bar = day.map(session["range_max"])
    threshold_bar = -k * sigma_bar

    # El valor del dia solo se conoce una vez cerrada la ventana de Tokio.
    known_mask = df.index.hour >= LONDON_OPEN_HOUR

    out = pd.DataFrame(index=df.index)
    out["r_tokio"] = r_tokio_bar.where(known_mask)
    out["sigma"] = sigma_bar.where(known_mask)
    out["range"] = range_bar.where(known_mask)
    out["range_max"] = range_max_bar.where(known_mask)
    out["threshold"] = threshold_bar.where(known_mask)
    return out


def generate_signals(df, k, sigma_window, hold, ret_target, stop_k):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    if n == 0:
        return entries, exits

    session, day, first_london_ts = _session_stats(df, sigma_window)

    cond = (
        (session["r_tokio"] < -k * session["sigma"])
        & (session["sigma"] > 0)
        & session["sigma"].notna()
        & session["range_max"].notna()
        & (session["range"] < session["range_max"])
    )
    signal_days = cond[cond].index
    if len(signal_days) == 0:
        return entries, exits

    entry_ts = first_london_ts.reindex(signal_days).dropna()
    if entry_ts.empty:
        return entries, exits

    positions = df.index.get_indexer(pd.DatetimeIndex(entry_ts.values))
    positions = sorted(set(int(p) for p in positions if p >= 0))
    if not positions:
        return entries, exits

    entries.iloc[positions] = True

    r_tokio_by_bar = day.map(session["r_tokio"])
    sigma_by_bar = day.map(session["sigma"])
    close = df["close"].values

    for pos in positions:
        entry_price = close[pos]
        r_t = r_tokio_by_bar.iloc[pos]
        sig = sigma_by_bar.iloc[pos]
        if not np.isfinite(r_t) or not np.isfinite(sig) or sig <= 0 or entry_price <= 0:
            continue

        target_ret = ret_target * abs(r_t)
        stop_ret = -stop_k * sig
        limit = min(pos + hold, n - 1)

        exit_pos = limit
        for j in range(pos + 1, limit + 1):
            cur_ret = np.log(close[j] / entry_price)
            if cur_ret >= target_ret or cur_ret <= stop_ret:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits