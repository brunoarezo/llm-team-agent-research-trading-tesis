import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),          # ventana para volatilidad realizada y ATR
    "pct_max": (0.3, 0.9, "float"),   # percentil máximo de volatilidad permitido para entrar
    "hold_bars": (3, 15, "int"),      # barras de 4h que se mantiene la posición tras entrar
    "stop_atr": (0.5, 4.0, "float"),  # múltiplo de ATR para el stop de protección
}


def _rank_last(window):
    """Percentil causal del último valor de la ventana dentro de la propia ventana."""
    last = window[-1]
    if np.isnan(last):
        return np.nan
    valid = window[~np.isnan(window)]
    if valid.size == 0:
        return np.nan
    return (valid <= last).mean()


def indicators(df, vol_n, pct_max, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --- volatilidad realizada y su percentil causal (rolling, sin mirar al futuro) ---
    returns = close.pct_change()
    min_p = max(2, vol_n // 2)
    realized_vol = returns.rolling(vol_n, min_periods=min_p).std()
    vol_pct_rank = realized_vol.rolling(250, min_periods=30).apply(_rank_last, raw=True)

    # --- ATR causal ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.rolling(vol_n, min_periods=min_p).mean()

    # --- día de la semana y hora, solo metadatos de calendario (no precio futuro) ---
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # última barra de viernes: se detecta con un máximo EXPANDING (solo pasado+presente)
    # de la hora observada en barras de viernes. Como dentro de un mismo día la hora
    # crece monótonamente, la barra que iguala ese máximo expandido es, por
    # construcción, la última barra de ese viernes -- sin usar información futura.
    friday_hour = hour.where(dow == 4)
    running_max_friday_hour = friday_hour.expanding().max()
    is_last_friday_bar = ((dow == 4) & (hour == running_max_friday_hour)).astype(float)

    # --- cierre del día calendario anterior (p.ej. cierre del jueves visto el viernes) ---
    date = pd.Series(df.index.date, index=df.index)
    prev_date = date.shift(1)
    day_changed = (date != prev_date) & prev_date.notna()
    boundary_close = close.shift(1).where(day_changed)
    prev_day_close = boundary_close.ffill()

    out = pd.DataFrame(index=df.index)
    out["returns"] = returns
    out["realized_vol"] = realized_vol
    out["vol_pct_rank"] = vol_pct_rank
    out["atr"] = atr
    out["dow"] = dow
    out["is_last_friday_bar"] = is_last_friday_bar
    out["prev_day_close"] = prev_day_close
    return out


def generate_signals(df, vol_n, pct_max, hold_bars, stop_atr):
    ind = indicators(df, vol_n, pct_max, hold_bars, stop_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_last_friday_bar = ind["is_last_friday_bar"].values > 0.5
    vol_ok = (ind["vol_pct_rank"].values < pct_max)
    price_ok = (df["close"].values < ind["prev_day_close"].values)

    raw_entry = is_last_friday_bar & vol_ok & price_ok
    close_vals = df["close"].values
    atr_vals = ind["atr"].values

    entry_positions = np.where(raw_entry)[0]

    last_exit_pos = -1
    for pos in entry_positions:
        if pos <= last_exit_pos:
            # ya hay una posición abierta de una entrada previa: no solapar
            continue
        entry_atr = atr_vals[pos]
        if np.isnan(entry_atr) or np.isnan(close_vals[pos]):
            continue

        entry_price = close_vals[pos]
        stop_price = entry_price - stop_atr * entry_atr
        time_exit_pos = min(pos + hold_bars, n - 1)

        exit_pos = time_exit_pos
        for j in range(pos + 1, time_exit_pos + 1):
            if close_vals[j] < stop_price:
                exit_pos = j
                break

        entries.iloc[pos] = True
        exits.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entries, exits