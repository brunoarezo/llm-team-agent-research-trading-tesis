import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (0.5, 3.5, "float"),
    "vol_n": (10, 60, "int"),
    "hold_n": (1, 8, "int"),
    "stop_k": (1.0, 5.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _session_hour(df):
    return df.index.hour


def _us_open_mask(df, hour):
    # Barra de apertura de la sesión de EE.UU. (cash NDX ~ 9:30 ET -> hora 14/15 UTC).
    # Se detecta como el primer cambio de "día de sesión americana" en la hora objetivo.
    h = _session_hour(df)
    return h == hour


def indicators(df, k, vol_n, hold_n, stop_k, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    us_open_hour = 14  # aproximación de la barra horaria en que abre el cash de EE. UU. (UTC)
    is_us_open = pd.Series(_us_open_mask(df, us_open_hour), index=df.index)

    # Referencia de "cierre de sesión americana previa": el último close en la
    # barra de apertura anterior de EE. UU. (o el más reciente disponible).
    prev_us_open_close = close.where(is_us_open).ffill().shift(1)

    # Retorno acumulado desde el cierre de la sesión americana previa hasta la barra actual.
    overnight_return = (close - prev_us_open_close) / prev_us_open_close

    # Retorno de la propia barra (proxy de retorno de sesión nocturna) para medir su volatilidad.
    bar_return = close.pct_change()
    overnight_vol = bar_return.rolling(vol_n, min_periods=vol_n).std()

    threshold = -k * overnight_vol

    # ATR de atr_n barras (para el stop).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["prev_us_open_close"] = prev_us_open_close
    out["overnight_return"] = overnight_return
    out["overnight_vol"] = overnight_vol
    out["threshold"] = threshold
    out["is_us_open"] = is_us_open.astype(float)
    out["atr"] = atr
    return out


def generate_signals(df, k, vol_n, hold_n, stop_k, atr_n):
    ind = indicators(df, k, vol_n, hold_n, stop_k, atr_n)
    close = df["close"]
    n = len(df)

    is_us_open = ind["is_us_open"].astype(bool).to_numpy()
    overnight_return = ind["overnight_return"].to_numpy()
    threshold = ind["threshold"].to_numpy()
    atr = ind["atr"].to_numpy()
    close_v = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Entrada: la barra inmediatamente anterior a la apertura de EE. UU.,
    # con caída anómala respecto a su propia volatilidad reciente.
    entry_candidate = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if is_us_open[i] and not np.isnan(threshold[i - 1]) and not np.isnan(overnight_return[i - 1]):
            if overnight_return[i - 1] < threshold[i - 1]:
                entry_candidate[i - 1] = True

    in_position = False
    entry_price = np.nan
    bars_since_entry = 0

    for i in range(n):
        if not in_position:
            if entry_candidate[i]:
                entries[i] = True
                in_position = True
                entry_price = close_v[i]
                bars_since_entry = 0
        else:
            bars_since_entry += 1

            stop_hit = False
            if not np.isnan(atr[i]) and not np.isnan(entry_price) and entry_price != 0:
                trade_return = (close_v[i] - entry_price) / entry_price
                stop_level = -stop_k * (atr[i] / entry_price)
                if trade_return < stop_level:
                    stop_hit = True

            time_hit = is_us_open[i] and bars_since_entry >= hold_n

            if stop_hit or time_hit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits