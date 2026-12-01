import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),
    "n": (5, 30, "int"),
    "m": (20, 100, "int"),
    "hold_bars": (2, 12, "int"),
    "r_obj": (0.3, 3.0, "float"),
}

# Horas fijas de calendario de mercado (UTC, sin DST en Japón). No son
# parámetros optimizables: son hechos de sesión, no variables de la tesis.
US_CLOSE_HOUR_UTC = 21     # cierre de referencia de la sesión americana
TOKYO_OPEN_HOUR_UTC = 0    # apertura de Tokio (9:00 JST)
TOKYO_WINDOW_HOURS = 3     # "primeras horas" de la sesión asiática (0h-2h UTC)
EUROPE_OPEN_HOUR_UTC = 7   # apertura de Londres: límite máximo de permanencia


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=n, min_periods=n).mean()


def _overnight_return(df):
    # Retorno acumulado desde el último cierre "americano" conocido hasta
    # la barra actual. ffill() solo propaga valores YA observados hacia
    # adelante en el tiempo: no usa información futura.
    close = df["close"]
    hour = df.index.hour
    us_close = close.where(hour == US_CLOSE_HOUR_UTC)
    us_close_ff = us_close.ffill()
    return close / us_close_ff - 1.0, us_close_ff


def indicators(df, k, n, m, hold_bars, r_obj):
    close = df["close"]
    open_ = df["open"]
    hour = df.index.hour

    atr = _atr(df, n)
    atr_pct = atr / close
    sma_m = close.rolling(window=m, min_periods=m).mean()
    ret_overnight, us_close_ff = _overnight_return(df)

    tokyo_window = (hour >= TOKYO_OPEN_HOUR_UTC) & (
        hour < TOKYO_OPEN_HOUR_UTC + TOKYO_WINDOW_HOURS
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["sma_trend"] = sma_m
    out["ret_overnight"] = ret_overnight
    out["drop_threshold"] = -k * atr_pct
    out["us_close_ref"] = us_close_ff
    out["tokyo_window"] = tokyo_window.astype(float)
    out["bullish_bar"] = (close > open_).astype(float)
    out["above_trend"] = (close > sma_m).astype(float)
    return out


def generate_signals(df, k, n, m, hold_bars, r_obj):
    close = df["close"]
    open_ = df["open"]
    hour_arr = df.index.hour.to_numpy()

    atr = _atr(df, n)
    atr_pct = atr / close
    sma_m = close.rolling(window=m, min_periods=m).mean()
    ret_overnight, us_close_ff = _overnight_return(df)

    tokyo_window = (df.index.hour >= TOKYO_OPEN_HOUR_UTC) & (
        df.index.hour < TOKYO_OPEN_HOUR_UTC + TOKYO_WINDOW_HOURS
    )

    extended_drop = ret_overnight < (-k * atr_pct)      # caída nocturna extendida
    bullish_bar = close > open_                          # el libro asiático absorbe
    above_trend = close > sma_m                          # no es un desapalancamiento en curso
    valid_data = atr.notna() & sma_m.notna() & us_close_ff.notna()

    entries = tokyo_window & extended_drop & bullish_bar & above_trend & valid_data
    entries = entries.fillna(False)

    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    n_bars = len(df)

    exits = pd.Series(False, index=df.index)
    entries_idx = np.flatnonzero(entries.to_numpy())

    for i in entries_idx:
        entry_price = close_arr[i]
        entry_atr = atr_arr[i]
        target = entry_price + r_obj * entry_atr if not np.isnan(entry_atr) else np.inf

        max_j = min(i + hold_bars, n_bars - 1)

        # nunca mantener más allá del inicio de la sesión europea siguiente
        session_cap = max_j
        for j in range(i + 1, max_j + 1):
            if hour_arr[j] == EUROPE_OPEN_HOUR_UTC:
                session_cap = j
                break

        exit_i = session_cap
        for j in range(i + 1, session_cap + 1):
            if close_arr[j] >= target:
                exit_i = j
                break

        exits.iloc[exit_i] = True

    return entries, exits