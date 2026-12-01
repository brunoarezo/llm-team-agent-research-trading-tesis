import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_atr": (0.6, 2.5, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "hold_bars": (2, 6, "int"),
}

EPS = 1e-9
ATR_WINDOW = 50
VOL_LOOKBACK = 40
LAST_HOUR_CUTOFF = 15  # hora de inicio de la última barra regular de sesión (aprox. cierre 16:00)


def _session_day(df):
    return pd.Series(df.index.normalize(), index=df.index)


def _first_bar_flag(day):
    # True en la primera barra de cada sesión (comparación solo contra el pasado)
    return day.ne(day.shift(1))


def _prev_session_close(df, day):
    # close de la ULTIMA barra de la sesion anterior, propagado a cada fila segun su dia
    daily_last_close = df["close"].groupby(day).last()
    prev_daily_last_close = daily_last_close.shift(1)
    return day.map(prev_daily_last_close)


def _atr(df, window):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def _first_bar_vol_baseline(df, day, is_first_bar, lookback):
    # serie compacta: solo el volumen de las primeras barras de cada sesion, en orden cronologico
    fb_vol = df["volume"].where(is_first_bar)
    fb_vol_compact = fb_vol.dropna()
    rolling_median = fb_vol_compact.rolling(lookback, min_periods=5).median().shift(1)
    # reindexado exacto: solo las filas que son primera barra tendran valor (las demas NaN)
    return rolling_median.reindex(df.index)


def _first_bar_low_session(df, day, is_first_bar):
    tmp = pd.Series(np.where(is_first_bar, df["low"].values, np.nan), index=df.index)
    return tmp.groupby(day).ffill()


def indicators(df, gap_atr, vol_mult, hold_bars):
    day = _session_day(df)
    is_first_bar = _first_bar_flag(day)

    prev_session_close = _prev_session_close(df, day)
    atr50 = _atr(df, ATR_WINDOW)
    atr_baseline = atr50.shift(1)

    gap_threshold = prev_session_close - gap_atr * atr_baseline
    gap_size = prev_session_close - df["open"]

    absorption_ratio = (df["close"] - df["low"]) / (df["high"] - df["low"] + EPS)
    closed_above_open = (df["close"] - df["open"])

    vol_baseline = _first_bar_vol_baseline(df, day, is_first_bar, VOL_LOOKBACK)
    vol_ratio = df["volume"] / (vol_baseline + EPS)

    first_bar_low_session = _first_bar_low_session(df, day, is_first_bar)

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["prev_session_close"] = prev_session_close
    out["atr_baseline"] = atr_baseline
    out["gap_threshold"] = gap_threshold
    out["gap_size"] = gap_size
    out["absorption_ratio"] = absorption_ratio
    out["closed_above_open"] = closed_above_open
    out["vol_baseline"] = vol_baseline
    out["vol_ratio"] = vol_ratio
    out["first_bar_low_session"] = first_bar_low_session
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, gap_atr, vol_mult, hold_bars):
    day = _session_day(df)
    is_first_bar = _first_bar_flag(day)

    prev_session_close = _prev_session_close(df, day)
    atr50 = _atr(df, ATR_WINDOW)
    atr_baseline = atr50.shift(1)

    # (1) hueco a la baja frente a la sesion anterior
    cond_gap = df["open"] < (prev_session_close - gap_atr * atr_baseline)

    # (2) desequilibrio ya absorbido dentro de la propia primera barra
    absorption_ratio = (df["close"] - df["low"]) / (df["high"] - df["low"] + EPS)
    cond_absorbed = (df["close"] > df["open"]) & (absorption_ratio > 0.5)

    # (3) ejecucion forzada: volumen de la primera barra frente a la mediana de
    #     las primeras barras de las ultimas VOL_LOOKBACK sesiones (no vs. el resto del dia)
    vol_baseline = _first_bar_vol_baseline(df, day, is_first_bar, VOL_LOOKBACK)
    cond_volume = df["volume"] > (vol_mult * vol_baseline)

    entries = is_first_bar & cond_gap & cond_absorbed & cond_volume
    entries = entries.fillna(False)

    # --- salidas: lo primero que ocurra ---
    # (a) han transcurrido hold_bars barras desde la entrada
    exit_time = entries.shift(hold_bars).fillna(False)

    # (b) ultima barra regular de la sesion del mismo dia (no se mantiene overnight)
    exit_session_end = pd.Series(df.index.hour >= LAST_HOUR_CUTOFF, index=df.index)

    # (c) invalidacion: el cierre cae por debajo del minimo de la primera barra de la sesion
    first_bar_low_session = _first_bar_low_session(df, day, is_first_bar)
    exit_invalidation = (df["close"] < first_bar_low_session).fillna(False)

    exits = (exit_time | exit_session_end | exit_invalidation).fillna(False)

    return entries, exits