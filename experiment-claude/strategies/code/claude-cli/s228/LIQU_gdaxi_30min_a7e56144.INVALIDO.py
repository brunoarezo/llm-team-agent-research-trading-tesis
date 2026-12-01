import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_gap": (0.3, 2.5, "float"),     # tamaño mínimo del hueco bajista, en desviaciones típicas de retorno 30min
    "vol_n": (10, 60, "int"),         # nº de barras de 30min para estimar la volatilidad de referencia
    "sma_n": (5, 30, "int"),          # nº de sesiones (cierres diarios equivalentes) para el filtro de tendencia
    "hold_bars": (2, 12, "int"),      # barras de 30min que se mantiene la posición como máximo
}


def _build_blocks(df, vol_n, sma_n):
    """Bloques comunes a indicators() y generate_signals(): sin usar información futura."""
    close = df["close"]
    open_ = df["open"]

    # primera barra de cada sesión = cambio de fecha respecto a la barra anterior
    date_vals = pd.Series(df.index.date, index=df.index)
    is_first_bar = date_vals.ne(date_vals.shift(1))

    # cierre de la barra anterior (para la primera barra de sesión, es el cierre de la sesión previa)
    prev_close = close.shift(1)

    # volatilidad de retornos 30min con barras ya cerradas, excluyendo el propio retorno de la barra actual
    ret = close.pct_change()
    ret_std = ret.rolling(vol_n, min_periods=vol_n).std().shift(1)

    # hueco: positivo si la apertura queda por debajo del cierre de la sesión anterior
    gap_ratio = (prev_close - open_) / prev_close

    # cierre de la sesión anterior, propagado hacia delante dentro de la sesión actual (fijado en la 1a barra)
    session_prev_close = prev_close.where(is_first_bar).ffill()

    # media móvil de cierres diarios equivalentes: se construye SOLO con los valores de las primeras barras
    # (uno por sesión) para que la ventana rolling cuente sesiones reales, no barras intradía dispersas
    daily_prev_close = prev_close[is_first_bar]
    daily_sma = daily_prev_close.rolling(sma_n, min_periods=sma_n).mean()
    daily_sma_full = daily_sma.reindex(df.index).ffill()

    return is_first_bar, prev_close, ret_std, gap_ratio, session_prev_close, daily_sma_full


def indicators(df, k_gap, vol_n, sma_n, hold_bars):
    is_first_bar, prev_close, ret_std, gap_ratio, session_prev_close, daily_sma_full = _build_blocks(
        df, vol_n, sma_n
    )

    threshold = k_gap * ret_std
    bullish_first_bar = (df["close"] > df["open"]).astype(float)
    uptrend = (session_prev_close > daily_sma_full).astype(float)

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["prev_close"] = prev_close
    out["ret_std_30m"] = ret_std
    out["gap_ratio"] = gap_ratio
    out["gap_threshold"] = threshold
    out["session_prev_close"] = session_prev_close
    out["daily_sma"] = daily_sma_full
    out["bullish_first_bar"] = bullish_first_bar
    out["uptrend_filter"] = uptrend
    return out


def generate_signals(df, k_gap, vol_n, sma_n, hold_bars):
    is_first_bar, prev_close, ret_std, gap_ratio, session_prev_close, daily_sma_full = _build_blocks(
        df, vol_n, sma_n
    )

    gap_down = gap_ratio > (k_gap * ret_std)
    bullish_bar = df["close"] > df["open"]
    uptrend = session_prev_close > daily_sma_full

    entry_signal = (is_first_bar & gap_down & bullish_bar & uptrend).fillna(False).to_numpy()

    close_arr = df["close"].to_numpy()
    low_arr = df["low"].to_numpy()
    session_prev_close_arr = session_prev_close.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    entry_low = np.nan
    entry_ref_close = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                entry_low = low_arr[i]
                entry_ref_close = session_prev_close_arr[i]
        else:
            bars_held += 1
            exit_now = False
            if bars_held >= hold_bars:
                exit_now = True
            elif close_arr[i] > entry_ref_close:
                exit_now = True
            elif close_arr[i] < entry_low:
                exit_now = True
            if exit_now:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits