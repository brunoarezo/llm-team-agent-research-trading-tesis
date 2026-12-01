import pandas as pd
import numpy as np

# Ventana fija (no libre) para suavizar el rango verdadero antes de medir
# el régimen de volatilidad. No es un parámetro optimizable: solo controla
# el nivel de ruido de la métrica de "calma", no altera la lógica de disparo.
_ATR_SMOOTH = 3

PARAM_SPACE = {
    "lookback": (60, 400, "int"),       # barras 2h para el percentil histórico de ATR (~5 a ~33 dias)
    "calm_pct": (0.1, 0.6, "float"),    # percentil máximo de ATR considerado "mercado calmo"
    "hold_bars": (1, 20, "int"),        # barras 2h a mantener tras la reapertura
    "stop_atr": (0.5, 4.0, "float"),    # stop-loss en múltiplos del ATR de entrada
    "entry_hour": (8, 22, "int"),       # hora (UTC, ajustada a bloques de 2h) del cierre semanal del viernes
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1)


def _rolling_pct_rank(series, window):
    # Percentil causal: en cada barra, la posición relativa del valor actual
    # dentro de la ventana [t-window+1, t]. rolling() con alineación por
    # defecto (derecha) solo ve el valor actual y los pasados.
    min_p = max(5, window // 5)

    def _rank(x):
        return (x <= x[-1]).mean()

    return series.rolling(window, min_periods=min_p).apply(_rank, raw=True)


def indicators(df, lookback, calm_pct, hold_bars, stop_atr, entry_hour):
    idx = df.index

    true_range = _true_range(df)
    atr = true_range.rolling(_ATR_SMOOTH, min_periods=_ATR_SMOOTH).mean()
    atr_pct_rank = _rolling_pct_rank(atr, lookback)

    dow = pd.Series(idx.dayofweek, index=idx)
    hour_slot = pd.Series((idx.hour // 2) * 2, index=idx)
    target_slot = (int(entry_hour) // 2) * 2

    # Apertura de la sesión del día en curso: transform('first') toma el
    # valor de la barra MAS TEMPRANA de cada día calendario, cuyo timestamp
    # es siempre <= el de la barra actual dentro de ese mismo día. No usa
    # información futura.
    session_key = pd.Series(idx.date, index=idx)
    session_open = df.groupby(session_key)["open"].transform("first")
    session_return = (df["close"] - session_open) / session_open

    out = pd.DataFrame(index=idx)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["session_open"] = session_open
    out["session_return"] = session_return
    out["dayofweek"] = dow
    out["hour_slot"] = hour_slot
    out["target_slot"] = target_slot
    out["calm_pct"] = calm_pct
    return out


def generate_signals(df, lookback, calm_pct, hold_bars, stop_atr, entry_hour):
    ind = indicators(df, lookback, calm_pct, hold_bars, stop_atr, entry_hour)

    is_friday = ind["dayofweek"] == 4
    is_target_slot = ind["hour_slot"] == ind["target_slot"]
    friday_down = ind["session_return"] < 0
    is_calm = ind["atr_pct_rank"] <= calm_pct

    entries = (
        is_friday
        & is_target_slot
        & friday_down
        & is_calm
        & ind["atr_pct_rank"].notna()
    ).fillna(False)

    # Seguimiento causal de la posición abierta: se propaga hacia adelante
    # (ffill) el precio y el ATR de la última entrada, nunca hacia atrás.
    entry_group = entries.cumsum()
    bars_since_entry = df.groupby(entry_group).cumcount()

    entry_price = pd.Series(np.where(entries, df["close"], np.nan), index=df.index).ffill()
    entry_atr = pd.Series(np.where(entries, ind["atr"], np.nan), index=df.index).ffill()

    in_cycle = entry_group > 0

    exit_by_time = in_cycle & (bars_since_entry == hold_bars)
    stop_price = entry_price - stop_atr * entry_atr
    exit_by_stop = in_cycle & entry_price.notna() & (df["close"] <= stop_price)

    exits = (exit_by_time | exit_by_stop).fillna(False)

    return entries.astype(bool), exits.astype(bool)