import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),      # 0=lunes ... 4=viernes: dia de la semana cuyo cierre se evalua
    "ma_trend": (10, 100, "int"),      # periodo de la SMA de tendencia
    "hold_bars": (2, 30, "int"),       # barras (de 4h) de tenencia maxima
    "k_stop": (0.5, 5.0, "float"),     # multiplicador de ATR para el stop
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, dia_entrada, ma_trend, hold_bars, k_stop):
    close = df["close"]

    # Dia de la semana de cada barra (informacion de la barra actual, no futura)
    day = pd.Series(df.index.dayofweek, index=df.index)

    # Deteccion causal de "cambio de dia": se compara la barra actual con la
    # barra ANTERIOR (shift(1)), nunca con la siguiente. Cuando is_new_day es
    # True en la barra t, sabemos -usando solo el pasado- que la barra t-1 fue
    # la ultima barra del dia que acaba de cerrar.
    is_new_day = day.ne(day.shift(1))
    prev_day_was_target = day.shift(1).eq(dia_entrada)
    entry_signal_day = is_new_day & prev_day_was_target

    # Cierre de la barra que acaba de cerrar (t-1), disponible en t sin mirar
    # al futuro.
    close_prev = close.shift(1)

    # Serie que solo tiene valor en las barras donde termino el dia objetivo;
    # se propaga hacia adelante con ffill (causal: solo usa el pasado, jamas
    # bfill/interpolate).
    target_close_raw = close_prev.where(entry_signal_day)
    target_close_filled = target_close_raw.ffill()

    # Valor de la semana anterior: el ultimo cierre del dia objetivo *antes*
    # de la actualizacion de esta semana.
    prev_target_close = target_close_filled.shift(1)

    # SMA de tendencia calculada de forma estandar (ventana hacia atras, sin
    # center=True) y desplazada una barra para alinearla con close_prev.
    sma_trend = close.rolling(ma_trend, min_periods=ma_trend).mean()
    sma_trend_prev = sma_trend.shift(1)

    # ATR(14) causal.
    tr = _true_range(df)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(
        {
            "day": day,
            "entry_signal_day": entry_signal_day.astype(float),
            "close_prev": close_prev,
            "target_close_filled": target_close_filled,
            "prev_target_close": prev_target_close,
            "sma_trend_prev": sma_trend_prev,
            "atr14": atr14,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, ma_trend, hold_bars, k_stop):
    ind = indicators(df, dia_entrada, ma_trend, hold_bars, k_stop)

    entry_signal_day = ind["entry_signal_day"].astype(bool)
    weak = ind["close_prev"] < ind["prev_target_close"]
    trend_ok = ind["close_prev"] > ind["sma_trend_prev"]

    entries = (entry_signal_day & weak & trend_ok).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)

    # Contador de barras desde la ultima entrada, construido solo con ffill
    # (propaga informacion pasada, nunca futura).
    entry_idx_raw = pd.Series(np.where(entries.values, idx_arr, np.nan), index=df.index)
    entry_idx_filled = entry_idx_raw.ffill()
    bars_since_entry = pd.Series(idx_arr, index=df.index) - entry_idx_filled

    # Precio de entrada aproximado por la apertura de la barra de entrada
    # (la entrada ocurre en la apertura de esa misma barra, tal como pide la
    # regla de "entrada en la apertura de la barra siguiente" al cierre del
    # dia debil).
    entry_price_raw = pd.Series(np.where(entries.values, df["open"].values, np.nan), index=df.index)
    entry_price_filled = entry_price_raw.ffill()

    atr_entry_raw = pd.Series(np.where(entries.values, ind["atr14"].values, np.nan), index=df.index)
    atr_entry_filled = atr_entry_raw.ffill()

    stop_level = entry_price_filled - k_stop * atr_entry_filled
    stop_hit = df["close"] < stop_level
    time_exit = bars_since_entry >= hold_bars

    has_position = entry_idx_filled.notna() & (bars_since_entry >= 1)
    exits = (has_position & (time_exit | stop_hit)).fillna(False)

    return entries.astype(bool), exits.astype(bool)