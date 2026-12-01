import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Prima de proveer liquidez en la barra de cierre de futuros de Chicago
# (contado NY 20:00 UTC) sobre el S&P 500, timeframe 1h.
#
# Se asume que el índice de df es la hora UTC de APERTURA de cada barra
# horaria y que la barra de referencia (última hora de la sesión de contado
# de Nueva York, cierre 20:00 UTC) es la barra cuya apertura cae a las
# 19:00 UTC (por lo tanto su cierre coincide con las 20:00 UTC).
# ---------------------------------------------------------------------------

REF_HOUR = 19  # hora UTC de apertura de la barra que cierra la sesión de contado NY (20:00 UTC)

PARAM_SPACE = {
    "q": (0.5, 2.5, "float"),           # múltiplo de la desviación típica exigido al retorno de la barra de cierre
    "N": (60, 200, "int"),              # ventana (en barras horarias) para la desviación típica de retornos
    "vol_lookback": (10, 40, "int"),    # nº de sesiones de cierre anteriores para la mediana de volumen
    "H": (2, 8, "int"),                 # nº de barras tras la entrada hasta la salida por tiempo
    "stop_mult": (0.2, 1.0, "float"),   # múltiplo del rango de la barra de referencia para el stop
}


def indicators(df, q, N, vol_lookback, H, stop_mult):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Máscara de barras de referencia (última hora de la sesión de contado NY)
    ref_mask = pd.Series(df.index.hour == REF_HOUR, index=df.index)

    # Retorno propio de cada barra (open->close) y su volatilidad horaria reciente
    bar_return = (close / open_) - 1.0
    hourly_ret = close.pct_change()
    roll_std = hourly_ret.rolling(window=N, min_periods=N).std()

    # Posición del cierre dentro del rango de la barra
    bar_range = high - low
    close_pos_in_range = (close - low) / bar_range.replace(0.0, np.nan)

    # Mediana de volumen de las 'vol_lookback' sesiones de cierre ANTERIORES
    # (excluyendo la barra actual) evaluada solo sobre barras de referencia.
    ref_volume_only = volume.where(ref_mask).dropna()
    past_median_on_ref = (
        ref_volume_only.shift(1)
        .rolling(window=vol_lookback, min_periods=vol_lookback)
        .median()
    )
    vol_threshold = past_median_on_ref.reindex(df.index)

    # High/low/rango de la última barra de referencia observada, propagados
    # hacia adelante (solo con información pasada) para poder evaluar el
    # objetivo de recuperación y el stop en las barras posteriores.
    ref_high = high.where(ref_mask)
    ref_low = low.where(ref_mask)
    ref_range = ref_high - ref_low

    ref_high_ff = ref_high.ffill()
    ref_low_ff = ref_low.ffill()
    ref_range_ff = ref_range.ffill()

    out = pd.DataFrame(index=df.index)
    out["ref_mask"] = ref_mask.astype(float)
    out["bar_return"] = bar_return
    out["roll_std"] = roll_std
    out["close_pos_in_range"] = close_pos_in_range
    out["volume"] = volume
    out["vol_threshold"] = vol_threshold
    out["ref_high_ff"] = ref_high_ff
    out["ref_low_ff"] = ref_low_ff
    out["ref_range_ff"] = ref_range_ff
    return out


def generate_signals(df, q, N, vol_lookback, H, stop_mult):
    ind = indicators(df, q, N, vol_lookback, H, stop_mult)

    ref_mask = ind["ref_mask"] > 0.5

    cond1 = (ind["bar_return"] < 0.0) & (ind["bar_return"].abs() > (q * ind["roll_std"]))
    cond2 = ind["close_pos_in_range"] < 0.33
    cond3 = ind["volume"] > ind["vol_threshold"]

    signal_at_ref = ref_mask & cond1 & cond2 & cond3
    signal_at_ref = signal_at_ref.fillna(False)

    # La entrada se produce en la apertura de la barra SIGUIENTE a la de referencia
    entries = signal_at_ref.shift(1)
    entries = entries.fillna(False).astype(bool)

    # Nº de barras transcurridas desde la última entrada (solo con datos pasados)
    n = len(df)
    positions = np.arange(n)
    entry_positions = np.where(entries.to_numpy(copy=True), positions, np.nan)
    last_entry_pos = pd.Series(entry_positions, index=df.index).ffill()
    bars_since_entry = pd.Series(positions, index=df.index) - last_entry_pos

    time_exit = (bars_since_entry == H).fillna(False)
    take_profit_exit = (df["close"] > ind["ref_high_ff"]).fillna(False)
    stop_exit = (df["close"] < (ind["ref_low_ff"] - stop_mult * ind["ref_range_ff"])).fillna(False)

    exits = (time_exit | take_profit_exit | stop_exit).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits