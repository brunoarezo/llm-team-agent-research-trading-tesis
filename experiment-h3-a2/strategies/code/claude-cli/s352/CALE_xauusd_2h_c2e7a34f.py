import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_min": (10, 20, "int"),
    "trend_window": (10, 60, "int"),
    "hold_bars": (2, 6, "int"),
    "umbral_caida": (0.0, 0.5, "float"),
}


def _friday_cum_return(df):
    # Retorno acumulado desde la apertura del viernes hasta cada barra,
    # usando solo cierres ya conocidos (close de la barra actual vs
    # close de la primera barra del viernes, que ya está cerrada en ese punto).
    is_friday = df.index.dayofweek == 4
    friday_block_id = (is_friday & ~pd.Series(is_friday, index=df.index).shift(1).fillna(False).astype(bool)).cumsum()
    friday_block_id = friday_block_id.where(is_friday, other=np.nan)

    first_close = df["close"].where(is_friday).groupby(friday_block_id).transform("first")
    cum_ret = (df["close"] - first_close) / first_close
    cum_ret = cum_ret.where(is_friday)
    return cum_ret


def indicators(df, hora_min, trend_window, hold_bars, umbral_caida):
    close = df["close"]
    sma = close.rolling(trend_window, min_periods=trend_window).mean()

    is_friday = df.index.dayofweek == 4
    hour = df.index.hour
    es_segunda_mitad_viernes = is_friday & (hour >= hora_min)

    friday_cum_ret = _friday_cum_return(df)

    # Máximo del viernes previo a la entrada: máximo acumulado (solo pasado)
    # dentro de cada bloque de viernes, usando solo barras ya cerradas.
    friday_block_id = (is_friday & ~pd.Series(is_friday, index=df.index).shift(1).fillna(False).astype(bool)).cumsum()
    friday_block_id = friday_block_id.where(is_friday, other=np.nan)
    high_friday_running = df["high"].where(is_friday).groupby(friday_block_id).cummax()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["friday_cum_ret"] = friday_cum_ret
    out["es_segunda_mitad_viernes"] = es_segunda_mitad_viernes.astype(float)
    out["high_friday_running"] = high_friday_running
    out["above_sma"] = (close > sma).astype(float)
    return out


def generate_signals(df, hora_min, trend_window, hold_bars, umbral_caida):
    ind = indicators(df, hora_min, trend_window, hold_bars, umbral_caida)
    close = df["close"]

    cond_tiempo = ind["es_segunda_mitad_viernes"] > 0.5
    cond_descarga = ind["friday_cum_ret"] < -umbral_caida / 100.0
    cond_tendencia = ind["above_sma"] > 0.5

    entries_raw = cond_tiempo & cond_descarga & cond_tendencia
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    friday_high_at_entry = np.nan

    entries_arr = entries_raw.to_numpy()
    high = df["high"].to_numpy()
    high_friday_running = ind["high_friday_running"].to_numpy()

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                # máximo del viernes previo a la entrada (incluye la barra actual)
                friday_high_at_entry = high_friday_running[i]
        else:
            bars_held = i - entry_idx
            hit_time = bars_held >= hold_bars
            hit_price = (not np.isnan(friday_high_at_entry)) and (high[i] > friday_high_at_entry)
            if hit_time or hit_price:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                friday_high_at_entry = np.nan

    return entries, exits