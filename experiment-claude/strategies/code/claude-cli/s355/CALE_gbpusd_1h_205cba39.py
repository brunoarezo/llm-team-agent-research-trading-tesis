import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_ini": (0, 5, "int"),
    "h_fin": (5, 10, "int"),
    "disp_mult": (0.3, 2.0, "float"),
    "vol_max": (1.0, 2.5, "float"),
    "ma_len": (10, 60, "int"),
}


def _session_hour_series(df):
    return df.index.hour


def _block_boundaries(hours, h_ini, h_fin):
    # True en la barra que es la última ANTES de h_ini (fin del bloque previo,
    # referencia de cierre "pre-madrugada")
    is_pre_block_last = (hours == ((h_ini - 1) % 24))
    # True en la barra de h_fin (cierre de madrugada / apertura europea)
    is_block_end = (hours == h_fin)
    return is_pre_block_last, is_block_end


def indicators(df, h_ini, h_fin, disp_mult, vol_max, ma_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hours = _session_hour_series(df)
    is_pre_block_last, is_block_end = _block_boundaries(hours, h_ini, h_fin)

    # Referencia: último cierre antes del bloque de madrugada, propagada hacia
    # adelante sin usar datos futuros (ffill solo mira hacia atrás).
    pre_block_close = close.where(is_pre_block_last).ffill()

    # Retorno logarítmico del bloque, medido en la barra de h_fin usando el
    # cierre de esa misma barra (ya cerrada) frente a la referencia previa.
    log_ret_block = np.log(close / pre_block_close)
    block_disp = log_ret_block.where(is_block_end)
    block_disp = block_disp.reindex(df.index)

    # ATR(14) clásico, solo con datos pasados.
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()
    atr_rel = atr14 / close

    # Desplazamiento del bloque expresado en unidades de ATR relativo,
    # evaluado en la barra h_fin y propagado hacia adelante hasta el próximo
    # bloque (ffill solo pasado).
    disp_in_atr = (block_disp / atr_rel).reindex(df.index)
    disp_in_atr_ff = disp_in_atr.ffill()

    # Régimen de volatilidad: ATR medio reciente vs su mediana histórica móvil.
    atr_mean_14 = tr.rolling(14, min_periods=14).mean()
    atr_median_240 = atr_mean_14.rolling(240, min_periods=60).median()
    vol_ratio = atr_mean_14 / atr_median_240

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["block_disp_logret"] = block_disp.reindex(df.index)
    out["block_disp_in_atr"] = disp_in_atr_ff
    out["atr14"] = atr14
    out["vol_ratio"] = vol_ratio
    out["ma"] = ma
    out["pre_block_close"] = pre_block_close
    out["is_block_end"] = is_block_end
    out["is_pre_block_last"] = is_pre_block_last
    return out


def generate_signals(df, h_ini, h_fin, disp_mult, vol_max, ma_len):
    close = df["close"]
    ind = indicators(df, h_ini, h_fin, disp_mult, vol_max, ma_len)

    is_block_end = ind["is_block_end"]
    # Entrada evaluada en la barra h_fin (que ya cerró), ejecutada en la
    # apertura de la siguiente barra -> se shiftea 1 barra hacia adelante.
    cond_disp = ind["block_disp_in_atr"] < -disp_mult
    cond_vol = ind["vol_ratio"] <= vol_max
    cond_struct = close > ind["ma"]

    raw_entry_trigger = is_block_end & cond_disp & cond_vol & cond_struct
    entries = raw_entry_trigger.shift(1, fill_value=False)

    entries = entries.fillna(False).astype(bool)
    entries = entries & close.notna() & ind["ma"].notna() & ind["atr14"].notna() & ind["vol_ratio"].notna()

    exits = pd.Series(False, index=df.index)

    atr14 = ind["atr14"]
    pre_block_close = ind["pre_block_close"]
    hours = _session_hour_series(df)

    in_pos = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0
    hold_max = 8  # máximo de barras dentro de jornada europea-americana

    entries_arr = entries.values
    close_arr = close.values
    atr_arr = atr14.values
    pre_close_arr = pre_block_close.values
    hours_arr = hours.values
    exits_arr = np.zeros(len(df), dtype=bool)
    stop_atr = 1.5

    for i in range(len(df)):
        if in_pos:
            bars_held += 1
            hit_recover = (not np.isnan(pre_close_arr[i])) and (close_arr[i] >= pre_close_arr[i])
            hit_stop = (not np.isnan(entry_atr)) and (close_arr[i] <= entry_price - stop_atr * entry_atr)
            hit_time = bars_held >= hold_max
            if hit_recover or hit_stop or hit_time:
                exits_arr[i] = True
                in_pos = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits