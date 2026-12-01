import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_pos": (0.1, 0.5, "float"),
    "umbral_ret": (0.005, 0.05, "float"),
    "ma_largo": (20, 100, "int"),
    "hold_bars": (2, 20, "int"),
}


def _week_id(df):
    # Identificador de semana ISO (año*100+semana) como Series alineada al
    # índice de df. Se usa solo para agrupar barras ya cerradas, nunca para
    # mirar hacia adelante.
    iso = df.index.isocalendar()
    week_id = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    week_id.index = df.index
    week_id.name = "week_id"
    return week_id


def indicators(df, umbral_pos, umbral_ret, ma_largo, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    week_id = _week_id(df)
    is_new_week = (week_id != week_id.shift(1)).fillna(False)

    # Rango de la semana en curso, calculado solo con barras ya cerradas
    # (cummax/cummin son estadísticos causales, no miran al futuro).
    week_high_so_far = high.groupby(week_id).cummax()
    week_low_so_far = low.groupby(week_id).cummin()
    rango_semana = (week_high_so_far - week_low_so_far).replace(0, np.nan)
    pos_en_rango = (close - week_low_so_far) / rango_semana

    ma = close.rolling(ma_largo).mean()

    # Al abrir la primera barra de cada semana (is_new_week), la barra
    # anterior (shift(1)) es el cierre de viernes ya cerrado de la semana
    # que acaba de terminar. Se capturan sus valores solo en esas filas
    # (el resto queda en NaN) y se propagan hacia delante con ffill, que
    # solo usa información pasada.
    friday_close_raw = close.shift(1).where(is_new_week)
    friday_pos_raw = pos_en_rango.shift(1).where(is_new_week)
    friday_high_raw = week_high_so_far.shift(1).where(is_new_week)

    friday_close_ffill = friday_close_raw.ffill()
    # El valor de friday_close_ffill "de antes de actualizarse" en una fila
    # is_new_week es el cierre de viernes de la semana anterior a la que
    # acaba de cerrar (dos semanas atrás respecto a la semana que entra).
    friday_close_prev2_raw = friday_close_ffill.shift(1).where(is_new_week)

    ret_semana_raw = friday_close_raw / friday_close_prev2_raw - 1.0

    # Versiones continuas (propagadas) solo para inspección / diagnóstico.
    ret_semana_prev = ret_semana_raw.ffill()
    pos_cierre_prev = friday_pos_raw.ffill()
    prev_week_high = friday_high_raw.ffill()

    ma_prev = ma.shift(1)
    close_prev = close.shift(1)

    entry_signal_raw = (
        is_new_week
        & (friday_pos_raw < umbral_pos)
        & (ret_semana_raw < -umbral_ret)
        & (close_prev > ma_prev)
    ).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["week_id"] = week_id
    out["is_new_week"] = is_new_week
    out["pos_en_rango"] = pos_en_rango
    out["ma"] = ma
    out["ret_semana_prev"] = ret_semana_prev
    out["pos_cierre_prev"] = pos_cierre_prev
    out["prev_week_high"] = prev_week_high
    out["entry_signal_raw"] = entry_signal_raw
    return out


def generate_signals(df, umbral_pos, umbral_ret, ma_largo, hold_bars):
    ind = indicators(df, umbral_pos, umbral_ret, ma_largo, hold_bars)

    entry_signal = ind["entry_signal_raw"]
    prev_week_high = ind["prev_week_high"]
    high = df["high"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    target_high = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            reached_target = (
                not np.isnan(target_high) and high.iloc[i] > target_high
            )
            time_exit = bars_in_pos >= hold_bars
            if reached_target or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                target_high = np.nan
            continue

        if bool(entry_signal.iloc[i]):
            entries.iloc[i] = True
            in_position = True
            bars_in_pos = 0
            target_high = prev_week_high.iloc[i]

    return entries, exits