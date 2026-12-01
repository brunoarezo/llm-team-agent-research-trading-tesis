import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (10, 40, "int"),      # ventana del ATR relativo, en dias de trading
    "umbral_atr": (0.1, 0.7, "float"),   # multiplicador de ATR_relativo para el umbral de debilidad
    "tercio_rango": (0.15, 0.5, "float"),# fraccion superior del rango diario que define "tercio inferior"
}


def _bars_per_day(df):
    # numero tipico (mediana) de barras de 4h por dia de trading en esta serie,
    # usado solo para convertir un periodo expresado en dias a barras.
    counts = pd.Series(1, index=df.index).groupby(df.index.date).size()
    bpd = int(counts.median()) if len(counts) else 1
    return max(bpd, 1)


def indicators(df, atr_periodo, umbral_atr, tercio_rango):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bpd = _bars_per_day(df)
    ventana_barras = max(int(atr_periodo) * bpd, 2)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(ventana_barras, min_periods=ventana_barras).mean()
    atr_relativo = atr / close

    dow = pd.Series(df.index.dayofweek, index=df.index)  # 0=lunes ... 4=viernes
    is_monday = dow == 0
    is_friday = dow == 4
    is_wednesday = dow == 2

    date_series = pd.Series(df.index.date, index=df.index)
    # marca la ultima barra de cada dia calendario usando solo la fecha de la
    # propia barra (informacion de calendario, no de precio futuro)
    is_last_bar_of_day = ~date_series.duplicated(keep="last")

    is_last_bar_monday = is_monday & is_last_bar_of_day
    is_last_bar_friday = is_friday & is_last_bar_of_day
    is_last_bar_wednesday = is_wednesday & is_last_bar_of_day

    # rango acumulado del dia en curso (solo pasado y presente del mismo dia)
    day_high = high.groupby(date_series).cummax()
    day_low = low.groupby(date_series).cummin()
    day_range = (day_high - day_low).replace(0, np.nan)
    close_pos_in_range = (close - day_low) / day_range

    # ultimo close de viernes conocido, propagado causalmente hacia adelante
    friday_close = close.where(is_last_bar_friday)
    last_friday_close = friday_close.ffill()

    monday_return = close / last_friday_close - 1

    out = pd.DataFrame(index=df.index)
    out["atr_relativo"] = atr_relativo
    out["monday_return"] = monday_return
    out["close_pos_in_range"] = close_pos_in_range
    out["last_friday_close"] = last_friday_close
    out["is_last_bar_monday"] = is_last_bar_monday
    out["is_last_bar_wednesday"] = is_last_bar_wednesday
    return out


def generate_signals(df, atr_periodo, umbral_atr, tercio_rango):
    ind = indicators(df, atr_periodo, umbral_atr, tercio_rango)

    entry_condition = (
        ind["is_last_bar_monday"]
        & (ind["monday_return"] < -umbral_atr * ind["atr_relativo"])
        & (ind["close_pos_in_range"] < tercio_rango)
    )

    recover_condition = df["close"] >= ind["last_friday_close"]

    exit_condition = ind["is_last_bar_wednesday"] | recover_condition

    entries = entry_condition.fillna(False).astype(bool)
    exits = exit_condition.fillna(False).astype(bool)

    return entries, exits