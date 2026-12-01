import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_semanas": (10, 52, "int"),      # nº de viernes previos usados para el percentil de umbral
    "umbral_percentil": (50.0, 95.0, "float"),  # percentil de |retorno semanal parcial| que dispara la entrada
    "objetivo_r": (0.5, 5.0, "float"),       # múltiplo de la std intradía para la salida anticipada
    "ventana_vol": (10, 40, "int"),          # nº de barras para la std intradía de referencia
}


def _build_features(df, ventana_semanas, umbral_percentil, objetivo_r, ventana_vol):
    """Calcula, de forma causal, todas las series continuas que necesita la estrategia."""
    close = df["close"]
    idx = df.index

    dow = pd.Series(idx.dayofweek, index=idx)   # 0=lunes ... 4=viernes
    hour = pd.Series(idx.hour, index=idx)

    # Último cierre del jueves, propagado hacia delante (solo pasado -> ffill es causal)
    is_thursday = dow == 3
    thursday_close = close.where(is_thursday).ffill()

    # Retorno semanal parcial: desde el cierre del jueves hasta la barra actual
    weekly_return = (close - thursday_close) / thursday_close

    # Barra de entrada candidata: viernes, tramo 12:00-14:00 (timestamp = inicio de barra)
    is_friday_entry_bar = (dow == 4) & (hour == 12)
    friday_ret = weekly_return.where(is_friday_entry_bar)

    # Serie compacta solo con los valores de cada viernes (una observación por semana)
    friday_ret_compact = friday_ret.dropna()

    min_p = max(4, ventana_semanas // 3)
    # shift(1) antes del rolling: el umbral de la semana actual solo usa semanas ANTERIORES
    threshold_compact = (
        friday_ret_compact.abs()
        .shift(1)
        .rolling(ventana_semanas, min_periods=min_p)
        .quantile(umbral_percentil / 100.0)
    )
    threshold_full = threshold_compact.reindex(idx)

    # Volatilidad intradía de referencia (std de retornos de las últimas `ventana_vol` barras)
    bar_returns = close.pct_change()
    intraday_std = bar_returns.rolling(ventana_vol, min_periods=max(5, ventana_vol // 2)).std()

    # Última barra de 2h del viernes (fin de sesión semanal): asumimos sesión 00:00-22:00 en pasos de 2h
    is_friday_close_bar = (dow == 4) & (hour == 22)

    feat = pd.DataFrame(index=idx)
    feat["dow"] = dow
    feat["hour"] = hour
    feat["thursday_close"] = thursday_close
    feat["weekly_return"] = weekly_return
    feat["friday_abs_return"] = friday_ret.abs()
    feat["umbral_percentil_valor"] = threshold_full
    feat["intraday_std"] = intraday_std
    feat["is_friday_entry_bar"] = is_friday_entry_bar.astype(float)
    feat["is_friday_close_bar"] = is_friday_close_bar.astype(float)
    return feat


def indicators(df, ventana_semanas, umbral_percentil, objetivo_r, ventana_vol):
    feat = _build_features(df, ventana_semanas, umbral_percentil, objetivo_r, ventana_vol)
    return feat


def generate_signals(df, ventana_semanas, umbral_percentil, objetivo_r, ventana_vol):
    feat = _build_features(df, ventana_semanas, umbral_percentil, objetivo_r, ventana_vol)

    dow = feat["dow"]
    hour = feat["hour"]
    weekly_return = feat["weekly_return"]
    threshold = feat["umbral_percentil_valor"]
    intraday_std = feat["intraday_std"]

    entry_condition = (
        (dow == 4)
        & (hour == 12)
        & (weekly_return < 0)
        & threshold.notna()
        & (weekly_return.abs() > threshold)
    )

    # Copias explícitas y escribibles: nunca se escribe sobre un array read-only de pandas
    close_arr = df["close"].to_numpy(copy=True)
    entry_cond_arr = entry_condition.to_numpy(copy=True)
    dow_arr = dow.to_numpy(copy=True)
    hour_arr = hour.to_numpy(copy=True)
    std_arr = intraday_std.to_numpy(copy=True)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0

    for i in range(n):
        if in_position:
            std_i = std_arr[i]
            price_i = close_arr[i]
            trade_return = (price_i - entry_price) / entry_price if entry_price != 0.0 else 0.0

            is_week_close = (dow_arr[i] == 4) and (hour_arr[i] == 22)
            hit_target = (
                not np.isnan(std_i)
                and std_i > 0.0
                and trade_return >= objetivo_r * std_i
            )

            if is_week_close or hit_target:
                exits_arr[i] = True
                in_position = False
                entry_price = 0.0
        else:
            if entry_cond_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits