import numpy as np
import pandas as pd

PARAM_SPACE = {
    "perforacion_atr_mult": (0.05, 0.5, "float"),  # umbral de perforación del min. semanal en unidades de ATR
    "atr_period": (10, 50, "int"),                  # periodo del ATR usado como escala de volatilidad
    "vol_mult": (1.0, 3.0, "float"),                # techo de volumen relativo a la mediana (filtro anti-avalancha)
    "max_bars_salida": (10, 60, "int"),             # nº máximo de barras 1h en la operación
    "stop_atr_mult": (0.5, 3.0, "float"),           # distancia del stop de invalidación en unidades de ATR
}


def _weekly_prev_range(df):
    """Calcula, para cada barra, el high/low/mid de la semana natural ANTERIOR
    (semana FX: sábado-viernes), usando exclusivamente barras ya cerradas."""
    week_period = df.index.to_period("W-FRI")
    weekly_high = df["high"].groupby(week_period).max()
    weekly_low = df["low"].groupby(week_period).min()

    prev_week_high = weekly_high.shift(1)
    prev_week_low = weekly_low.shift(1)

    prev_high_per_bar = pd.Series(
        week_period.map(prev_week_high).to_numpy(dtype=float), index=df.index
    )
    prev_low_per_bar = pd.Series(
        week_period.map(prev_week_low).to_numpy(dtype=float), index=df.index
    )
    prev_mid_per_bar = (prev_high_per_bar + prev_low_per_bar) / 2.0
    return prev_high_per_bar, prev_low_per_bar, prev_mid_per_bar


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, perforacion_atr_mult, atr_period, vol_mult, max_bars_salida, stop_atr_mult):
    prev_high, prev_low, prev_mid = _weekly_prev_range(df)
    atr = _atr(df, atr_period)

    vol_median = df["volume"].rolling(120, min_periods=20).median()
    vol_ratio = df["volume"] / vol_median

    breach_atr = (prev_low - df["low"]) / atr  # >0 si el low perfora el min. semanal previo
    umbral_breach = perforacion_atr_mult  # solo para exponer el umbral usado (no altera cálculo)
    stop_dist_atr = stop_atr_mult  # idem, expuesto por trazabilidad
    max_bars_expuesto = max_bars_salida
    vol_mult_expuesto = vol_mult

    out = pd.DataFrame(
        {
            "prev_week_high": prev_high,
            "prev_week_low": prev_low,
            "prev_week_mid": prev_mid,
            "atr": atr,
            "vol_median": vol_median,
            "vol_ratio": vol_ratio,
            "breach_atr": breach_atr,
            "umbral_breach_atr": pd.Series(umbral_breach, index=df.index),
            "stop_dist_atr": pd.Series(stop_dist_atr, index=df.index),
            "max_bars_salida": pd.Series(max_bars_expuesto, index=df.index),
            "vol_mult": pd.Series(vol_mult_expuesto, index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, perforacion_atr_mult, atr_period, vol_mult, max_bars_salida, stop_atr_mult):
    prev_high, prev_low, prev_mid = _weekly_prev_range(df)
    atr = _atr(df, atr_period)
    vol_median = df["volume"].rolling(120, min_periods=20).median()

    perforacion = df["low"] < (prev_low - perforacion_atr_mult * atr)
    rechazo = df["close"] > prev_low
    filtro_volumen = df["volume"] <= (vol_mult * vol_median)

    validos = prev_low.notna() & prev_mid.notna() & atr.notna() & vol_median.notna()

    entries_raw = (perforacion & rechazo & filtro_volumen & validos).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entries_raw_arr = entries_raw.to_numpy()
    close_arr = df["close"].to_numpy(dtype=float)
    prev_low_arr = prev_low.to_numpy(dtype=float)
    prev_mid_arr = prev_mid.to_numpy(dtype=float)
    atr_arr = atr.to_numpy(dtype=float)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    stop_level = np.nan
    target_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False

            if not np.isnan(target_level) and close_arr[i] >= target_level:
                exit_now = True
            elif bars_in_trade >= max_bars_salida:
                exit_now = True
            elif not np.isnan(stop_level) and close_arr[i] < stop_level:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                stop_level = np.nan
                target_level = np.nan
        else:
            if entries_raw_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
                stop_level = prev_low_arr[i] - stop_atr_mult * atr_arr[i]
                target_level = prev_mid_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits