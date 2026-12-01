import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_mult": (0.5, 1.5, "float"),
    "vol_lookback": (10, 60, "int"),
    "range_mult": (0.8, 2.5, "float"),
    "range_lookback": (10, 60, "int"),
    "hold_bars": (1, 3, "int"),
}


def indicators(df, vol_mult, vol_lookback, range_mult, range_lookback, hold_bars):
    hour = df.index.hour
    unique_hours = np.sort(pd.unique(hour))
    last_hour = unique_hours[-1]
    is_close_bar = pd.Series(hour == last_hour, index=df.index)

    # Volumen mediano por tramo horario (mismo hour-of-day) en los últimos
    # vol_lookback días, calculado únicamente con barras ya cerradas.
    vol_by_hour = df["volume"].groupby(hour)
    vol_median_same_hour = vol_by_hour.transform(
        lambda s: s.shift(1).rolling(vol_lookback, min_periods=max(3, vol_lookback // 3)).median()
    )
    vol_ratio = df["volume"] / vol_median_same_hour

    # Rango diario ya materializado: high acumulado - low acumulado dentro
    # de la jornada en curso, usando solo barras cerradas hasta el momento.
    trading_date = df.index.normalize()
    day_group = trading_date
    running_high = df["high"].groupby(day_group).cummax()
    running_low = df["low"].groupby(day_group).cummin()
    day_range = running_high - running_low

    # Mediana de rangos diarios finales de los últimos range_lookback días,
    # tomando el rango del día completo (último valor de cada día, ya cerrado)
    # y desplazándolo para no incluir el día en curso.
    daily_final_range = df.groupby(day_group).apply(
        lambda g: (g["high"].cummax() - g["low"].cummin()).iloc[-1]
    )
    daily_final_range.index.name = "day"
    range_median_hist = daily_final_range.shift(1).rolling(
        range_lookback, min_periods=max(3, range_lookback // 3)
    ).median()
    # Mapear la mediana histórica (calculada por día) a cada barra de ese día
    range_median_per_bar = day_group.map(range_median_hist)
    range_median_per_bar = pd.Series(range_median_per_bar, index=df.index)

    range_ratio = day_range / range_median_per_bar

    out = pd.DataFrame(index=df.index)
    out["is_close_bar"] = is_close_bar.astype(float)
    out["vol_ratio"] = vol_ratio
    out["day_range"] = day_range
    out["range_median_hist"] = range_median_per_bar
    out["range_ratio"] = range_ratio
    return out


def generate_signals(df, vol_mult, vol_lookback, range_mult, range_lookback, hold_bars):
    ind = indicators(df, vol_mult, vol_lookback, range_mult, range_lookback, hold_bars)

    is_close_bar = ind["is_close_bar"] == 1.0
    normal_volume = ind["vol_ratio"] < vol_mult
    normal_range = ind["range_ratio"] < range_mult

    entries = is_close_bar & normal_volume & normal_range
    entries = entries.fillna(False)

    # Salida: hold_bars barras después de la entrada (apertura de la
    # siguiente sesión, dado que la entrada siempre ocurre en la última
    # barra del tramo americano).
    exits = entries.shift(hold_bars).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits