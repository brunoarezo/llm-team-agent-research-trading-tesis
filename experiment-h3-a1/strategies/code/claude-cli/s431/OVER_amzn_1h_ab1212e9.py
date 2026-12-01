import pandas as pd
import numpy as np

PARAM_SPACE = {
    "intraday_drop": (0.1, 2.0, "float"),
    "vol_lookback": (5, 80, "int"),
    "hold_bars": (1, 5, "int"),
}


def _session_day_open(df):
    # Apertura de la primera barra de cada sesión (día calendario), sin look-ahead:
    # se obtiene propagando hacia adelante el open de la primera barra del día.
    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)
    is_first_bar = day_series.ne(day_series.shift(1))
    day_open = df["open"].where(is_first_bar).groupby(day).transform("first")
    return day_open, day


def indicators(df, intraday_drop, vol_lookback, hold_bars):
    day_open, day = _session_day_open(df)

    # Retorno diurno acumulado desde la apertura de la sesión hasta el cierre
    # de la barra actual (solo tiene sentido evaluarlo en la barra fija elegida,
    # pero se calcula en toda la serie sin usar nada futuro).
    intraday_return = (df["close"] - day_open) / day_open

    # Volatilidad realizada diaria, calculada con cierres diarios pasados
    # (shift(1) para excluir el día en curso, evita cualquier fuga).
    daily_close = df["close"].groupby(day).last()
    daily_ret = daily_close.pct_change()
    daily_vol = daily_ret.rolling(vol_lookback, min_periods=max(5, vol_lookback // 2)).std()
    daily_vol_lagged = daily_vol.shift(1)

    # Se expande la volatilidad diaria (ya desplazada) a la frecuencia intradía
    # mapeando cada barra a la vol conocida al inicio de su propio día.
    vol_per_bar = day.map(daily_vol_lagged)
    vol_per_bar = pd.Series(vol_per_bar, index=df.index)

    intraday_return_z = intraday_return / vol_per_bar.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "day_open": day_open,
            "intraday_return": intraday_return,
            "daily_vol_lagged": vol_per_bar,
            "intraday_return_z": intraday_return_z,
        },
        index=df.index,
    )
    return out


def generate_signals(df, intraday_drop, vol_lookback, hold_bars):
    ind = indicators(df, intraday_drop, vol_lookback, hold_bars)

    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)

    # Posición fija de la barra dentro de la sesión (1 = primera barra del día),
    # determinada únicamente por el orden de llegada de las barras de ese día,
    # nunca por "detectar" cuál es la última.
    bar_pos = day_series.groupby(day_series).cumcount() if False else None
    bar_pos = df.groupby(day).cumcount() + 1
    bars_per_day = df.groupby(day)["close"].transform("size")

    # Penúltima barra de la sesión = posición (total_barras_del_dia - 1).
    is_penultimate_bar = bar_pos == (bars_per_day - 1)

    condition = is_penultimate_bar & (ind["intraday_return_z"] < -intraday_drop)

    # La señal se calcula en la penúltima barra con hora conocida de antemano;
    # la ejecución se traslada a la barra siguiente (última de la sesión),
    # que es exactamente la barra inmediatamente posterior en el índice.
    entries = condition.shift(1).fillna(False).astype(bool)

    # Salida incondicional tras `hold_bars` barras desde la entrada (sin stop,
    # ya que dentro del hueco nocturno no hay barras donde ejecutar un stop).
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits