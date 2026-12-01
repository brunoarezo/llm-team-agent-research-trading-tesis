import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Venta del agotamiento de volumen de tics en el GBPJPY (solo lado largo)
#
# Tesis: una barra de 15min cuyo volumen de tics excede muy por encima de su
# norma reciente delata un barrido de stops / liquidación forzada, no
# acumulación informada. Si además esa barra cierra en el tercio inferior de
# su rango, con retorno negativo, y por debajo de la banda inferior de
# Bollinger, el vendedor forzado está pagando una prima de liquidez que el
# comprador que absorbe puede cobrar. Solo se opera en largo, dentro de la
# ventana Londres-Nueva York.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n": (10, 60, "int"),          # ventana para mediana de volumen, Bollinger y MA de salida
    "v": (1.5, 4.0, "float"),      # múltiplo de la mediana de volumen de tics que dispara el agotamiento
    "k": (1.5, 3.0, "float"),      # desviaciones estándar de la banda inferior de Bollinger
    "h": (8, 96, "int"),           # horizonte máximo en barras (salida por tiempo)
    "stop_mult": (0.0, 2.0, "float"),  # margen del stop, como fracción del rango de la barra de entrada
}


def indicators(df, n, v, k, h, stop_mult):
    """Valores continuos intermedios usados por la estrategia."""
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    bar_range = high - low
    safe_range = bar_range.replace(0.0, np.nan)

    # Mediana de volumen de tics de las n barras PREVIAS (sin incluir la actual)
    median_vol = volume.rolling(n).median().shift(1)
    vol_ratio = volume / median_vol

    # Posición del cierre dentro del rango de la barra (0 = mínimo, 1 = máximo)
    close_pos = (close - low) / safe_range

    # Retorno intrabarra
    bar_return = close - open_

    # Media móvil y bandas de Bollinger de n barras (usan solo datos hasta la barra actual)
    ma = close.rolling(n).mean()
    std = close.rolling(n).std()
    bb_lower = ma - k * std
    bb_upper = ma + k * std

    out = pd.DataFrame(
        {
            "median_vol": median_vol,
            "vol_ratio": vol_ratio,
            "close_pos": close_pos,
            "bar_return": bar_return,
            "ma": ma,
            "bb_lower": bb_lower,
            "bb_upper": bb_upper,
            "bar_range": bar_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, v, k, h, stop_mult):
    """Devuelve (entradas, salidas) como Series booleanas alineadas con df."""
    ind = indicators(df, n, v, k, h, stop_mult)

    # Sesión Londres-Nueva York: 07:00-20:00 UTC
    hours = df.index.hour
    session_mask = (hours >= 7) & (hours < 20)

    raw_entry = (
        (ind["vol_ratio"] > v)
        & (ind["close_pos"] <= (1.0 / 3.0))
        & (ind["bar_return"] < 0)
        & (df["close"] < ind["bb_lower"])
        & session_mask
    ).fillna(False)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].to_numpy()
    low_vals = df["low"].to_numpy()
    ma_vals = ind["ma"].to_numpy()
    range_vals = ind["bar_range"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    entry_low = np.nan
    entry_range = np.nan
    bars_in_trade = 0

    for i in range(n_bars):
        if in_position:
            bars_in_trade += 1

            close_now = close_vals[i]
            ma_now = ma_vals[i]
            prev_close = close_vals[i - 1] if i > 0 else np.nan
            prev_ma = ma_vals[i - 1] if i > 0 else np.nan

            cross_up = (
                not np.isnan(prev_ma)
                and not np.isnan(ma_now)
                and prev_close <= prev_ma
                and close_now > ma_now
            )

            stop_level = entry_low - stop_mult * entry_range
            stop_hit = low_vals[i] <= stop_level

            time_exit = bars_in_trade >= h

            if cross_up or stop_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_low = np.nan
                entry_range = np.nan
                bars_in_trade = 0
        else:
            if raw_entry_vals[i] and not np.isnan(range_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_low = low_vals[i]
                entry_range = range_vals[i]
                bars_in_trade = 0

    return entries, exits