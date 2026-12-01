import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Patrón intradía de reversión del tramo asiático en el oro:
# fade del desplazamiento nocturno en la primera hora de Londres
# con filtro de magnitud (umbral en múltiplos de ATR).
#
# Solo se opera en largo: se compra cuando el tramo asiático cerró con una
# caída relevante (pero no extrema, para descartar noticias globales) frente
# a la referencia del cierre americano previo, y se entra en la primera barra
# que abre en la hora de Londres.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "london_hour": (0, 23, "int"),      # hora (según índice del df) de apertura de Londres -> barra de entrada
    "us_close_hour": (0, 23, "int"),    # hora de referencia del cierre americano previo
    "atr_n": (5, 30, "int"),            # periodo del ATR usado como normalizador de volatilidad
    "umbral_atr": (0.1, 2.0, "float"),  # múltiplo de ATR% que define el umbral mínimo de desplazamiento
    "hold_bars": (1, 24, "int"),        # barras máximas de mantenimiento de la posición
}


def _true_range(df):
    close_prev = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - close_prev).abs(),
            (df["low"] - close_prev).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, london_hour, us_close_hour, atr_n, umbral_atr, hold_bars):
    close = df["close"]
    idx = df.index
    hours = pd.Series(idx.hour, index=idx)

    # ATR causal (usa solo barras ya cerradas hasta t)
    tr = _true_range(df)
    atr = tr.rolling(int(atr_n), min_periods=int(atr_n)).mean()

    # ATR y close de la última barra cerrada previa a la barra actual
    atr_prev = atr.shift(1)
    close_prev = close.shift(1)
    atr_pct = (atr_prev / close_prev).replace([np.inf, -np.inf], np.nan)

    # Nivel del cierre americano previo: se marca solo en las barras cuya hora
    # coincide con us_close_hour y se propaga hacia adelante (ffill, causal:
    # solo usa información pasada) para tener siempre "el último cierre
    # americano conocido" disponible en cada barra.
    is_us_close_bar = hours == int(us_close_hour)
    us_close_level = close.where(is_us_close_bar).ffill()

    # Referencia usada para calcular ret_asia: el cierre americano conocido
    # hasta la barra anterior (evita usar el propio cierre de la barra en curso).
    us_close_ref = us_close_level.shift(1)

    # Retorno del tramo asiático: variación entre la última barra asiática
    # cerrada (close_prev) y la referencia del cierre americano previo.
    ret_asia = ((close_prev - us_close_ref) / us_close_ref).replace(
        [np.inf, -np.inf], np.nan
    )

    entry_threshold = umbral_atr * atr_pct

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pct": atr_pct,
            "us_close_level": us_close_level,
            "ret_asia": ret_asia,
            "entry_threshold": entry_threshold,
        },
        index=idx,
    )
    return out


def generate_signals(df, london_hour, us_close_hour, atr_n, umbral_atr, hold_bars):
    ind = indicators(df, london_hour, us_close_hour, atr_n, umbral_atr, hold_bars)
    idx = df.index
    n = len(df)

    hours = pd.Series(idx.hour, index=idx)
    is_london_bar = (hours == int(london_hour)).values

    ret_asia = ind["ret_asia"].values
    threshold = ind["entry_threshold"].values
    atr_pct = ind["atr_pct"].values
    target_level = ind["us_close_level"].values
    close = df["close"].values

    valid = (
        ~np.isnan(atr_pct)
        & (atr_pct > 0)
        & ~np.isnan(ret_asia)
        & ~np.isnan(threshold)
        & (threshold > 0)
    )

    entry_cond = (
        is_london_bar
        & valid
        & (ret_asia < -threshold)
        & (np.abs(ret_asia) < 3.0 * threshold)
    )

    hold = int(hold_bars)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    target_price = np.nan

    for i in range(n):
        just_exited = False
        if in_position:
            bars_in_trade += 1
            reached_target = (not np.isnan(target_price)) and close[i] >= target_price
            timed_out = bars_in_trade >= hold
            if reached_target or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                target_price = np.nan
                just_exited = True

        if (not in_position) and (not just_exited) and entry_cond[i]:
            entries_arr[i] = True
            in_position = True
            bars_in_trade = 0
            target_price = target_level[i] if not np.isnan(target_level[i]) else np.nan

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)
    return entries, exits