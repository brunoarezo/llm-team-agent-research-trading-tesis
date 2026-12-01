import numpy as np
import pandas as pd

# Supuestos de calendario (información pública, no derivada de los datos):
# sesión regular de 6.5 horas (9:30-16:00) con barras de 30 minutos ->
# 13 barras por sesión completa (posiciones 0..12 contando desde la apertura).
BARS_PER_SESSION = 13
LAST_POS = BARS_PER_SESSION - 1       # posición 12 -> última barra de la sesión
ANTEPENULTIMA_POS = BARS_PER_SESSION - 3  # posición 10 -> antepenúltima barra

PARAM_SPACE = {
    "umbral_arrastre": (0.25, 1.5, "float"),
    "vol_lookback": (10, 90, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, umbral_arrastre, vol_lookback, hold_bars):
    dates = pd.Series(df.index.date, index=df.index)

    # Posición de la barra dentro de su propia sesión, contando SOLO desde el
    # inicio del día (cumcount únicamente usa filas ya vistas, nunca futuras).
    bar_num = dates.groupby(dates).cumcount()
    bar_num.index = df.index

    # Apertura del día: el primer open conocido de la sesión, válido para
    # cualquier barra posterior (incluida la primera) sin mirar al futuro.
    day_open = df.groupby(dates)["open"].transform("first")

    cum_ret_open = (df["close"] - day_open) / day_open

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    bar_pos_range = (df["close"] - df["low"]) / bar_range

    # Retorno diario completo (solo se usa para días PASADOS, nunca para el
    # día en curso: se calcula a nivel diario y luego se desplaza 1 día).
    daily = df.groupby(dates).agg(d_open=("open", "first"), d_close=("close", "last"))
    daily["ret"] = (daily["d_close"] - daily["d_open"]) / daily["d_open"]
    min_p = max(5, vol_lookback // 2)
    daily["vol_roll"] = daily["ret"].rolling(vol_lookback, min_periods=min_p).std()
    # shift(1): el valor asignado al día D usa solo retornos hasta el día D-1.
    daily["vol_prior"] = daily["vol_roll"].shift(1)

    vol_threshold = dates.map(daily["vol_prior"])
    vol_threshold.index = df.index

    is_antepenultima = bar_num == ANTEPENULTIMA_POS
    is_last = bar_num == LAST_POS

    out = pd.DataFrame(
        {
            "bar_num": bar_num,
            "day_open": day_open,
            "cum_ret_open": cum_ret_open,
            "bar_pos_range": bar_pos_range,
            "vol_threshold": vol_threshold,
            "is_antepenultima": is_antepenultima,
            "is_last": is_last,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_arrastre, vol_lookback, hold_bars):
    ind = indicators(df, umbral_arrastre, vol_lookback, hold_bars)

    valid_vol = ind["vol_threshold"].notna()
    arrastre_cond = ind["cum_ret_open"] < (-umbral_arrastre * ind["vol_threshold"])
    tercio_inferior = ind["bar_pos_range"] <= (1.0 / 3.0)

    entries = (
        ind["is_antepenultima"].fillna(False)
        & valid_vol
        & arrastre_cond.fillna(False)
        & tercio_inferior.fillna(False)
    )

    n = len(df)
    exits = pd.Series(False, index=df.index)

    # Desde la antepenúltima barra hasta la última de la sesión hay como
    # máximo 2 barras (penúltima, última). La salida ocurre en la primera
    # de: hold_bars barras desde la entrada, o el cierre de la sesión.
    max_offset_to_session_close = LAST_POS - ANTEPENULTIMA_POS
    offset = min(int(hold_bars), max_offset_to_session_close)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + offset
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits