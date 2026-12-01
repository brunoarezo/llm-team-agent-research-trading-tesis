import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_mult": (0.8, 2.5, "float"),
    "range_lookback": (10, 60, "int"),
    "hold_bars": (1, 4, "int"),
    "upper_frac": (0.4, 0.85, "float"),
}


def _session_date(df):
    return df.index.normalize()


def _first_bar_mask(df):
    dates = _session_date(df)
    return dates != pd.Series(dates, index=df.index).shift(1).values


def indicators(df, range_mult, range_lookback, hold_bars, upper_frac):
    dates = _session_date(df)
    is_first = _first_bar_mask(df)

    bar_range = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / bar_range.replace(0, np.nan)

    # Serie solo con el rango de las primeras barras (NaN en el resto)
    first_bar_range = bar_range.where(is_first)
    # Mediana móvil de los últimos range_lookback valores de primera-barra
    # (ffill solo arrastra valores ya conocidos de barras anteriores, no futuros)
    first_bar_range_hist = first_bar_range.ffill()
    median_first_range = first_bar_range_hist.rolling(
        window=range_lookback, min_periods=max(3, range_lookback // 3)
    ).median()
    # Se evalúa únicamente en la barra en curso usando la mediana calculada
    # con datos hasta la barra ANTERIOR (shift(1)) para no incluir el valor actual.
    median_first_range_prev = median_first_range.shift(1)

    # Retorno de la sesión previa completa: cierre de última barra de ayer
    # vs apertura de la primera barra de ayer, usando solo barras cerradas.
    session_id = dates.astype("int64")
    df_tmp = pd.DataFrame({
        "session": session_id,
        "open": df["open"].values,
        "close": df["close"].values,
    }, index=df.index)
    # Apertura de la primera barra de cada sesión (propagada hacia adelante
    # dentro de la sesión, nunca desde el futuro)
    session_open = df_tmp["open"].where(is_first).ffill()
    # Cierre de la última barra conocida hasta el momento (se usa shift para
    # tomar el último cierre de la sesión ANTERIOR una vez que cambia el día)
    last_close_prev_session = df["close"].where(
        dates != pd.Series(dates, index=df.index).shift(-1, fill_value=pd.NaT)
    )
    # En vez de mirar al futuro, reconstruimos el último close de la sesión
    # previa a partir del close de la barra inmediatamente anterior a la
    # primera barra del día actual (esa barra ya cerró).
    prev_last_close = df["close"].shift(1).where(is_first).ffill()
    prev_session_open = session_open.shift(1).where(is_first).ffill()
    # Mejor: open de la primera barra de la sesión anterior = valor de
    # session_open vigente justo antes de que cambie de sesión.
    prev_open_at_first_of_prev_session = session_open.shift(1)
    prev_open_for_today_first = prev_open_at_first_of_prev_session.where(is_first).ffill()

    prev_session_return = (prev_last_close - prev_open_for_today_first) / prev_open_for_today_first

    out = pd.DataFrame({
        "is_first_bar": is_first,
        "bar_range": bar_range,
        "close_pos_in_range": close_pos,
        "median_first_bar_range_prev": median_first_range_prev,
        "first_bar_bullish": (df["close"] > df["open"]) & (close_pos > upper_frac),
        "prev_session_return": prev_session_return,
        "first_bar_low": df["low"].where(is_first).ffill(),
    }, index=df.index)

    return out


def generate_signals(df, range_mult, range_lookback, hold_bars, upper_frac):
    ind = indicators(df, range_mult, range_lookback, hold_bars, upper_frac)

    is_first = ind["is_first_bar"]

    cond_bullish_first_bar = ind["first_bar_bullish"]
    cond_prev_session_up = ind["prev_session_return"] > 0
    cond_range_expansion = ind["bar_range"] > (range_mult * ind["median_first_bar_range_prev"])

    entry_signal_on_first_bar = (
        is_first
        & cond_bullish_first_bar
        & cond_prev_session_up
        & cond_range_expansion
        & ind["median_first_bar_range_prev"].notna()
        & ind["prev_session_return"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dates = _session_date(df)
    first_bar_low = ind["first_bar_low"]

    entry_positions = np.flatnonzero(entry_signal_on_first_bar.values)

    for pos in entry_positions:
        entries.iloc[pos] = True
        entry_date = dates[pos]
        stop_level = first_bar_low.iloc[pos]

        # Salida programada: barra número hold_bars después de la entrada,
        # dentro de la misma sesión.
        exit_pos = pos + hold_bars
        # Salida anticipada: primera barra, desde la siguiente a la entrada,
        # cuyo close caiga por debajo del mínimo de la primera barra del día,
        # siempre dentro de la misma sesión.
        early_exit_pos = None
        j = pos + 1
        while j < n and j <= exit_pos:
            if dates[j] != entry_date:
                break
            if df["close"].iloc[j] < stop_level:
                early_exit_pos = j
                break
            j += 1

        if early_exit_pos is not None:
            exits.iloc[early_exit_pos] = True
        else:
            if exit_pos < n and dates[exit_pos] == entry_date:
                exits.iloc[exit_pos] = True
            else:
                # Si la salida programada cruzaría de sesión, se sale en la
                # última barra disponible de la misma sesión de entrada.
                k = pos + 1
                last_same_session = pos
                while k < n and dates[k] == entry_date:
                    last_same_session = k
                    k += 1
                exits.iloc[last_same_session] = True

    return entries, exits