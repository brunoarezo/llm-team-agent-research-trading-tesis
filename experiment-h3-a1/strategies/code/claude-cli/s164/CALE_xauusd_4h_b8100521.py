import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d_entrada": (0, 1, "int"),     # 0=lunes, 1=martes
    "d_salida": (3, 4, "int"),      # 3=jueves, 4=viernes
    "n_ma": (20, 100, "int"),       # media larga para confirmar tendencia
    "tp_atr": (0.5, 4.0, "float"),  # take-profit en múltiplos de ATR(14)
}


def _base_series(df, n_ma):
    """Cálculos causales compartidos entre indicators() y generate_signals()."""
    close = df["close"]
    high = df["high"]
    low = df["low"]

    dow = pd.Series(df.index.dayofweek, index=df.index)

    # día calendario de cada barra (para agrupar y detectar primera barra del día)
    day_key = pd.Series(df.index.floor("D"), index=df.index)
    first_bar_of_day = (day_key != day_key.shift(1)).fillna(True)

    # cierre diario (último cierre observado cada día calendario)
    daily_close = close.groupby(day_key.values).last()
    daily_index = pd.DatetimeIndex(daily_close.index)
    daily_dow = daily_index.dayofweek
    friday_close_daily = daily_close.where(daily_dow == 4)
    # último cierre de viernes conocido, disponible recién al INICIO del día
    # siguiente (shift(1) sobre la serie diaria -> nunca usa el propio día)
    ref_friday_close_daily = friday_close_daily.ffill().shift(1)
    ref_friday_close = pd.Series(
        ref_friday_close_daily.reindex(day_key.values).values, index=df.index
    )

    # ATR(14) clásico, usando solo el cierre previo (shift(1))
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    # retorno acumulado desde el cierre del viernes anterior, evaluado con
    # la barra previa ya cerrada (nunca con la barra en curso)
    ret_since_friday = close.shift(1) / ref_friday_close - 1

    price_above_ma_prev = close.shift(1) > ma.shift(1)

    return {
        "dow": dow,
        "first_bar_of_day": first_bar_of_day,
        "ma": ma,
        "atr14": atr14,
        "ref_friday_close": ref_friday_close,
        "ret_since_friday": ret_since_friday,
        "price_above_ma_prev": price_above_ma_prev,
    }


def indicators(df, d_entrada, d_salida, n_ma, tp_atr):
    close = df["close"]
    base = _base_series(df, n_ma)

    entries_raw = (
        base["first_bar_of_day"]
        & (base["dow"] == d_entrada)
        & (base["ret_since_friday"] < 0)
        & (base["price_above_ma_prev"])
    ).fillna(False)

    # precio de referencia de entrada, propagado hacia adelante (causal)
    entry_price_ref = close.where(entries_raw).ffill()
    price_gain_since_entry = close - entry_price_ref
    tp_level = tp_atr * base["atr14"]

    out = pd.DataFrame(
        {
            "dow": base["dow"],
            "first_bar_of_day": base["first_bar_of_day"].astype(int),
            "close_ma": base["ma"],
            "atr14": base["atr14"],
            "ref_friday_close": base["ref_friday_close"],
            "ret_since_friday": base["ret_since_friday"],
            "entry_price_ref": entry_price_ref,
            "price_gain_since_entry": price_gain_since_entry,
            "tp_level": tp_level,
            "exit_day_flag": (base["dow"].shift(1) == d_salida).astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, d_entrada, d_salida, n_ma, tp_atr):
    close = df["close"]
    base = _base_series(df, n_ma)

    entries = (
        base["first_bar_of_day"]
        & (base["dow"] == d_entrada)
        & (base["ret_since_friday"] < 0)
        & (base["price_above_ma_prev"])
    ).fillna(False)

    # salida calendario: primera barra del día siguiente al día d_salida
    # (equivale a cerrar al final de d_salida, ejecutado en la barra
    # siguiente disponible; usa solo dow.shift(1), backward-looking)
    exit_calendar = (
        base["first_bar_of_day"] & (base["dow"].shift(1) == d_salida)
    ).fillna(False)

    # take-profit: retorno acumulado desde la entrada supera tp_atr * ATR(14)
    entry_price_ref = close.where(entries).ffill()
    price_gain_since_entry = close - entry_price_ref
    tp_exit = (price_gain_since_entry > (tp_atr * base["atr14"])).fillna(False)

    exits = (exit_calendar | tp_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits