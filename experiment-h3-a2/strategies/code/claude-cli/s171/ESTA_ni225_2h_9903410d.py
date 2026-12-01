import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "day_a": (0, 4, "int"),        # dia habil 1 (0=lunes ... 4=viernes)
    "day_b": (0, 4, "int"),        # dia habil 2
    "ret_max": (-0.03, 0.03, "float"),   # retorno maximo admitido de la sesion previa
    "stop_atr": (0.5, 4.0, "float"),     # multiplo de ATR para el stop
    "hold_bars": (1, 6, "int"),          # barras de 2h a mantener desde la entrada
}

_ATR_N = 14  # ventana fija del ATR (no es libre, no cuenta como parametro)


def _base_frames(df):
    """Construye, de forma causal, las series de apoyo comunes a
    indicators() y generate_signals(). Nada aqui usa .shift(-n),
    tamanos de grupo completos ni agregados 'last' sobre el dia en curso."""

    day_key = pd.Series(df.index.normalize(), index=df.index)
    grouped = df.groupby(day_key)

    # Posicion de la barra dentro de la sesion: cumcount solo mira hacia
    # atras (incluye la barra actual), nunca el tamano final del dia.
    bar_pos_in_day = grouped.cumcount()
    is_first_bar = bar_pos_in_day == 0
    is_second_bar = bar_pos_in_day == 1

    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Minimo de la sesion "hasta ahora": cummin solo usa barras ya vistas.
    session_low_so_far = grouped["low"].cummin()

    # Agregados por dia completo (open del primer tick, close del ultimo),
    # construidos a nivel diario y luego DESPLAZADOS un dia entero: al
    # generar la senal del dia D solo se usa el dia D-1, que ya esta
    # cerrado por completo cuando empieza D. No se usa el 'last' del
    # propio dia en curso (eso si seria fuga de futuro).
    daily_open = df.groupby(day_key)["open"].first()
    daily_close = df.groupby(day_key)["close"].last()
    prev_day_open = daily_open.shift(1)
    prev_day_close = daily_close.shift(1)
    prev_day_return_daily = prev_day_close / prev_day_open - 1.0

    prev_day_return = day_key.map(prev_day_return_daily)

    # ATR causal estandar (usa solo el cierre de la barra anterior).
    prev_close_bar = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close_bar).abs(),
            (df["low"] - prev_close_bar).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=_ATR_N, min_periods=_ATR_N).mean()

    return {
        "day_key": day_key,
        "bar_pos_in_day": bar_pos_in_day,
        "is_first_bar": is_first_bar,
        "is_second_bar": is_second_bar,
        "dow": dow,
        "session_low_so_far": session_low_so_far,
        "prev_day_return": prev_day_return,
        "atr": atr,
    }


def indicators(df, day_a, day_b, ret_max, stop_atr, hold_bars):
    base = _base_frames(df)
    out = pd.DataFrame(index=df.index)
    out["dow"] = base["dow"]
    out["bar_pos_in_day"] = base["bar_pos_in_day"]
    out["prev_day_return"] = base["prev_day_return"]
    out["session_low_so_far"] = base["session_low_so_far"]
    out["atr"] = base["atr"]
    return out


def generate_signals(df, day_a, day_b, ret_max, stop_atr, hold_bars):
    base = _base_frames(df)
    day_key = base["day_key"]
    is_first_bar = base["is_first_bar"]
    is_second_bar = base["is_second_bar"]
    dow = base["dow"]
    session_low_so_far = base["session_low_so_far"]
    prev_day_return = base["prev_day_return"]
    atr = base["atr"]

    dias_elegibles = {int(day_a), int(day_b)}

    entries = (
        is_second_bar
        & dow.isin(dias_elegibles)
        & prev_day_return.notna()
        & (prev_day_return <= ret_max)
    )
    entries = entries.fillna(False)

    # Referencias fijadas EN el momento de la entrada (no se recalculan
    # despues): minimo de la sesion visto hasta entrar, ATR de entrada,
    # y el dia calendario en el que se abrio la posicion. ffill solo
    # propaga hacia adelante valores ya conocidos (permitido); nunca
    # se usa bfill.
    reference_low = session_low_so_far.where(entries).ffill()
    atr_entry = atr.where(entries).ffill()
    entry_day = day_key.where(entries).ffill()

    valid_ref = entry_day.notna()

    stop_level = reference_low - stop_atr * atr_entry
    exits_stop = valid_ref & (day_key == entry_day) & (df["low"] < stop_level)

    # Salida por tiempo: exactamente hold_bars barras de 2h despues de
    # cada entrada. shift(hold_bars) con hold_bars positivo solo mueve
    # informacion PASADA hacia adelante, no usa nada futuro.
    exits_time = entries.shift(hold_bars, fill_value=False)

    # Cierre de seguridad: si por lo que sea seguimos "dentro" al llegar
    # la primera barra de un dia distinto al de la entrada, se fuerza el
    # cierre ahi (evita arrastrar riesgo overnight). Esto solo compara la
    # fecha de la barra actual (dato presente) con la fecha de una
    # entrada ya ocurrida (dato pasado); no mira ninguna barra futura.
    exits_daychange = valid_ref & is_first_bar & (day_key != entry_day)

    exits = (exits_stop | exits_time.fillna(False) | exits_daychange) & valid_ref
    exits = exits.fillna(False)

    return entries, exits