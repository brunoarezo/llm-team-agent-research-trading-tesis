import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barra_corte": (3, 14, "int"),
    "umbral_atr": (0.1, 1.5, "float"),
    "ma_n": (5, 40, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}

# Horario fijo de la sesion de contado europea (Xetra), expresado en minutos
# desde medianoche. Es un dato estructural del calendario de negociacion
# (no cambia con los datos ni se ajusta), no un parametro ni una estadistica
# calculada sobre la serie.
_SESSION_CLOSE_MINUTE = 17 * 60 + 30  # 17:30


def _session_key(df):
    return df.index.normalize()


def _atr14(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14, min_periods=14).mean()


def indicators(df, barra_corte, umbral_atr, ma_n, stop_atr):
    session = _session_key(df)

    # Posicion de la barra dentro de su sesion (0 = primera barra del dia).
    # cumcount() solo cuenta barras ya vistas hasta la actual: no usa nada
    # posterior a la barra en curso.
    bar_idx = df.groupby(session).cumcount().astype(float)

    atr14 = _atr14(df)
    ma = df["close"].rolling(ma_n, min_periods=ma_n).mean()

    # Cierre de la primera barra de cada sesion. Para cualquier barra de la
    # sesion (incluida la propia primera), este valor coincide con el de una
    # barra igual o anterior en el tiempo: nunca depende de barras futuras.
    first_close = df["close"].groupby(session).transform("first")
    ret_since_open = df["close"] - first_close

    minute_of_day = (df.index.hour * 60 + df.index.minute).astype(float)

    out = pd.DataFrame(index=df.index)
    out["bar_idx"] = bar_idx
    out["atr14"] = atr14
    out["ma"] = ma
    out["first_close"] = first_close
    out["ret_since_open"] = ret_since_open
    out["ret_vs_atr"] = ret_since_open / atr14.replace(0, np.nan)
    out["minute_of_day"] = minute_of_day
    return out


def generate_signals(df, barra_corte, umbral_atr, ma_n, stop_atr):
    ind = indicators(df, barra_corte, umbral_atr, ma_n, stop_atr)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    session = _session_key(df)
    close = df["close"]

    for _, idx in df.groupby(session).groups.items():
        in_position = False
        entry_price = np.nan

        for label in idx:
            bidx = ind.at[label, "bar_idx"]
            price = close.at[label]
            atr_val = ind.at[label, "atr14"]
            # El cierre de sesion se determina por el reloj de la propia
            # barra (hora fija conocida de antemano), nunca por cuantas
            # barras tiene el dia en total: eso evita usar informacion de
            # barras que todavia no han ocurrido.
            is_close_bar = ind.at[label, "minute_of_day"] >= _SESSION_CLOSE_MINUTE

            if not in_position:
                if bidx == barra_corte:
                    ret = ind.at[label, "ret_since_open"]
                    ma_val = ind.at[label, "ma"]
                    if (
                        pd.notna(ret)
                        and pd.notna(atr_val)
                        and pd.notna(ma_val)
                        and atr_val > 0
                        and ret > umbral_atr * atr_val
                        and price > ma_val
                    ):
                        entries.at[label] = True
                        in_position = True
                        entry_price = price
            else:
                stop_hit = (
                    pd.notna(atr_val)
                    and atr_val > 0
                    and (price - entry_price) < -stop_atr * atr_val
                )
                if is_close_bar or stop_hit:
                    exits.at[label] = True
                    in_position = False
                    entry_price = np.nan

    return entries, exits