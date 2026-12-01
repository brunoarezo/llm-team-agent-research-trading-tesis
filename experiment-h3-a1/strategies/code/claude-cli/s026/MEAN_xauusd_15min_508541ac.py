import pandas as pd

PARAM_SPACE = {
    "n_lookback": (3, 20, "int"),
    "n_vol": (10, 60, "int"),
    "k_pico": (1.5, 4.0, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, n_lookback, n_vol, k_pico, hold_bars):
    close = df["close"]
    high = df["high"]
    volume = df["volume"]

    ret = close.pct_change()

    # Media de tics de las últimas n_vol barras, calculada con datos hasta t-1
    # (causal: no incluye la barra actual en su propio promedio de referencia).
    vol_ma = volume.rolling(n_vol, min_periods=n_vol).mean().shift(1)

    # Barra de "cascada": tics muy por encima de lo normal + retorno negativo.
    spike_negative = (volume > k_pico * vol_ma) & (ret < 0)
    spike_flag = spike_negative.astype(float)

    # Cuántas barras de cascada hubo entre t-1 y t-n_lookback (ventana previa a t).
    spike_count_lookback = (
        spike_flag.shift(1).rolling(n_lookback, min_periods=n_lookback).sum()
    )

    # Cierre justo antes de que empezara la secuencia de n_lookback barras.
    ref_close = close.shift(n_lookback + 1)

    # Máximo de high en las n_lookback barras previas a la barra actual
    # (candidato a nivel de salida si esta barra resulta ser la entrada).
    exit_threshold_raw = high.shift(1).rolling(n_lookback, min_periods=n_lookback).max()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_ma"] = vol_ma
    out["spike_flag"] = spike_flag
    out["spike_count_lookback"] = spike_count_lookback
    out["ref_close"] = ref_close
    out["exit_threshold_raw"] = exit_threshold_raw
    return out


def generate_signals(df, n_lookback, n_vol, k_pico, hold_bars):
    ind = indicators(
        df, n_lookback=n_lookback, n_vol=n_vol, k_pico=k_pico, hold_bars=hold_bars
    )
    close = df["close"]
    volume = df["volume"]

    # (1) hubo al menos una barra de cascada (pico de tics + retorno negativo)
    #     en las últimas n_lookback barras cerradas.
    cond1 = ind["spike_count_lookback"] > 0

    # (2) la barra actual, ya cerrada, tiene volumen de tics por debajo de la
    #     media reciente: la actividad se ha agotado.
    cond2 = volume < ind["vol_ma"]

    # (3) el cierre actual sigue por debajo del cierre previo al inicio de la
    #     secuencia de caída (confirma que hubo desplazamiento neto a la baja).
    cond3 = close < ind["ref_close"]

    entries = (cond1 & cond2 & cond3).fillna(False)

    # Nivel de salida: máximo de high de las n_lookback barras previas a cada
    # entrada, propagado hacia adelante solo con ffill (nunca mira al futuro)
    # hasta que una nueva entrada lo actualice.
    threshold_at_entry = ind["exit_threshold_raw"].where(entries).ffill()
    exit_price = (close > threshold_at_entry).fillna(False)

    # Salida por tiempo: hold_bars barras después de cada entrada.
    exit_time = entries.shift(hold_bars, fill_value=False)

    exits = (exit_price | exit_time).fillna(False)

    return entries, exits