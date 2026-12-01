"""Tests de la capa de datos.

Los casos sintéticos verifican el comportamiento que decidió decisions/0011:
el relleno se filtra, las barras planas *con* volumen sobreviven, y la fecha de
inicio del universo es un piso que no se puede adelantar.
"""

import pandas as pd
import pytest

from team_agent.config.universe import BY_SYMBOL, EXPERIMENT_START, UNIVERSE
from team_agent.data.market_data import drop_padding, load, resample


def make_bars(rows, freq="5min", start="2024-01-01"):
    idx = pd.date_range(start, periods=len(rows), freq=freq, name="timestamp")
    return pd.DataFrame(rows, index=idx, columns=["open", "high", "low", "close", "volume"])


class TestDropPadding:
    def test_elimina_barras_planas_sin_volumen(self):
        df = make_bars([[10, 10, 10, 10, 0], [10, 12, 9, 11, 5]])
        assert len(drop_padding(df)) == 1

    def test_conserva_barra_plana_con_volumen(self):
        """Precio que no se movió pero hubo negociación: es una barra real."""
        df = make_bars([[10, 10, 10, 10, 7]])
        assert len(drop_padding(df)) == 1

    def test_conserva_barra_con_rango_y_sin_volumen(self):
        """Instrumentos sin volumen (índices, metales) solo se filtran por planitud."""
        df = make_bars([[10, 12, 9, 11, 0]])
        assert len(drop_padding(df)) == 1

    def test_no_altera_los_precios_conservados(self):
        df = make_bars([[10, 10, 10, 10, 0], [10, 12, 9, 11, 5]])
        assert drop_padding(df)["close"].tolist() == [11]


class TestResample:
    def test_agrega_ohlcv_correctamente(self):
        df = make_bars([[10, 15, 8, 12, 3], [12, 20, 11, 18, 4]])
        out = resample(df, "15min")
        assert len(out) == 1
        assert out.iloc[0]["open"] == 10  # primero
        assert out.iloc[0]["high"] == 20  # máximo
        assert out.iloc[0]["low"] == 8  # mínimo
        assert out.iloc[0]["close"] == 18  # último
        assert out.iloc[0]["volume"] == 7  # suma

    def test_descarta_periodos_vacios(self):
        """Tras filtrar relleno quedan huecos; no deben volver como NaN."""
        df = make_bars([[10, 12, 9, 11, 1]])
        df = pd.concat([df, make_bars([[10, 12, 9, 11, 1]], start="2024-01-05")])
        out = resample(df, "1h")
        assert len(out) == 2
        assert out.isna().sum().sum() == 0

    def test_rechaza_timeframe_no_soportado(self):
        with pytest.raises(ValueError, match="no soportado|not supported"):
            resample(make_bars([[10, 12, 9, 11, 1]]), "3min")


class TestUniverse:
    def test_no_hay_simbolos_duplicados(self):
        symbols = [i.symbol for i in UNIVERSE]
        assert len(symbols) == len(set(symbols))

    def test_fechas_de_inicio_bien_formadas(self):
        for inst in UNIVERSE:
            pd.Timestamp(inst.start)  # levanta si el formato es inválido

    @pytest.mark.parametrize("inst", UNIVERSE, ids=lambda i: i.symbol)
    def test_el_volumen_declarado_se_comprueba_CONTRA_LOS_DATOS(self, inst):
        """No basta con declararlo: se mide en el archivo.

        La decisión 0010 afirmó, a partir de un muestreo de pocas filas, que
        Brent y WTI traían volumen utilizable. Medido sobre el período completo
        en la fuente de entonces, tenían 0,5% y 1,0% de barras con volumen. La
        afirmación vivió diez días en el registro porque ningún test la
        contrastaba con los datos (decisions/0037).

        Se exige volumen no nulo en la mayoría de las barras Y variedad
        suficiente: `gdaxi` llegó a tener 16 valores distintos en ocho años, que
        es una columna presente e inservible.
        """
        df = load(inst.symbol, "1h")
        v = df["volume"]
        proporcion = (v > 0).mean()

        if inst.has_volume:
            assert proporcion > 0.95, (
                f"{inst.symbol} se declara con volumen y solo el {proporcion:.1%} "
                f"de sus barras lo trae"
            )
            assert v.nunique() > 100, (
                f"{inst.symbol} tiene volumen en {proporcion:.1%} de las barras "
                f"pero solo {v.nunique()} valores distintos: es inservible"
            )
        else:
            assert proporcion < 0.5 or v.nunique() <= 100

    def test_no_hay_dos_instrumentos_con_los_mismos_datos(self):
        """`mes` y `sp500` eran el MISMO archivo, byte a byte, en las dos fuentes.

        Contarlos aparte habría duplicado un instrumento y hecho pasar por
        diversificación lo que era la misma serie (decisions/0037).
        """
        huellas: dict[tuple, str] = {}
        for inst in UNIVERSE:
            df = load(inst.symbol, "1h")
            # Basta una huella barata: longitud y unos cuantos cierres.
            huella = (len(df), *df["close"].iloc[::5000].round(6).tolist())
            anterior = huellas.get(huella)
            assert anterior is None, f"{inst.symbol} y {anterior} son la misma serie"
            huellas[huella] = inst.symbol

    def test_todos_arrancan_dentro_del_periodo_experimental(self):
        """decisions/0013: período común desde 2018.

        `xauusd` arranca cuatro meses más tarde porque la fuente primaria no
        tiene antes; el resto en enero. Lo que se exige es que ninguno empiece
        ANTES del período, que es lo que rompería la comparabilidad.
        """
        for inst in UNIVERSE:
            assert inst.start >= EXPERIMENT_START, inst.symbol

    def test_by_symbol_cubre_todo_el_universo(self):
        assert set(BY_SYMBOL) == {i.symbol for i in UNIVERSE}

    def test_cohortes_validas_y_recuentos(self):
        from team_agent.config.universe import AMPLIACION, COHORTS, NUCLEO

        assert all(i.cohort in COHORTS for i in UNIVERSE)
        assert len(NUCLEO) == 19 and len(AMPLIACION) == 16
        assert len(UNIVERSE) == 35
        assert set(NUCLEO).isdisjoint(AMPLIACION)

    def test_el_nucleo_son_los_19_originales(self):
        from team_agent.config.universe import NUCLEO

        assert {"eurusd", "sp500", "ndx", "xauusd", "xtiusd"} <= set(NUCLEO)
        assert "btcusd" not in NUCLEO and "nvda" not in NUCLEO

    @pytest.mark.parametrize("simbolo,clase,start", [
        ("nvda", "stocks_us", "2018-01-01"), ("qqq", "stocks_us", "2018-05-07"),
        ("btcusd", "crypto", "2018-01-01"), ("ethusd", "crypto", "2021-03-01"),
        ("xrpusd", "crypto", "2021-03-01"), ("ltcusd", "crypto", "2021-03-01"),
        ("bnbusd", "crypto", "2021-06-15"),
        ("adausd", "crypto", "2021-06-15"), ("solusd", "crypto", "2022-03-14"),
        ("us30", "index_us", "2018-01-01"), ("uk100", "index_intl", "2018-01-01"),
    ])
    def test_la_ampliacion_declara_clase_y_fecha_de_inicio(self, simbolo, clase, start):
        inst = BY_SYMBOL[simbolo]
        assert (inst.asset_class, inst.start, inst.cohort) == (clase, start, "ampliacion")

    def test_los_datos_cubren_la_fecha_de_inicio_declarada(self):
        """Un `start` posterior al primer dato deja parquet sin usar; anterior lo inventa."""
        for inst in UNIVERSE:
            df = load(inst.symbol, "1h")
            assert df.index[0] >= pd.Timestamp(inst.start), inst.symbol
            assert df.index[0] < pd.Timestamp(inst.start) + pd.Timedelta(days=14), (
                f"{inst.symbol}: el primer dato usable ({df.index[0]}) queda lejos de su start")

    @pytest.mark.parametrize("inst", [i for i in UNIVERSE if i.cohort == "ampliacion"], ids=lambda i: i.symbol)
    def test_la_ampliacion_no_tiene_meses_ralos(self, inst):
        """El terminal tiene ETH/XRP/LTC con ~259 barras por AÑO hasta 2020 y horarias
        sintetizadas hasta 2021-02: pasan cualquier prueba de fecha de inicio y son
        inservibles como M5 (decisions/0133). Un mes con menos de la mitad de las
        barras habituales delata datos que no son del timeframe base."""
        df = load(inst.symbol, "1h")
        por_mes = df.groupby(df.index.to_period("M")).size().iloc[1:-1]  # primer y ultimo mes son parciales
        ralos = por_mes[por_mes < 0.5 * por_mes.median()]
        assert ralos.empty, f"{inst.symbol}: meses con menos de la mitad de lo habitual: {ralos.to_dict()}"

    def test_crypto_no_deja_de_cotizar_en_fin_de_semana(self):
        df = load("btcusd", "1h")
        assert (df.index.dayofweek >= 5).any()

    def test_las_acciones_solo_tienen_barras_de_sesion(self):
        df = load("aapl", "1h")
        assert df.index.hour.nunique() <= 8  # sesión regular ≈ 6,5 h
