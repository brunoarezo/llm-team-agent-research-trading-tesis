"""Las ideas tienen que apuntar a instrumentos que existen, y ejecutarse en ellos.

El Researcher pedía "ideas de estrategia de trading" sin decir sobre qué, y
todas se backtesteaban sobre el instrumento de la sesión. Una tesis sobre
futuros del VIX y otra sobre la curva 2s10s se midieron sobre oro y dieron
Sharpe de 1,35 y 1,13 que no describían nada (decisions/0036).
"""

from __future__ import annotations

import pytest

from team_agent.agents.researcher import instrumentos_no_disponibles
from team_agent.config.mercado_disponible import (
    TIMEFRAMES,
    describe_universo,
    instrumentos_validos,
)
from team_agent.config.universe import UNIVERSE
from team_agent.data.provider import instrumento_de
from team_agent.schemas.strategy import StrategyIdea


def idea(instrumentos, tf="1h") -> StrategyIdea:
    return StrategyIdea(
        name="x", source="self-generated", type="momentum", rationale="r",
        entry_condition="a", exit_condition="b", instruments=instrumentos,
        timeframe=tf, risk_profile="moderate", regime_fit=["bull"], param_hints={},
    )


class TestDescripcionDelUniverso:
    """Lo que el modelo necesita saber para no proponer lo inejecutable."""

    def test_lista_todos_los_instrumentos(self):
        texto = describe_universo()
        for i in UNIVERSE:
            assert i.symbol in texto, f"{i.symbol} no aparece en el prompt"

    def test_marca_los_que_no_traen_volumen(self):
        """Si alguno no lo trae hay que decirlo; si todos lo traen, no sobra texto.

        Con la fuente primaria actual lo traen los 19, así que el aviso no debe
        aparecer: una lista vacía con su párrafo de advertencia es ruido que el
        modelo tiene que descartar.
        """
        texto = describe_universo()
        sin_volumen = [i.symbol for i in UNIVERSE if not i.has_volume]
        if sin_volumen:
            assert "NO traen volumen" in texto
            for s in sin_volumen:
                assert s in texto
        else:
            assert "NO traen volumen" not in texto
            assert "(sin volumen)" not in texto

    def test_explica_que_el_volumen_es_de_tics(self):
        """Es un proxy de actividad, no contratos negociados."""
        texto = " ".join(describe_universo().lower().split())
        assert "tics" in texto and "no contratos negociados" in texto

    def test_declara_los_timeframes(self):
        texto = describe_universo()
        for tf in TIMEFRAMES:
            assert tf in texto

    def test_dice_que_datos_NO_hay(self):
        """Es lo que evita que proponga curva de tipos, VIX o fundamentales."""
        # Se normalizan los espacios: el texto va justificado y una expresion
        # puede quedar partida por un salto de linea.
        texto = " ".join(describe_universo().lower().split())
        for ausente in ("curva de futuros", "opciones", "vix", "libro de órdenes",
                        "fundamentales", "curva de tipos"):
            assert ausente in texto, f"no advierte de que no hay {ausente}"

    def test_prohibe_lo_que_necesita_TRES_o_mas_activos(self):
        """El contrato llega hasta dos instrumentos (decisions/0043).

        Los pares sí caben; lo que no es rankear entre varios ni carteras con
        varias patas de cobertura.
        """
        texto = " ".join(describe_universo().lower().split())
        for forma in ("transversal", "rotación", "más de dos instrumentos"):
            assert forma in texto, f"no descarta las estrategias de tipo {forma}"

    def test_ofrece_los_pares_y_advierte_de_su_limitacion(self):
        """Sin ratio de cobertura, solo caben pares de escala comparable."""
        texto = " ".join(describe_universo().lower().split())
        assert "pares" in texto and "dos instrumentos" in texto
        assert "50% en cada pata" in texto
        assert "escala y comportamiento comparables" in texto

    def test_declara_el_coste_de_cada_instrumento(self):
        from team_agent.config.mercado_disponible import describe_universo
        from team_agent.config.universe import UNIVERSE

        texto = describe_universo()
        assert "COSTE POR OPERACIÓN" in texto
        for i in UNIVERSE:
            assert f"{i.symbol} (" in texto
        assert "bps" in texto
        assert "sobreviva al doble" in texto

    def test_el_coste_se_lee_de_costs_y_no_a_mano(self, monkeypatch):
        from team_agent.config import costs
        from team_agent.config.mercado_disponible import describe_universo

        monkeypatch.setitem(costs.COSTS, "eurusd", costs._c(41.0, 0.0))
        assert "eurusd (82.0 bps)" in describe_universo()

    def test_nombra_las_clases_nuevas_y_no_deja_claves_crudas(self):
        texto = describe_universo()
        assert "Acciones de EE. UU.:" in texto and "Criptomonedas:" in texto
        assert "stocks_us" not in texto and "crypto:" not in texto

    def test_avisa_de_la_sesion_de_las_acciones_y_del_24_7_de_la_crypto(self):
        texto = " ".join(describe_universo().lower().split())
        assert "sesión regular" in texto and "gap" in texto
        assert "24 horas" in texto and "fines de semana" in texto
        assert "hasta 2020" in texto and "btc" in texto

    def test_avisa_de_los_instrumentos_de_historia_corta_con_su_fecha(self):
        texto = describe_universo()
        for simbolo, fecha in (("solusd", "2022-03-14"), ("bnbusd", "2021-06-15"),
                               ("adausd", "2021-06-15"), ("ethusd", "2021-03-01"),
                               ("xrpusd", "2021-03-01"), ("ltcusd", "2021-03-01")):
            assert f"{simbolo} (desde {fecha})" in texto
        # xauusd y qqq arrancan solo unos meses tarde: no son historia corta.
        assert "xauusd (desde" not in texto and "qqq (desde" not in texto

    def test_la_historia_corta_pide_emparejar_instrumentos_de_fechas_parecidas(self):
        texto = " ".join(describe_universo().lower().split())
        assert "si emparejas dos instrumentos, que arranquen en fechas parecidas" in texto
        assert "un par solo usa las barras comunes" in texto
        assert "recorta el tramo de ajuste del otro" in texto

    def test_la_sesion_de_las_acciones_son_seis_horas_y_media(self):
        texto = " ".join(describe_universo().split())
        assert "unas 6,5 h por día hábil (7 barras de 1h)" in texto
        assert "unas 7 h" not in texto

    def test_el_bloque_de_notas_y_los_pares_no_tienen_lineas_kilometricas(self):
        texto = describe_universo()
        notas = texto[texto.index("NOTAS SOBRE"):texto.index("No hay nada más")]
        pares = texto[texto.index("Un par se invierte"):texto.index("Siguen siendo imposibles")]
        for linea in (notas + pares).splitlines():
            assert len(linea) <= 84, linea

    def test_los_pares_admiten_acciones_y_crypto_entre_si(self):
        texto = " ".join(describe_universo().lower().split())
        assert "dos acciones" in texto and "dos criptomonedas" in texto


class TestFiltroDeInstrumentos:
    """Filtro mecánico, como el deduplicado: no juzga la idea, comprueba datos."""

    def test_una_idea_del_universo_pasa(self):
        assert instrumentos_no_disponibles(idea(["xauusd"])) == []

    def test_una_idea_de_otro_mercado_se_detecta(self):
        fuera = instrumentos_no_disponibles(idea(["vix", "spy", "xauusd"]))
        assert fuera == ["spy", "vix"]

    def test_no_distingue_mayusculas(self):
        assert instrumentos_no_disponibles(idea(["XAUUSD", "EurUsd"])) == []

    @pytest.mark.parametrize("simbolo", [i.symbol for i in UNIVERSE])
    def test_todos_los_del_universo_son_aceptados(self, simbolo):
        assert instrumentos_no_disponibles(idea([simbolo])) == []


class TestEncaminamiento:
    def test_la_idea_decide_su_instrumento_y_timeframe(self):
        assert instrumento_de(idea(["eurusd"], tf="4h"), None) == ("eurusd", "4h")

    def test_se_toma_el_primero_de_los_declarados(self):
        """Evaluarla en todos sería sesgo de selección.

        Probar la misma idea en diez activos y quedarse con donde mejor salga es
        exactamente lo que el Deflated Sharpe penaliza (decisions/0018).
        """
        assert instrumento_de(idea(["xagusd", "xauusd", "eurusd"]), None)[0] == "xagusd"

    def test_normaliza_a_minusculas(self):
        assert instrumento_de(idea(["XAUUSD"]), None)[0] == "xauusd"


class TestProveedor:
    def test_rechaza_un_instrumento_de_fuera(self):
        from team_agent.data.provider import SplitProvider

        with pytest.raises(KeyError, match="no está en el universo"):
            SplitProvider().get("vix", "1h")

    def test_rechaza_un_timeframe_no_admitido(self):
        from team_agent.data.provider import SplitProvider

        with pytest.raises(KeyError, match="no admitido"):
            SplitProvider().get("xauusd", "1d")

    def test_el_universo_del_prompt_y_el_del_proveedor_son_el_mismo(self):
        """Si se separaran, el modelo propondría algo que el runner no sabe cargar."""
        assert instrumentos_validos() == {i.symbol for i in UNIVERSE}


class TestRequisitoDeEvidencia:
    """El Researcher tiene que saber cuántas veces debe operar una idea.

    Sin el dato proponía familias **imposibles de aprobar antes de escribir una
    línea**: una estrategia de calendario mensual produce ~48 operaciones por
    tramo contra un piso de 50, y una estacional tipo *sell in May*, cuatro.
    Tres de las veinte ideas de una sesión eran de ese tipo (decisions/0042).
    """

    def test_declara_el_piso_de_operaciones(self):
        from team_agent.config.gates import MIN_TRADES

        texto = describe_universo()
        assert f"{MIN_TRADES['default']} operaciones" in texto

    def test_el_piso_se_lee_de_gates_y_no_esta_escrito_a_mano(self, monkeypatch):
        """Si el umbral cambia, el prompt tiene que cambiar con él.

        Un número copiado a mano haría que el modelo propusiera contra un
        requisito que ya no existe.
        """
        from team_agent.config import gates, mercado_disponible

        monkeypatch.setitem(gates.MIN_TRADES, "default", 123)
        monkeypatch.setattr(mercado_disponible, "MIN_OPERACIONES",
                            gates.MIN_TRADES["default"])
        assert "123 operaciones" in describe_universo()

    def test_desaconseja_explicitamente_las_estacionales(self):
        texto = " ".join(describe_universo().lower().split())
        for familia in ("sell in may", "halloween", "trimestral o estacional"):
            assert familia in texto, f"no desaconseja {familia}"

    def test_da_la_aritmetica_y_no_solo_la_regla(self):
        """Una regla sin el cálculo obliga al modelo a adivinar la frecuencia."""
        texto = " ".join(describe_universo().lower().split())
        assert "mensual" in texto and "~48" in texto
        assert "cuatro años" in texto
