"""Tests de la serialización de la Team Memory y de su cota dura."""

import pytest
from pydantic import ValidationError

from team_agent.config.settings import DESIGN_RULES_MAX
from team_agent.persistence.team_memory_io import (
    load_team_memory,
    memory_path,
    save_team_memory,
)
from team_agent.schemas.memory import DesignRule, TeamMemory


def regla(n_support=1, session=1, kind="sterile", pattern="x", scope=None,
          n_contradict=0):
    return DesignRule(kind=kind, pattern=pattern, n_support=n_support,
                      n_contradict=n_contradict,
                      session_added=session, scope=scope or {"symbol": "xauusd"})


class TestArranqueEnCero:
    def test_sin_archivo_la_memoria_nace_vacia(self, tmp_path):
        """Es el estado normal de la sesión 1, no un error (decisions/0004)."""
        m = load_team_memory("claude", tmp_path)
        assert m.team_name == "claude"
        assert m.design_rules == []
        assert m.active_strategies == []
        assert m.vetoed_strategies == []
        assert m.total_sessions == 0


class TestIdaYVuelta:
    def test_conserva_el_contenido(self, tmp_path):
        m = TeamMemory(team_name="mix", total_sessions=3, total_ideas_generated=45)
        m.add_design_rule(regla(n_support=7, pattern="momentum en FX 15min"))
        save_team_memory(m, tmp_path)

        cargada = load_team_memory("mix", tmp_path)
        assert cargada.total_sessions == 3
        assert len(cargada.design_rules) == 1
        assert cargada.design_rules[0].pattern == "momentum en FX 15min"

    def test_escribe_donde_corresponde(self, tmp_path):
        m = TeamMemory(team_name="gpt")
        destino = save_team_memory(m, tmp_path)
        assert destino == memory_path("gpt", tmp_path)
        assert destino.exists()

    def test_no_deja_temporales(self, tmp_path):
        save_team_memory(TeamMemory(team_name="kimi"), tmp_path)
        assert list((tmp_path / "memory").glob("*.tmp")) == []

    def test_los_equipos_no_se_pisan(self, tmp_path):
        save_team_memory(TeamMemory(team_name="claude", total_sessions=5), tmp_path)
        save_team_memory(TeamMemory(team_name="gpt", total_sessions=9), tmp_path)
        assert load_team_memory("claude", tmp_path).total_sessions == 5
        assert load_team_memory("gpt", tmp_path).total_sessions == 9


class TestCotaDura:
    def test_pydantic_impide_exceder_el_limite(self):
        """El límite es estructural, no una convención que el agente deba respetar."""
        with pytest.raises(Exception):
            TeamMemory(
                team_name="claude",
                design_rules=[regla(pattern=f"r{i}") for i in range(DESIGN_RULES_MAX + 1)],
            )

    def test_desaloja_la_regla_con_menos_respaldo(self):
        m = TeamMemory(team_name="claude")
        for i in range(DESIGN_RULES_MAX):
            m.add_design_rule(regla(n_support=i + 10, pattern=f"r{i}"))

        desalojada = m.add_design_rule(regla(n_support=999, pattern="nueva"))
        assert len(m.design_rules) == DESIGN_RULES_MAX
        assert desalojada.n_support == 10
        assert any(r.pattern == "nueva" for r in m.design_rules)

    def test_una_regla_mas_debil_que_todas_no_entra(self):
        m = TeamMemory(team_name="claude")
        for i in range(DESIGN_RULES_MAX):
            m.add_design_rule(regla(n_support=100, pattern=f"r{i}"))

        rechazada = m.add_design_rule(regla(n_support=1, pattern="debil"))
        assert rechazada.pattern == "debil"
        assert not any(r.pattern == "debil" for r in m.design_rules)


class TestDescongelarPorCobertura:
    """La memoria lleva congelada desde la sesión 75: 37 de las 40 reglas son de
    sesiones <= 74, y hubo 625 descartes por "memoria llena" contra 45
    admisiones. El bloqueo es la REGLA DE ADMISIÓN, no el contenido
    (decisions/0149)."""

    def _llena(self, **kw):
        m = TeamMemory(team_name="claude")
        for i in range(DESIGN_RULES_MAX):
            m.add_design_rule(regla(n_support=50, session=i + 1, pattern=f"r{i}",
                                    scope={"symbol": "xauusd"}))
        return m

    def test_sin_cobertura_la_v1_queda_intacta(self):
        """El brazo `completa` tiene que producir el mismo desalojo de siempre."""
        m = self._llena()
        rechazada = m.add_design_rule(regla(n_support=1, pattern="debil"))
        assert rechazada.pattern == "debil"
        assert not any(r.pattern == "debil" for r in m.design_rules)

    def test_con_cobertura_la_nueva_siempre_entra(self):
        """Lo contrario es lo que congeló la memoria: una regla de la sesión 230
        nace con menos respaldo acumulado que una de la 12 y nunca entra."""
        m = self._llena()
        fuera = m.add_design_rule(regla(n_support=1, pattern="nueva"),
                                  cobertura=lambda r: 7)
        assert any(r.pattern == "nueva" for r in m.design_rules)
        assert fuera is not None and fuera.pattern != "nueva"
        assert len(m.design_rules) == DESIGN_RULES_MAX

    def test_sale_primero_la_dormida_aunque_tenga_mas_respaldo(self):
        """Una regla cuyo ámbito lleva 30 sesiones sin un solo envío no puede
        estar guiando nada, por mucho respaldo histórico que acumule."""
        m = TeamMemory(team_name="claude")
        m.add_design_rule(regla(n_support=99, session=1, pattern="dormida",
                                scope={"symbol": "ni225"}))
        for i in range(DESIGN_RULES_MAX - 1):
            m.add_design_rule(regla(n_support=2, session=i + 2, pattern=f"viva{i}",
                                    scope={"symbol": "xauusd"}))

        def cobertura(r):
            return 0 if r.scope.get("symbol") == "ni225" else 30

        fuera = m.add_design_rule(regla(n_support=1, pattern="nueva"), cobertura=cobertura)
        assert fuera.pattern == "dormida"

    def test_entre_cubiertas_sale_la_de_menor_evidencia_neta(self):
        m = TeamMemory(team_name="claude")
        m.add_design_rule(regla(n_support=10, n_contradict=9, session=1, pattern="floja"))
        for i in range(DESIGN_RULES_MAX - 1):
            m.add_design_rule(regla(n_support=20, session=i + 2, pattern=f"solida{i}"))
        fuera = m.add_design_rule(regla(n_support=1, pattern="nueva"), cobertura=lambda r: 5)
        assert fuera.pattern == "floja"

    def test_a_igual_evidencia_sale_la_mas_antigua(self):
        m = TeamMemory(team_name="claude")
        for i in range(DESIGN_RULES_MAX):
            m.add_design_rule(regla(n_support=5, session=100 + i, pattern=f"r{i}"))
        fuera = m.add_design_rule(regla(n_support=5, pattern="nueva"), cobertura=lambda r: 5)
        assert fuera.session_added == 100

    def test_el_cupo_de_recientes_no_se_desaloja(self):
        """El cupo protegido son las REGLAS_RECIENTES últimas; la primera de ese
        cupo "se gradúa" en cada llamada y vuelve a ser candidata. Sin el cupo,
        una regla reciente de bajísimo respaldo (r29..r39) saldría antes que la
        graduada (r28), que tiene más respaldo que todas las recientes pero
        menos que las viejas (r0..r27) — así se prueba que el cupo protege a
        las últimas REGLAS_RECIENTES y no solo "lo más nuevo gana por azar"."""
        from team_agent.config.settings import REGLAS_RECIENTES

        m = TeamMemory(team_name="claude")
        viejas = DESIGN_RULES_MAX - REGLAS_RECIENTES
        for i in range(viejas):
            m.add_design_rule(regla(n_support=50, session=i + 1, pattern=f"r{i}"))
        for j in range(REGLAS_RECIENTES):
            i = viejas + j
            # r{viejas} (primera del cupo, "la que se gradúa") tiene más
            # respaldo que el resto del cupo (r{viejas+1}..r{DESIGN_RULES_MAX-1})
            # pero menos que cualquiera de las viejas.
            soporte = 5 if j == 0 else 1
            m.add_design_rule(regla(n_support=soporte, session=i + 1, pattern=f"r{i}"))

        graduada = f"r{viejas}"
        fuera = m.add_design_rule(regla(n_support=1, pattern="nueva"), cobertura=lambda r: 7)
        # Sin el cupo protegido, el mínimo de evidencia neta cae en r{viejas+1}
        # (la primera de las recientes con soporte 1, más antigua a igualdad),
        # no en la graduada: esto prueba que el cupo existe y protege a
        # r{viejas+1}..r{DESIGN_RULES_MAX-1}.
        assert fuera.pattern == graduada

    def test_con_cobertura_nunca_devuelve_la_propia_regla(self):
        m = self._llena()
        nueva = regla(n_support=0, n_contradict=50, pattern="pesima")
        assert m.add_design_rule(nueva, cobertura=lambda r: 1) is not nueva


class TestRecontrastar:
    """`n_contradict` se fija al nacer y no se refresca nunca: una regla escrita
    en la sesión 30 sigue diciendo "0 aprobadas la desmienten" aunque el equipo
    lleve 200 aprobando justo en su ámbito (decisions/0149)."""

    def _aprobada(self, symbol, timeframe):
        from datetime import date

        from team_agent.schemas.memory import ApprovedStrategy
        return ApprovedStrategy(
            id=f"s_{symbol}_{timeframe}", name="x", source="self-generated", type="momentum",
            idea_signature="f", symbol=symbol, timeframe=timeframe, code="", best_params={},
            insample_sharpe=1.0, outsample_sharpe=1.0, sharpe_ratio=1.0, sortino_ratio=1.0,
            max_drawdown=-0.1, n_trades_is=60, n_trades_oos=60, approved_date=date.today(),
            status="ACTIVE")

    def test_sube_n_contradict_con_las_aprobadas_de_hoy(self):
        m = TeamMemory(team_name="claude")
        m.add_design_rule(regla(n_support=5, pattern="nada funciona en xauusd 4h",
                                scope={"symbol": "xauusd", "timeframe": "4h"}))
        assert m.design_rules[0].n_contradict == 0
        m.active_strategies.append(self._aprobada("xauusd", "4h"))
        m.dormant_strategies.append(self._aprobada("xauusd", "4h"))
        m.recontrastar()
        assert m.design_rules[0].n_contradict == 2
        assert m.design_rules[0].refuted_by_own_base

    def test_tambien_puede_bajar(self):
        """Si el re-juicio dejó de considerar aprobada una estrategia, la regla
        deja de estar refutada: el contraste tiene que ser reversible."""
        m = TeamMemory(team_name="claude")
        m.design_rules.append(regla(n_support=5, n_contradict=3,
                                    scope={"symbol": "xauusd"}))
        m.recontrastar()
        assert m.design_rules[0].n_contradict == 0

    def test_no_toca_n_support(self):
        """El respaldo se cuenta contra los fracasos observados al nacer; aquí
        solo se refresca la refutación."""
        m = TeamMemory(team_name="claude")
        m.design_rules.append(regla(n_support=7, scope={"symbol": "xauusd"}))
        m.recontrastar()
        assert m.design_rules[0].n_support == 7


class TestReglaRefutada:
    def test_se_marca_si_contradice_la_propia_base(self):
        """decisions/0007: si la regla habría vetado aprobadas, la regla está mal."""
        r = regla(n_support=5, pattern="p")
        r = r.model_copy(update={"n_contradict": 2})
        assert r.refuted_by_own_base

    def test_no_se_marca_si_no_contradice_nada(self):
        assert not regla(n_support=5).refuted_by_own_base


class TestMetricasMedidas:
    def test_tasa_de_aprobacion(self):
        m = TeamMemory(team_name="claude", total_ideas_generated=100, total_approved=12)
        assert m.approval_rate == pytest.approx(0.12)

    def test_tasa_de_autocensura(self):
        """Variable medida por equipo, no filtro (decisions/0007)."""
        m = TeamMemory(
            team_name="claude", total_ideas_generated=100, total_ideas_similar_to_vetoed=30
        )
        assert m.self_censorship_rate == pytest.approx(0.30)

    def test_sin_ideas_las_tasas_son_cero_y_no_dividen_por_cero(self):
        m = TeamMemory(team_name="claude")
        assert m.approval_rate == 0.0
        assert m.self_censorship_rate == 0.0


class TestUnaReglaTieneQueSerAcotada:
    """Sin ámbito concreto, una regla prohíbe una familia entera y no se puede
    refutar. Es lo que secó el espacio de búsqueda del repo preview
    (decisions/0007, 0056)."""

    def test_rechaza_una_regla_sin_ambito(self):
        with pytest.raises(ValidationError):
            DesignRule(kind="sterile", pattern="el momentum no funciona",
                       session_added=1, scope={})

    def test_rechaza_un_ambito_solo_con_tipo_de_estrategia(self):
        """El tipo lo escribe el modelo en prosa libre: no es casable."""
        with pytest.raises(ValidationError):
            DesignRule(kind="sterile", pattern="p", session_added=1,
                       scope={"strategy_type": "momentum"})

    def test_basta_con_el_instrumento(self):
        assert DesignRule(kind="sterile", pattern="p", session_added=1,
                          scope={"symbol": "xauusd"}).alcanza("xauusd", "4h")

    def test_basta_con_el_timeframe(self):
        r = DesignRule(kind="sterile", pattern="p", session_added=1,
                       scope={"timeframe": "15min"})
        assert r.alcanza("eurusd", "15min")
        assert not r.alcanza("eurusd", "4h")

    def test_el_ambito_completo_exige_las_dos_cosas(self):
        r = DesignRule(kind="sterile", pattern="p", session_added=1,
                       scope={"symbol": "sp500", "timeframe": "2h"})
        assert r.alcanza("sp500", "2h")
        assert not r.alcanza("sp500", "4h")
        assert not r.alcanza("ndx", "2h")


class TestDesalojoPorEvidenciaNeta:
    """Puntuar por `n_support` bruto dejaba sobrevivir a reglas que las propias
    aprobadas del equipo desmienten, por encima de reglas correctas con menos
    respaldo (decisions/0077)."""

    def test_una_regla_refutada_sale_antes_que_una_correcta_con_menos_respaldo(self):
        m = TeamMemory(team_name="kimi")
        # Mucho respaldo bruto pero desmentida por 9 aprobadas: neta = 1.
        m.add_design_rule(regla(n_support=10, pattern="refutada", n_contradict=9))
        for i in range(DESIGN_RULES_MAX - 1):
            m.add_design_rule(regla(n_support=50, pattern=f"solida{i}"))
        assert len(m.design_rules) == DESIGN_RULES_MAX

        # Una correcta con respaldo modesto pero sin refutación: neta = 3.
        nueva = regla(n_support=3, pattern="correcta")
        desalojada = m.add_design_rule(nueva)
        assert desalojada is not None and desalojada.pattern == "refutada"
        assert any(r.pattern == "correcta" for r in m.design_rules)

    def test_con_el_criterio_viejo_habria_sobrevivido(self):
        """El mismo caso, mirando solo `n_support`: la refutada gana."""
        refutada = regla(n_support=10, pattern="refutada", n_contradict=9)
        correcta = regla(n_support=3, pattern="correcta")
        assert refutada.n_support > correcta.n_support, "por respaldo bruto ganaría"
        assert refutada.evidencia_neta < correcta.evidencia_neta, "por neta, pierde"

    def test_una_regla_refutada_si_entra_para_que_el_agente_la_vea_marcada(self):
        """decisions/0007: mostrarla prefijada [REFUTADA] es el mecanismo
        anti-dogma. La evidencia neta ordena el desalojo, no censura."""
        m = TeamMemory(team_name="kimi")
        assert m.add_design_rule(regla(n_support=2, pattern="mala", n_contradict=5)) is None
        assert m.design_rules[0].refuted_by_own_base



class TestSidecarDelCierre:
    """El cierre de cada sesión deja qué reglas se propusieron, cuáles entraron
    y cuáles salieron, y por qué (decisions/0149). Sin esto la tasa de admisión
    solo se podría reconstruir leyendo logs."""

    def test_ida_y_vuelta(self, tmp_path):
        from types import SimpleNamespace

        from team_agent.persistence.team_memory_io import (
            guardar_cierre_memoria, leer_cierres_memoria, ruta_cierre_memoria)

        nueva, vieja = regla(pattern="nueva"), regla(pattern="vieja", session=3)
        cierre = SimpleNamespace(propuestas=[nueva], admitidas=[nueva],
                                 desalojadas=[(vieja, "dormida")],
                                 dormidas_vigentes=4, reglas_en_memoria=40)
        ruta = guardar_cierre_memoria(tmp_path, "claude-cli", 7, cierre,
                                      modo_memoria="v2", terreno="MAPA DEL TERRENO (x)")
        assert ruta == ruta_cierre_memoria(tmp_path, "claude-cli", 7)
        assert ruta.name == "claude-cli_s007.json"

        [leido] = leer_cierres_memoria(tmp_path, "claude-cli")
        assert leido["session"] == 7 and leido["memory_mode"] == "v2"
        assert leido["terreno"] == "MAPA DEL TERRENO (x)"
        assert [r["pattern"] for r in leido["admitidas"]] == ["nueva"]
        assert leido["desalojadas"] == [{"regla": vieja.model_dump(mode="json"),
                                         "motivo": "dormida"}]
        assert leido["dormidas_vigentes"] == 4 and leido["reglas_en_memoria"] == 40

    def test_cada_equipo_lee_solo_los_suyos_y_en_orden(self, tmp_path):
        from types import SimpleNamespace

        from team_agent.persistence.team_memory_io import (
            guardar_cierre_memoria, leer_cierres_memoria)

        vacio = SimpleNamespace(propuestas=[], admitidas=[], desalojadas=[],
                                dormidas_vigentes=0, reglas_en_memoria=0)
        for team, s in (("claude-cli", 12), ("claude-cli", 3), ("claude-mesa", 1)):
            guardar_cierre_memoria(tmp_path, team, s, vacio, modo_memoria="v2", terreno=None)
        assert [c["session"] for c in leer_cierres_memoria(tmp_path, "claude-cli")] == [3, 12]
        assert leer_cierres_memoria(tmp_path / "nada", "claude-cli") == []
