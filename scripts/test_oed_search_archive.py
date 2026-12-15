#!/usr/bin/env python3
"""
Offline test for scripts/oed_search_archive.py — the family-niched
quality-diversity archive that replaced the old flat single-chain search
policy in open_ended_discovery.py. No OpenFOAM, no LLM calls: drives
SearchArchive directly with a scripted sequence of synthetic scores across
three fake families.

Follows this repo's existing standalone-script test convention (see
scripts/test_mesh_refine.py) rather than pytest — run directly:

    python3 scripts/test_oed_search_archive.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from oed_search_archive import SearchArchive as _SearchArchive  # noqa: E402


class SearchArchive(_SearchArchive):
    """The sampler's tests build archives without the min_chain_tries rule,
    which would otherwise answer every one of their unrefined roots with a
    forced refinement before the sampler is reached; that rule has its own test
    (test_a_chain_gets_its_minimum_attempts)."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("min_chain_tries", 1)
        super().__init__(*args, **kwargs)

FAILURES = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global FAILURES
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not condition else ""))
    if not condition:
        FAILURES += 1


def score(value: float, direction: str = "min") -> dict:
    return {"metric": "cf_rmse", "value": value, "direction": direction}


def test_classify_degrades_gracefully() -> None:
    fam = SearchArchive.classify("some description of a Spalart-Allmaras rotation correction", "SA_RC_v1")
    check("classify() returns a family string for SA/RC text", isinstance(fam, str) and len(fam) > 0)
    fam_unknown = SearchArchive.classify("", "")
    check("classify() degrades to a string (not a crash) on empty input", isinstance(fam_unknown, str))


def test_update_tracks_elite_per_family() -> None:
    archive = SearchArchive()
    archive.update("SA-APG", 1, score(0.0043), "min", {"iteration": 1})
    archive.update("SA-APG", 2, score(0.0041), "min", {"iteration": 2})  # better — becomes new elite
    archive.update("SA-APG", 3, score(0.0050), "min", {"iteration": 3})  # worse — elite unchanged
    niche = archive.niche_for("SA-APG")
    check("elite tracks the best (lowest) score seen", niche["elite_score"] == 0.0041)
    check("elite_iteration points at the iteration that produced it", niche["elite_iteration"] == 2)
    check("visits counts every update, not just improvements", niche["visits"] == 3)


def test_update_handles_missing_score() -> None:
    archive = SearchArchive()
    archive.update("SA-RC", 1, None, "min", {"iteration": 1})  # failed run, no score
    niche = archive.niche_for("SA-RC")
    check("a failed (unscored) attempt still counts as a visit", niche["visits"] == 1)
    check("a failed attempt does not fabricate an elite", niche["elite_score"] is None)


def test_invalid_scores_do_not_become_elites() -> None:
    archive = SearchArchive()
    archive.update("SA-RC", 1, score(float("nan")), "min", {"iteration": 1})
    archive.update("SA-RC", 2, score(float("inf")), "min", {"iteration": 2})
    check("NaN/inf scores never become elites", archive.niche_for("SA-RC")["elite_score"] is None)


def test_selection_prefers_promising_over_stale() -> None:
    archive = SearchArchive()
    # SA-APG: one very good result, one visit.
    archive.update("SA-APG", 1, score(0.001), "min", {"iteration": 1, "formula": "apg-corrected"})
    # SA-RC: repeatedly mediocre, many visits — should look less attractive
    # than SA-APG despite more attempts.
    for i in range(2, 8):
        archive.update("SA-RC", i, score(0.01), "min", {"iteration": i})

    sel = archive.select_niche(budget_remaining=10, budget_total=20)
    check(
        "select_niche favors the strong, under-visited niche over a heavily-visited mediocre one",
        sel["family"] in ("SA-APG", None),  # SA-APG or "try something new" are both defensible; SA-RC is not
        detail=f"got {sel}",
    )
    check("select_niche is never SA-RC here (repeatedly-tried and mediocre)", sel["family"] != "SA-RC")


def test_selection_offers_new_family_when_archive_empty() -> None:
    archive = SearchArchive()
    sel = archive.select_niche(budget_remaining=10, budget_total=10)
    check("an empty archive always proposes a new family", sel["is_new"] is True and sel["family"] is None)


def test_selection_conditions_on_elite_history_entry() -> None:
    archive = SearchArchive()
    entry = {"iteration": 5, "formula": "some formula", "case_dir": "/tmp/fake"}
    archive.update("SA-Production", 5, score(0.002), "min", entry)
    # A single niche means span == 0, so every q collapses to the neutral 0.5
    # and the zero-visit "new family" option wins on its exploration bonus —
    # the old version of this test guarded its only assertion behind
    # `if sel["family"] == "SA-Production"`, which is unreachable here, so it
    # executed zero checks. Give the archive a second, clearly worse family so
    # there is a real score spread and the elite path is actually taken.
    archive.update("SA-RC", 6, score(0.05), "min", {"iteration": 6})
    for i in range(7, 12):  # make the weak niche well-visited so it can't win
        archive.update("SA-RC", i, score(0.05), "min", {"iteration": i})
    sel = archive.select_niche(budget_remaining=5, budget_total=10)
    check(
        "a decisively-best niche is selected over a well-visited weak one and a new family",
        sel["family"] == "SA-Production",
        detail=f"got {sel}",
    )

    # The first picks are the empty (SA-Production, strategy) cells, which
    # deliberately carry no elite -- the mechanism's elite describes a model
    # built a different way, and handing it over invites the proposer to
    # re-describe that model under a new label. So drive until an EXISTING
    # niche is selected and assert the identity there. `checked` guards
    # against this passing vacuously, which an earlier version of the
    # mined-out test did for exactly this kind of reason.
    checked = False
    for _ in range(20):
        sel = archive.select_niche(budget_remaining=5, budget_total=10)
        if sel["family"] == "SA-Production" and not sel.get("is_new_strategy"):
            check("selected elite is the exact history entry stored on update",
                  sel["elite"] is entry, detail=f"got {sel}")
            checked = True
            break
        family, strategy = sel.get("family"), sel.get("strategy") or "analytic"
        if family:
            archive.niches.setdefault((family, strategy), archive._new_niche())
            archive.niches[(family, strategy)]["visits"] += 1
    check("an existing-niche pick was actually reached, so the check above ran", checked)


def test_q_is_normalized_not_raw_score() -> None:
    """Regression test for the original calibration bug.

    Raw scores are arbitrary in magnitude (a Cf RMSE of ~1e-3, an L2 error of
    ~1e-6). Comparing them directly against an O(1) exploration bonus made
    exploration win unconditionally, no matter how good or well-established a
    niche was. The fix min-max normalizes q into [0, 1]. This test pins that:
    it must pass for scores at 1e-3 AND at 1e-9, which a raw-score policy
    cannot do — with raw q, both niches sit within 1e-9 of zero and the
    exploration term decides everything.
    """
    for magnitude in (1e-3, 1e-9):
        archive = SearchArchive()
        good = {"iteration": 1, "formula": "good"}
        archive.update("SA-Production", 1, score(1.0 * magnitude), "min", good)
        for i in range(2, 9):
            archive.update("SA-RC", i, score(50.0 * magnitude), "min", {"iteration": i})
        sel = archive.select_niche(budget_remaining=8, budget_total=10)
        check(
            f"score magnitude {magnitude:g}: the better niche wins on q, not on raw magnitude",
            sel["family"] == "SA-Production",
            detail=f"got {sel}",
        )


def test_exploration_constant_is_calibrated_for_normalized_q() -> None:
    """Pins exploration_c against the [0, 1] q range it is calibrated for.

    With the pre-fix c=1.4, sqrt(log(total+1)/1) for the zero-visit new-family
    option reaches ~2 by ~30 total visits, so 2.8 swamps any real niche's q
    (capped at 1.0) and exploitation can never win inside a real study. This
    asserts the opposite: an established, clearly-best niche beats "try
    something new" once it has earned it.
    """
    archive = SearchArchive()
    archive.update("SA-Production", 1, score(0.001), "min", {"iteration": 1})
    for i in range(2, 7):
        archive.update("SA-RC", i, score(0.02), "min", {"iteration": i})
    sel = archive.select_niche(budget_remaining=6, budget_total=12)
    check(
        "a proven niche can outweigh the new-family option (exploration_c is calibrated)",
        sel["family"] == "SA-Production" and sel["is_new"] is False,
        detail=f"got {sel}, exploration_c={archive.exploration_c}",
    )


def test_budget_horizon_shifts_toward_exploitation() -> None:
    """The horizon term must decay exploration as budget runs out, not grow it.

    Pins direction, so an inverted or deleted horizon term fails here.
    """
    def build() -> SearchArchive:
        # Tuned so the horizon factor is the deciding term, and nothing else:
        # 'best' is the top scorer but heavily visited (small bonus), 'mid'
        # is close behind and barely visited (large bonus), 'weak' only sets
        # the low end of the min-max span.
        #
        # 'best' improves on every visit on purpose. A niche that is visited
        # 40 times without improving is the mined-out case the staleness
        # damping exists to demote (see
        # test_a_mined_out_family_stops_monopolising_the_search), and this
        # test is about the horizon term, not that one — a flat fixture here
        # would be testing the wrong thing and would fail for the right
        # reason.
        a = SearchArchive()
        for i in range(1, 41):
            a.update("best", i, score(0.0011 - i * 1e-6), "min", {"iteration": i})
        a.update("mid", 41, score(0.004), "min", {"iteration": 41})
        a.update("weak", 42, score(0.011), "min", {"iteration": 42})
        return a

    early = build().select_niche(budget_remaining=20, budget_total=20)
    late = build().select_niche(budget_remaining=1, budget_total=20)
    # Asserts the PROPERTY (exploration early, exploitation late), not which
    # exploratory option wins. It used to pin early["family"] == "mid",
    # because before empty (mechanism, strategy) cells were selectable, the
    # barely-visited rival mechanism was the only exploratory option that
    # could win. Now an untried strategy on the top mechanism competes too,
    # and early legitimately picks ('best', sweep) -- still exploration, and a
    # smaller, better-founded leap than a mediocre rival mechanism. Pinning
    # the family name would test the size of the option set, not the horizon.
    early_is_exploratory = bool(
        early.get("is_new") or early.get("is_new_strategy") or early["family"] != "best"
    )
    check(
        "with the full budget ahead, the policy explores rather than exploits",
        early_is_exploratory,
        detail=f"got {early}",
    )
    check(
        "with the budget nearly gone, the policy exploits the proven best niche instead",
        late["family"] == "best"
        and not late.get("is_new")
        and not late.get("is_new_strategy"),
        detail=f"got {late}",
    )


def _drive(archive, picks, start_iteration=100):
    """Run `picks` selections, feeding each one back as a real, non-improving
    evaluation.

    Feeding results back through update() rather than bumping ``visits`` by
    hand matters: only update() advances ``stale_visits``, and staleness
    damping is what lets any option other than the current leader ever win. A
    hand-bumped fixture leaves the leader's q pinned at 1.0 forever and tests
    a policy the archive never actually runs.
    """
    seen, kinds, iteration = set(), [], start_iteration
    for n in range(picks):
        sel = archive.select_niche(budget_remaining=900, budget_total=1000)
        kinds.append(
            "new_family" if sel.get("is_new")
            else ("new_strategy" if sel.get("is_new_strategy") else "existing")
        )
        if sel.get("is_new_strategy"):
            seen.add(sel.get("strategy"))
        family = sel.get("family") or f"invented_{n}"
        strategy = sel.get("strategy") or "analytic"
        archive.update(family, iteration, score(0.0109), "min",
                       {"iteration": iteration}, strategy=strategy)
        iteration += 1
    return seen, kinds


def test_empty_strategy_cells_are_selectable() -> None:
    """The (mechanism, strategy) grid must be fillable along BOTH axes.

    Measured on run closure_20260826_codex: every niche in the archive was
    (something, "analytic"), because select_niche enumerated only niches that
    already existed. An untried strategy was therefore never in the candidate
    set, could never be selected, and so could never score -- while the
    proposer prompt told the model "a strategy earns budget by scoring". 20
    candidates were launched and not one of them fitted anything.
    """
    archive = SearchArchive()
    archive.update("SST-crossdiff", 1, score(0.0110), "min", {"iteration": 1})
    archive.update("SST-crossdiff", 2, score(0.0108), "min", {"iteration": 2})
    archive.update("SST-production", 3, score(0.0180), "min", {"iteration": 3})

    seen, _kinds = _drive(archive, 12)
    check(
        "a strategy never tried on a scored mechanism does get selected",
        bool(seen),
        detail="no empty (mechanism, strategy) cell was ever picked",
    )
    check(
        "the fitting strategies specifically are reachable",
        {"solver_fit", "offline_fit"} <= seen,
        detail=f"strategies reached: {sorted(seen)}",
    )


def test_an_empty_cell_carries_no_elite_to_mutate_from() -> None:
    """The mechanism's elite describes a model built a DIFFERENT way.

    Handing it to the proposer alongside "now use offline_fit" invites it to
    re-describe that same model and relabel it, which is the mislabelling this
    axis exists to measure honestly.
    """
    archive = SearchArchive()
    archive.update("SST-crossdiff", 1, score(0.0110), "min", {"iteration": 1})
    archive.update("SST-crossdiff", 2, score(0.0108), "min", {"iteration": 2})
    archive.update("SST-production", 3, score(0.0180), "min", {"iteration": 3})

    iteration, checked = 100, False
    for _ in range(12):
        sel = archive.select_niche(budget_remaining=900, budget_total=1000)
        if sel.get("is_new_strategy"):
            checked = True
            check("an empty cell carries no elite", sel.get("elite") is None,
                  detail=f"got {sel}")
        archive.update(sel.get("family") or "x", iteration, score(0.0109), "min",
                       {"iteration": iteration}, strategy=sel.get("strategy") or "analytic")
        iteration += 1
    check("an empty cell was actually reached, so the check above ran", checked)


def test_a_mechanism_that_never_scored_gets_no_strategy_cells() -> None:
    """Offering a novel strategy on a mechanism that has never worked is two
    unknowns at once, and the result teaches nothing about either."""
    archive = SearchArchive()
    archive.update("broken", 1, None, "min", {"iteration": 1})  # failed, no score
    iteration = 100
    for _ in range(6):
        sel = archive.select_niche(budget_remaining=900, budget_total=1000)
        check(
            "no empty strategy cell is offered for an unscored mechanism",
            not (sel.get("is_new_strategy") and sel.get("family") == "broken"),
            detail=f"got {sel}",
        )
        archive.update(sel.get("family") or "invented", iteration, None, "min",
                       {"iteration": iteration}, strategy=sel.get("strategy") or "analytic")
        iteration += 1


def test_strategy_axis_does_not_starve_the_mechanism_axis() -> None:
    """Opening the strategy axis must not consume every pick.

    An empty cell inherits only part of its mechanism's score
    (`strategy_transfer`) and starts with a pseudo-count instead of the
    maximal zero-visit bonus (`strategy_prior_visits`), precisely so that
    trying a proven mechanism a new way cannot pre-empt exploiting it or
    exploring a genuinely new mechanism. With a full zero-visit bonus and full
    score transfer, measured, empty cells beat every other option every time
    until visited.
    """
    archive = SearchArchive()
    for i in range(1, 6):
        archive.update("A", i, score(0.010 - i * 1e-4), "min", {"iteration": i})
    archive.update("B", 6, score(0.020), "min", {"iteration": 6})

    _seen, kinds = _drive(archive, 30)
    check(
        "empty strategy cells do not take every pick",
        0 < kinds.count("new_strategy") < len(kinds),
        detail=f"{kinds.count('new_strategy')}/{len(kinds)} were new-strategy",
    )
    check(
        "established niches are still exploited",
        "existing" in kinds,
        detail=f"kinds seen: {sorted(set(kinds))}",
    )
    check(
        "and genuinely new mechanisms are still explored",
        "new_family" in kinds,
        detail=f"kinds seen: {sorted(set(kinds))}",
    )


def test_classify_family_does_not_confuse_source_with_rotation_curvature() -> None:
    """Regression test: family IS the niche identity.

    `"rc" in text` matched "sou*rc*e" and "fo*rc*e", so every SA source-term
    variant was filed as rotation-curvature and collapsed into that niche,
    while a real rotation-curvature model that said only "SA" (no
    "spalart"/"sa-"/"sa_") missed the SA gate entirely and became "unknown".
    """
    cases = [
        ("Spalart-Allmaras with an extra source term in the transport equation", "SA"),
        ("A source-term fvOption applied to the SA model", "SA"),
        ("SA model with a body force term", "SA"),
        ("SA with rotation-curvature correction", "SA-RC"),
        ("SA rotation curvature correction (SARC)", "SA-RC"),
        ("Modified SA destruction term with fw recalibration", "SA-Destruction"),
        ("SA-based adverse pressure gradient production modification", "SA-APG"),
        ("k-omega SST with a stress limiter", "k-omega-SST"),
    ]
    for description, expected in cases:
        got = SearchArchive.classify(description, "")
        check(f"classify({description[:44]!r}...) == {expected}", got == expected, detail=f"got {got}")

    # 5, not 8: the three source/force descriptions legitimately share the
    # generic "SA" family (the equation they touch is carried separately, in
    # classify_family's second return value). What must never happen is those
    # three landing in SA-RC and shadowing a real rotation-curvature elite.
    distinct = {SearchArchive.classify(d, "") for d, _ in cases}
    check(
        "distinct mechanisms do not collapse into one niche",
        len(distinct) >= 5,
        detail=f"only {len(distinct)} distinct families: {sorted(distinct)}",
    )


def test_saturation_tolerance_scales_with_the_metric() -> None:
    """A fixed absolute epsilon is a sane noise floor at Cf-RMSE magnitudes
    (~1e-3) but a 0.1% threshold at L2-error magnitudes (~1e-6), where it
    would call real progress a plateau and stop the search early."""
    # Magnitude chosen so a real 1% step (~1e-11) falls BELOW a fixed 1e-9
    # epsilon: the old absolute threshold declared this converged, a relative
    # one does not.
    archive = SearchArchive()
    value = 1e-9
    for i in range(1, 8):
        value *= 0.99  # a genuine 1% improvement every iteration
        archive.update("SA-Production", i, score(value), "min", {"iteration": i})
    check(
        "steady real improvement at tiny metric magnitudes is not read as a plateau",
        archive.is_saturated(window=3) is False,
        detail=f"trace ended at {value:g}",
    )

    flat = SearchArchive()
    for i in range(1, 8):
        flat.update("SA-Production", i, score(1e-9), "min", {"iteration": i})
    check("a genuinely flat archive still saturates at the same magnitude", flat.is_saturated(window=3))


def test_mixed_metric_directions_do_not_corrupt_the_ranking() -> None:
    """_normalize negates for "max", so mixing directions in one archive would
    rank a max-direction family above every min-direction one by sign alone."""
    archive = SearchArchive()
    archive.update("SA-Production", 1, score(0.001, "min"), "min", {"iteration": 1})
    archive.update("Bogus-Max", 2, score(0.95, "max"), "max", {"iteration": 2})
    check(
        "an entry contradicting the archive's direction is not admitted as an elite",
        archive.niche_for("Bogus-Max")["elite_score"] is None,
        detail=f"got {archive.niche_for('Bogus-Max')}",
    )
    check("the contradicting entry still counts as a visit", archive.niche_for("Bogus-Max")["visits"] == 1)
    check(
        "the legitimate family remains the archive's best",
        archive.select_niche(budget_remaining=2, budget_total=10)["family"] != "Bogus-Max",
    )


def test_replay_survives_a_malformed_iteration() -> None:
    archive = SearchArchive()
    archive.replay([
        {"action_type": "code_mod", "family": "SA-RC", "iteration": None, "score": score(0.01)},
        {"action_type": "code_mod", "family": "SA-RC", "iteration": "n/a", "score": score(0.008)},
    ])
    check("a malformed iteration does not abort a resume", archive.niche_for("SA-RC")["visits"] == 2)
    check("the elite is still recovered from a malformed entry", archive.niche_for("SA-RC")["elite_score"] == 0.008)


def test_saturation_detects_plateau() -> None:
    archive = SearchArchive()
    # Big improvement early, then a long flat plateau.
    archive.update("SA-APG", 1, score(0.01), "min", {"iteration": 1})
    archive.update("SA-APG", 2, score(0.004), "min", {"iteration": 2})  # improvement
    for i in range(3, 9):
        archive.update("SA-APG", i, score(0.004), "min", {"iteration": i})  # flat

    check("not saturated with too few evaluations for the window", not archive.is_saturated(window=10))
    check("saturated once the best score has been flat for `window` real evals", archive.is_saturated(window=5))


def test_saturation_false_when_still_improving() -> None:
    archive = SearchArchive()
    vals = [0.02, 0.015, 0.012, 0.009, 0.006, 0.004]
    for i, v in enumerate(vals, start=1):
        archive.update("SA-APG", i, score(v), "min", {"iteration": i})
    check("not saturated while the score keeps improving every step", not archive.is_saturated(window=3))


def test_failed_attempts_do_not_fake_score_saturation() -> None:
    archive = SearchArchive()
    archive.update("SA-APG", 1, score(0.01), "min", {"iteration": 1})
    for i in range(2, 10):
        archive.update("SA-APG", i, None, "min", {"iteration": i})
    check("unscored failures do not advance the score-saturation window", not archive.is_saturated(window=3))


def test_max_direction_and_budget_exhaustion() -> None:
    archive = SearchArchive()
    archive.update("family", 1, score(0.7, "max"), "max", {"iteration": 1})
    archive.update("family", 2, score(0.9, "max"), "max", {"iteration": 2})
    check("max-direction archive retains the larger score", archive.niche_for("family")["elite_score"] == 0.9)
    selection = archive.select_niche(budget_remaining=0, budget_total=2)
    check("selection reports exhausted budget instead of proposing work", selection.get("budget_exhausted") is True)


def test_replay_reconstructs_state_from_history() -> None:
    history = [
        {"iteration": 1, "action_type": "code_mod", "family": "SA-APG",
         "score": score(0.005), "compiled_model_name": "SA_APG_v1"},
        {"iteration": 2, "action_type": "code_mod", "family": "SA-APG",
         "score": score(0.0038), "compiled_model_name": "SA_APG_v2"},
        {"iteration": 3, "action_type": "python_script"},  # not a real evaluation — must be skipped
        {"iteration": 4, "action_type": "experiment", "family": "SA-RC",
         "score": score(0.006), "compiled_model_name": "SA_RC_v1"},
    ]
    archive = SearchArchive()
    archive.replay(history, baseline_direction="min")
    check("replay reconstructs both families seen in history", set(archive.families()) == {"SA-APG", "SA-RC"})
    check("replay finds the correct elite for a resumed niche", archive.niche_for("SA-APG")["elite_score"] == 0.0038)
    check("replay does not count python_script entries as visits", archive.niche_for("SA-APG")["visits"] == 2)


def test_render_summary_is_bounded_by_niche_count_not_iteration_count() -> None:
    archive = SearchArchive()
    for i in range(1, 51):  # 50 iterations, but only 3 distinct families
        fam = ["SA-APG", "SA-RC", "SA-Production"][i % 3]
        archive.update(fam, i, score(0.01 - i * 0.0001), "min", {"iteration": i})
    summary = archive.render_summary(baseline_score=0.0043, baseline_direction="min")
    line_count = summary.count("\n") + 1
    check(
        "render_summary has one line per family (+header, +strategy scoreboard), "
        "not per iteration",
        line_count <= 10,
        detail=f"got {line_count} lines for 50 iterations / 3 families",
    )
    check("render_summary includes a baseline delta when given one", "Δ vs baseline" in summary)


def test_a_mined_out_family_stops_monopolising_the_search() -> None:
    """Regression from a real run: one family took 21 of 24 evaluations.

    Min-max normalisation puts the leading niche's q at exactly 1.0 however
    slim its lead, so a marginally-best family outranked "try something new"
    forever. Three rival families got one evaluation each and were never
    revisited, while the leader was visited 16 more times after it had
    stopped improving.
    """
    # A family that improves for a while, then flatlines — a coefficient
    # sweep that has found its optimum.
    history = []
    for i, value in enumerate([0.00430, 0.00426, 0.004223], start=1):
        history.append({"action_type": "experiment", "family": "SA-Cross-Diffusion", "iteration": i,
                        "score": {"value": value, "direction": "min"}, "cost": 1})
    for i in range(4, 14):  # ten more visits, no improvement
        history.append({"action_type": "experiment", "family": "SA-Cross-Diffusion", "iteration": i,
                        "score": {"value": 0.00424, "direction": "min"}, "cost": 1})
    for family, value in (("SA-RC", 0.00440), ("Kato-Launder", 0.00437)):
        history.append({"action_type": "code_mod", "family": family, "iteration": 20,
                        "score": {"value": value, "direction": "min"}, "cost": 2})

    archive = SearchArchive()
    archive.replay(history, baseline_direction="min")
    check("staleness is counted", archive.niche_for("SA-Cross-Diffusion")["stale_visits"] >= 10,
          detail=str(archive.niche_for("SA-Cross-Diffusion")["stale_visits"]))
    check("a family that keeps improving is not marked stale",
          archive.niche_for("SA-RC")["stale_visits"] == 0)

    # niches are keyed by (family, strategy), not family. This used to index
    # archive.niches[family] -- a KeyError that never fired, because every one
    # of these four picks returned family=None ("propose a new family") before
    # empty (mechanism, strategy) cells were selectable. picks was
    # [None, None, None, None], so the assertion below compared nothing and
    # the test passed without ever exercising the damping it names.
    picks = []
    for _ in range(4):
        sel = archive.select_niche(budget_remaining=70, budget_total=100)
        picks.append(sel.get("family"))
        family = sel.get("family")
        if family:
            key = (family, sel.get("strategy") or "analytic")
            archive.niches.setdefault(key, archive._new_niche())
            archive.niches[key]["visits"] += 1
    check("the mined-out family no longer wins every slot",
          picks.count("SA-Cross-Diffusion") < len(picks), detail=str(picks))

    # ...but the elite it found is still the archive's best result.
    check("its best result is preserved, not discarded",
          archive.niche_for("SA-Cross-Diffusion")["elite_score"] == 0.004223)


def test_a_still_improving_family_keeps_being_exploited() -> None:
    """The damping must not punish a family that is still paying out —
    otherwise it just trades one failure mode for the opposite one."""
    history = [
        {"action_type": "experiment", "family": "Improving", "iteration": i,
         "score": {"value": 0.0050 - i * 0.0002, "direction": "min"}, "cost": 1}
        for i in range(1, 7)
    ]
    history += [
        {"action_type": "code_mod", "family": "Flat", "iteration": 10,
         "score": {"value": 0.0060, "direction": "min"}, "cost": 2}
    ]
    archive = SearchArchive()
    archive.replay(history, baseline_direction="min")
    check("an improving family carries no staleness",
          archive.niche_for("Improving")["stale_visits"] == 0)
    sel = archive.select_niche(budget_remaining=70, budget_total=100)
    # Asserting only the family name passed vacuously while `elite` was None
    # and the pick was an empty strategy cell that merely INHERITED the name --
    # nothing was being exploited.
    check("it is a real exploit, not an empty cell inheriting the family name",
          sel.get("elite") is not None and not sel.get("is_new_strategy"), sel)
    check("it is still selected for exploitation", sel.get("family") == "Improving",
          detail=str(sel.get("family")))


def test_a_no_op_candidate_does_not_count_against_its_family() -> None:
    """A modification that provably changed nothing is not evidence.

    Regression for run oed_20260822_1626_codex_high, where candidate
    m051_diff_revflow compiled, ran, converged, and returned a score
    bit-identical to the baseline. It was recorded as an ordinary REVISE,
    so it consumed its family's only visit and wrote a baseline-equal
    "result" into the archive — and the reverse-flow diffusivity family was
    never revisited on the strength of a measurement that tested nothing.
    """
    arch = SearchArchive()
    entry = {"action_type": "code_mod", "family": "SA diffusivity", "no_op": True}
    arch.update("SA diffusivity", 1, score(0.00432102), "min", entry)
    check("a no-op creates no niche", "SA diffusivity" not in arch.families())

    arch.update("SA diffusivity", 2, score(0.0041), "min", {"action_type": "code_mod"})
    check(
        "a real evaluation of the same family still lands",
        (arch.niche_for("SA diffusivity") or {}).get("visits") == 1,
    )
    check(
        "and the no-op did not pollute the family's elite",
        arch.niche_for("SA diffusivity")["elite_score"] == 0.0041,
    )


def test_replay_skips_no_ops() -> None:
    history = [
        {"action_type": "code_mod", "family": "F1", "score": score(0.0043), "no_op": True, "iteration": 1},
        {"action_type": "code_mod", "family": "F2", "score": score(0.0041), "iteration": 2},
    ]
    arch = SearchArchive()
    arch.replay(history)
    check("replay admits only the real evaluation", list(arch.families()) == ["F2"])


def test_exploration_floor_breaks_a_family_monopoly() -> None:
    """PUCT alone never re-opens exploration once incumbents exist.

    Measured on run oed_20260822_1626_codex_high: the "new family" option
    scores a fixed q=0.5 plus its exploration bonus (0.76-0.92 across the
    whole run), while an incumbent visited even once is min-max normalized
    to q~0.95 with no staleness yet (1.05-1.28). The gap is structural, so
    the archive explored 16 families in 36 evaluations and then none at all
    in its last 25 — 41% of the budget — even though the eventual winner
    came from a family first tried at evaluation 24.
    """
    arch = SearchArchive(exploration_floor=8)
    for i in range(1, 21):
        arch.update("SA production multiplier", i, score(0.0043 - i * 1e-6), "min", {"action_type": "code_mod"})

    sel = arch.select_niche(budget_remaining=60, budget_total=100)
    check(
        "the floor forces a brand-new family after a long monopoly",
        sel["is_new"] and sel.get("forced_by_exploration_floor"),
        f"got {sel}",
    )

    arch2 = SearchArchive(exploration_floor=8)
    for i in range(1, 21):
        arch2.update("SA production multiplier", i, score(0.0043 - i * 1e-6), "min", {"action_type": "code_mod"})
    sel = arch2.select_niche(budget_remaining=3, budget_total=100)
    check(
        "but not when too little budget remains to develop one",
        not sel.get("forced_by_exploration_floor"),
        f"got {sel}",
    )


def test_exploration_floor_resets_when_a_new_family_appears() -> None:
    arch = SearchArchive(exploration_floor=4)
    for i in range(1, 6):
        arch.update("F1", i, score(0.004), "min", {"action_type": "code_mod"})
    check("counter accumulates within one family", arch._visits_since_new_family >= 4)
    arch.update("F2", 6, score(0.004), "min", {"action_type": "code_mod"})
    check("a genuinely new family resets the counter", arch._visits_since_new_family == 0)
    check(
        "so the floor does not fire again immediately",
        not arch.select_niche(budget_remaining=60, budget_total=100).get("forced_by_exploration_floor"),
    )


# --- strategy as a second archive dimension ---------------------------------
# The search used to pick WHICH physics to modify but never HOW to determine
# the modification: the action space was a two-value enum (code_mod /
# experiment), so "fit this through the solver" was not something the proposer
# could choose. Measured over runs oed_20260822_1626_codex_high and
# oed_20260823_opus_low: 0 of 86 candidates involved fitting of any kind, and
# 0 of 90 candidate trajectories imported sklearn, a scipy optimiser or torch,
# with all three installed throughout.
#
# Strategy is now a declared, coarsely-binned second niche dimension, so the
# archive keeps a separate elite per (mechanism, strategy) and the search can
# measure which strategies pay off instead of a prompt asserting it.

def test_strategy_binning_is_coarse_and_deterministic() -> None:
    from oed_search_archive import classify_strategy, normalize_strategy, STRATEGIES

    expectations = {
        "fit the coefficients by optimising the scored objective through the solver": "solver_fit",
        "a-posteriori model-consistent fit using differential evolution": "solver_fit",
        "regress b_ij on DNS velocity gradients offline with sklearn": "offline_fit",
        "frozen-RANS field inversion followed by symbolic regression": "offline_fit",
        "sweep the coefficient c_b1 of the already-compiled model": "sweep",
        "derive the form from physics and pick coefficients by hand": "analytic",
        "": "analytic",
    }
    for text, expected in expectations.items():
        check(
            f"strategy binning: {text[:44]!r} -> {expected}",
            classify_strategy(text) == expected,
            detail=f"got {classify_strategy(text)}",
        )
    check("an explicit valid label passes through", normalize_strategy("solver_fit") == "solver_fit")
    check("a hyphenated label normalises", normalize_strategy("solver-fit") == "solver_fit")
    check(
        "the vocabulary stays small enough to leave niches exploitable",
        len(STRATEGIES) <= 5,
        detail=f"{len(STRATEGIES)} strategies would give a mechanism count x {len(STRATEGIES)} niches",
    )


def test_archive_niches_on_mechanism_and_strategy() -> None:
    arch = SearchArchive()
    arch.update("SA-production", 1, score(0.0043), "min", {}, strategy="analytic")
    arch.update("SA-production", 2, score(0.0039), "min", {}, strategy="solver_fit")

    check("one mechanism under two strategies makes two niches", len(arch.niches) == 2)
    check("but the mechanism view still shows one family", list(arch.families()) == ["SA-production"])
    check(
        "the mechanism view reports its best elite across strategies",
        arch.niche_for("SA-production")["elite_score"] == 0.0039,
    )
    check(
        "and a niche can still be pinned to one strategy",
        arch.niche_for("SA-production", "analytic")["elite_score"] == 0.0043,
    )


def test_strategy_scoreboard_reports_what_each_approach_returned() -> None:
    arch = SearchArchive()
    arch.update("SA-production", 1, score(0.0043), "min", {}, strategy="analytic")
    arch.update("SA-diffusion", 2, score(0.0039), "min", {}, strategy="solver_fit")
    board = arch.render_strategy_summary(baseline_score=0.0043, baseline_direction="min")
    check(
        "the better-scoring strategy is ranked first",
        board.index("solver_fit") < board.index("analytic"),
        detail=board,
    )
    check("strategies never tried are named as such", "never tried" in board and "offline_fit" in board)


def test_exploration_floor_counts_mechanisms_not_strategies() -> None:
    """The floor exists to force NEW PHYSICS, not a third way of doing old physics."""
    arch = SearchArchive(exploration_floor=3)
    for i in range(1, 7):
        arch.update("F1", i, score(0.004), "min", {}, strategy="analytic")
    before = arch._visits_since_new_family
    arch.update("F1", 7, score(0.004), "min", {}, strategy="solver_fit")
    check(
        "a new strategy on a known mechanism does not reset the floor",
        arch._visits_since_new_family == before + 1,
        detail=f"{before} -> {arch._visits_since_new_family}",
    )
    arch.update("F2", 8, score(0.004), "min", {}, strategy="analytic")
    check("a genuinely new mechanism does reset it", arch._visits_since_new_family == 0)


def test_replay_reconstructs_the_strategy_dimension() -> None:
    arch = SearchArchive()
    arch.replay([
        {"action_type": "code_mod", "family": "F", "score": score(0.004), "iteration": 1,
         "strategy": "solver_fit"},
        {"action_type": "code_mod", "family": "F", "score": score(0.005), "iteration": 2,
         "strategy": "analytic"},
    ])
    check("replay rebuilds both (mechanism, strategy) niches", len(arch.niches) == 2,
          detail=f"got {sorted(arch.niches)}")



def test_a_fit_claim_must_be_supported_by_its_plan() -> None:
    """The declared strategy is intent; the plan is what actually runs.

    Regression for run closure_20260826_codex, where a candidate declared
    `solver_fit` while its plan read "compile it once, then run and score
    exactly all 32 supplied cases" — no optimiser, no coefficient search, no
    use of the stored high-fidelity fields. Taken at its word, it made the
    strategy scoreboard report fitting that never happened, in the one place
    the second dimension exists to measure honestly.
    """
    from oed_search_archive import normalize_strategy

    check(
        "a fit claim contradicted by its plan is downgraded",
        normalize_strategy(
            "solver_fit",
            plan="Compile it once, then run and score exactly all 32 supplied cases.",
        ) == "analytic",
    )
    check(
        "a genuine solver-in-the-loop fit is kept",
        normalize_strategy(
            "solver_fit",
            plan="Run a Nelder-Mead search over (a, b); each evaluation re-runs the "
                 "solver and re-scores.",
        ) == "solver_fit",
    )
    check(
        "a genuine offline fit is kept",
        normalize_strategy(
            "offline_fit",
            plan="Regress bijDelta on the stored DNS gradients with sklearn before compiling.",
        ) == "offline_fit",
    )
    check(
        "nothing is ever upgraded — understating is safer than inflating",
        normalize_strategy("analytic", plan="fit coefficients through the solver") == "analytic",
    )
    check(
        "a declared fit with no plan to check is trusted",
        normalize_strategy("solver_fit", plan="") == "solver_fit",
    )
    check(
        "non-fit declarations are untouched",
        normalize_strategy("sweep", plan="compile once and run") == "sweep",
    )


_A1_LIMITER_PLAN = (
    "Strategy: solver_fit. U_LES, k_LES, and tauij_LES training fields may be "
    "read offline only for sign/branch diagnostics; do not inspect validation "
    "labels for fitting or selection. Implement the fixed a1=0.25 runtime "
    "closure exactly as specified, with no fitted or case-dependent "
    "parameters. Exact compare_velocity_mae.py scoring is required downstream "
    "for each locked evaluation case."
)


def test_keywords_cannot_judge_a_fit_claim_that_merely_reads_data() -> None:
    """The keyword table's blind spot, pinned so it is never mistaken for a fix.

    Candidate `sst_a1_limiter_025` on run closure_20260826_codex declared
    `solver_fit` and fitted nothing: a1=0.25 is hand-chosen, and the LES fields
    are read "for sign/branch diagnostics". The plan contains the word
    "offline", so `classify_strategy` returns `offline_fit` — itself a fitting
    label — and the false claim passes validation.

    Whether reading data is fitting depends on what is done with it, which no
    keyword can see. This asserts the limitation rather than papering over it;
    `normalize_strategy(..., use_llm=True)` is what actually decides, and the
    keyword table stays only as the offline fallback.
    """
    from oed_search_archive import classify_strategy, normalize_strategy

    check(
        "keywords read 'offline' as a fit, whatever the plan does with it",
        classify_strategy(_A1_LIMITER_PLAN) == "offline_fit",
    )
    check(
        "so the keyword-only path cannot catch this false claim",
        normalize_strategy("solver_fit", plan=_A1_LIMITER_PLAN) == "solver_fit",
    )


def test_llm_decides_strategy_and_may_correct_either_way() -> None:
    """With the model reachable, the plan is read, not pattern-matched.

    Also pins the two properties the keyword fallback does not have: the model
    is consulted only when a plan exists to read, and it may correct in either
    direction — a candidate that quietly fits while calling itself analytic is
    upgraded, which keywords deliberately never do.
    """
    import oed_search_archive as arch

    calls = []

    def fake(plan, hypothesis="", declared=""):
        calls.append((plan, hypothesis, declared))
        return "analytic" if "no fitted" in plan else "solver_fit"

    original = arch._llm_classify_strategy_safe
    arch._llm_classify_strategy_safe = fake
    try:
        check(
            "the model overrides a false solver_fit claim the keywords accept",
            arch.normalize_strategy(
                "solver_fit", plan=_A1_LIMITER_PLAN, use_llm=True
            ) == "analytic",
        )
        check(
            "the model may also upgrade, which keywords never do",
            arch.normalize_strategy(
                "analytic",
                plan="Optimise (a, b) by re-running the solver each evaluation.",
                use_llm=True,
            ) == "solver_fit",
        )
        seen = len(calls)
        check(
            "no plan means nothing to read, so no model call is made",
            arch.normalize_strategy("solver_fit", plan="", use_llm=True) == "solver_fit"
            and len(calls) == seen,
        )
        check(
            "the declared label is passed so the model can see the claim it judges",
            calls[0][2] == "solver_fit",
        )

        arch._llm_classify_strategy_safe = lambda *a, **k: None
        check(
            "an unreachable model falls back to the keyword table, not a crash",
            arch.normalize_strategy(
                "solver_fit",
                plan="Compile it once, then run and score exactly all 32 cases.",
                use_llm=True,
            ) == "analytic",
        )
    finally:
        arch._llm_classify_strategy_safe = original


def test_replay_never_calls_the_model() -> None:
    """Replay runs over the whole history on every proposal call.

    A model call there would cost one request per entry and, worse, make the
    same history rebuild into different niches on different runs — the archive
    would stop being reproducible. Replayed entries carry a strategy already
    decided when they were proposed.
    """
    import oed_search_archive as arch

    called = []
    original = arch._llm_classify_strategy_safe
    arch._llm_classify_strategy_safe = lambda *a, **k: called.append(1) or "sweep"
    try:
        archive = arch.SearchArchive()
        archive.replay(
            [
                {
                    "action_type": "code_mod",
                    "family": "SST omega cross-diffusion scaling",
                    "strategy": "analytic",
                    "plan": "Fit the coefficients through the solver.",
                    "score": {"value": 0.11, "direction": "min"},
                }
            ]
        )
        check("replay made no model call", not called)
    finally:
        arch._llm_classify_strategy_safe = original



def _pc_entry(name, family, score, per_case, iteration=1, strategy="analytic"):
    return {"action_type": "code_mod", "variant_name": name, "family": family,
            "strategy": strategy, "iteration": iteration,
            "score": {"metric": "m", "value": score, "direction": "min"},
            "per_case_scores": per_case}


def test_archive_shows_where_the_score_is_being_lost() -> None:
    """per_case_scores had one writer and no readers.

    The proposer saw one scalar per niche, so it could tell THAT a family
    scored 0.09 but never WHERE those 0.09 came from -- the difference between
    "my model is mediocre" and "my model is excellent on separated flows and no
    better than baseline on the ducts". Only the second says which mechanism to
    reach for next.
    """
    a = SearchArchive()
    a.replay([
        _pc_entry("m1", "famA", 0.09,
                  {"DUCT_1": 0.30, "DUCT_2": 0.28, "HILL_1": 0.02, "HILL_2": 0.01}),
        _pc_entry("m2", "famB", 0.11,
                  {"DUCT_1": 0.32, "DUCT_2": 0.29, "HILL_1": 0.03, "HILL_2": 0.02}, 2),
    ], baseline_direction="min")
    out = a.render_summary(
        baseline_score=0.12, baseline_direction="min",
        baseline_per_case={"DUCT_1": 0.31, "DUCT_2": 0.30, "HILL_1": 0.05, "HILL_2": 0.04})

    check("difficulty block appears", "PER-CASE DIFFICULTY" in out)
    check("worst cases lead it", out.index("DUCT_1") < out.index("HILL_1"))
    check("aggregated over both elites", "over the 2 elite(s)" in out)
    check("each niche shows its own worst cases", out.count("worst cases:") == 2)
    check("per-case baseline shown for comparison", "baseline 0.31" in out)
    check("a case exactly on baseline is called unchanged, not 'better by +0'",
          "unchanged" in out)
    check("a case better than baseline is named", "better than baseline" in out)

    # With more cases than fit the list, the easiest one is named so the
    # reader can see the floor without every row being printed.
    many = SearchArchive()
    many.replay([_pc_entry("big", "famA", 0.1,
                           {f"c{i}": 0.30 - i * 0.02 for i in range(10)})],
                baseline_direction="min")
    big = many.render_case_difficulty()
    check("a long case list is truncated", "more; best case is" in big)
    check("and the easiest case is still named", "c9" in big)


def test_an_aggregate_comparator_does_not_fake_a_breakdown() -> None:
    """A comparator that scores the whole set in one invocation writes the same
    aggregate into every key -- run closure_20260826_codex produced 32 identical
    values per candidate. Printing 32 copies of one number as a breakdown is
    worse than printing nothing."""
    d = SearchArchive()
    d.replay([_pc_entry("agg", "famA", 0.11, {f"case_{i}": 0.11 for i in range(32)})],
             baseline_direction="min")
    out = d.render_summary(baseline_score=0.12)
    check("identical per-case values are suppressed", "PER-CASE DIFFICULTY" not in out)
    check("and no per-niche worst-case line either", "worst cases:" not in out)


def test_missing_per_case_data_is_harmless() -> None:
    n = SearchArchive()
    n.replay([{"action_type": "code_mod", "variant_name": "x", "family": "famA",
               "strategy": "analytic", "iteration": 1,
               "score": {"metric": "m", "value": 0.1, "direction": "min"}}],
             baseline_direction="min")
    out = n.render_summary(baseline_score=0.12)
    check("no per-case data -> no block, summary still renders",
          "PER-CASE DIFFICULTY" not in out and "famA" in out)
    check("render_case_difficulty alone returns empty", n.render_case_difficulty() == "")

    b = SearchArchive()
    b.replay([_pc_entry("mixed", "famA", 0.1, {"a": 0.3, "b": None, "c": 0.1})],
             baseline_direction="min")
    check("non-numeric per-case values are skipped, not raised",
          "a" in b.render_case_difficulty())


def test_case_difficulty_respects_metric_direction() -> None:
    m = SearchArchive()
    m.replay([_pc_entry("mx", "famA", 0.9, {"good": 0.95, "bad": 0.10})],
             baseline_direction="max")
    out = m.render_case_difficulty(baseline_direction="max")
    check("with direction=max the LOWEST score is the worst case",
          out.index("bad") < out.index("good"))


def _ln(i, fam, score, parent=None, action=None, strategy="analytic"):
    e = {"action_type": "code_mod", "variant_name": f"v{i}", "family": fam,
         "strategy": strategy, "iteration": i,
         "score": {"metric": "m", "value": score, "direction": "min"}}
    if parent is not None:
        e["parent_iteration"] = parent
    if action is not None:
        e["search_action"] = action
    return e


def test_a_cell_keeps_more_than_its_winner() -> None:
    """Strict elitism discards a structurally new variant that arrives untuned.

    It is compared once against an already-tuned elite, loses by a little, and
    goes -- with its compiled model and its case directory -- so there is
    nothing to tune next round.
    """
    a = SearchArchive()
    a.replay([_ln(1, "F", 0.10), _ln(2, "F", 0.11), _ln(3, "F", 0.12)],
             baseline_direction="min")
    niche = list(a.niches.values())[0]
    check("the elite is still the best entry", niche["elite_score"] == 0.10)
    check("runners-up are kept too", len(niche["population"]) == 3)
    check("population is ordered best-first",
          [m["score"] for m in niche["population"]] == [0.10, 0.11, 0.12])

    b = SearchArchive(population_size=2)
    b.replay([_ln(i, "F", 0.10 + 0.01 * i) for i in range(1, 6)], baseline_direction="min")
    check("the population is capped", len(list(b.niches.values())[0]["population"]) == 2)


def test_lineages_are_reconstructed_from_parents() -> None:
    a = SearchArchive()
    a.replay([_ln(1, "F", 0.10), _ln(2, "F", 0.09, parent=1), _ln(3, "F", 0.08, parent=2),
              _ln(4, "G", 0.20)], baseline_direction="min")
    lin = a.lineages()
    check("one chain per root", len(lin) == 2)
    chain = lin[1]
    check("depth counts refinement steps", chain["depth"] == 2, chain["depth"])
    check("the trace is in order", chain["score_trace"] == [0.10, 0.09, 0.08])
    check("the tip is the best member", chain["tip"]["score"] == 0.08)
    check("a still-improving chain reports a positive last gain", chain["last_gain"] > 0)

    # A chain whose ancestor never scored must not be dropped.
    c = SearchArchive()
    c.replay([_ln(9, "F", 0.09, parent=7)], baseline_direction="min")
    check("a chain with an unscored ancestor still forms a lineage", len(c.lineages()) == 1)


def test_a_chain_gets_its_minimum_attempts() -> None:
    """A chain is refined until it has had three attempts before the search
    moves on (user, 2026-10-29): left to the sampler, 85% of chains in three
    finished runs stopped at their first candidate."""
    import random
    a = _SearchArchive()
    check("three attempts by default", a.min_chain_tries == 3)
    a.replay([_ln(1, "F", 0.10), _ln(2, "G", 0.12)], baseline_direction="min")
    picks = [a.select_action(500, 1000, rng=random.Random(s)) for s in range(50)]
    check("a chain with one attempt is always refined",
          all(p["action"] == "deepen" for p in picks), {p["action"] for p in picks})
    check("the better chain first", all(p["lineage_id"] == 1 for p in picks), {p["lineage_id"] for p in picks})
    check("and the pick says why", all("held to 3 attempts" in p["rationale"] for p in picks))
    second = a.select_action(500, 1000, rng=random.Random(0), exclude_lineages={1})
    check("a batch's next slot takes the next unfinished chain",
          second["action"] == "deepen" and second["lineage_id"] == 2, second)

    b = _SearchArchive()
    b.replay([_ln(1, "F", 0.10), _ln(2, "F", 0.11, parent=1), _ln(3, "F", 0.105, parent=1)],
             baseline_direction="min")
    seen = {b.select_action(500, 1000, rng=random.Random(s))["action"] for s in range(80)}
    check("after three attempts the sampler decides again", len(seen) > 1, seen)

    c = _SearchArchive()
    c.replay([_ln(1, "F", 0.10), _ln(2, "F", 0.09, parent=1)], baseline_direction="min")
    check("two attempts, even improving ones, are not yet three",
          c.select_action(500, 1000, rng=random.Random(1))["action"] == "deepen")
    off = _SearchArchive(min_chain_tries=1)
    off.replay([_ln(1, "F", 0.10), _ln(2, "G", 0.12)], baseline_direction="min")
    seen = {off.select_action(500, 1000, rng=random.Random(s))["action"] for s in range(80)}
    check("min_chain_tries=1 leaves it to the sampler", len(seen) > 1, seen)


def test_allocator_asks_the_allocation_question() -> None:
    import random
    a = SearchArchive()
    check("an empty archive can only open a new family",
          a.select_action(100, 100)["action"] == "new_family")

    a.replay([_ln(1, "F", 0.10), _ln(2, "F", 0.09, parent=1)], baseline_direction="min")
    seen = {a.select_action(500, 1000, rng=random.Random(s))["action"] for s in range(60)}
    check("all three actions are reachable",
          seen == {"deepen", "widen", "new_family"}, seen)

    d = [a.select_action(500, 1000, rng=random.Random(s)) for s in range(200)]
    deep = [x for x in d if x["action"] == "deepen"]
    check("a deepen decision names the lineage it will refine",
          all(x.get("lineage_id") is not None for x in deep))
    check("a deepen decision carries the elite to mutate from",
          all(x.get("elite") for x in deep))
    check("a deepen decision explains itself",
          all("still improving" in x["rationale"] or "refining" in x["rationale"] for x in deep))
    check("no budget means no action", a.select_action(0, 100)["action"] == "stop")


def test_allocation_follows_the_evidence() -> None:
    """The split between refining and exploring must be learned, not fixed.

    Xin26's result is that the optimal depth/breadth split is task-dependent
    and unknown in advance, so a fixed schedule is the wrong shape.
    """
    import random
    from collections import Counter

    def share(hist, new_wins, new_losses, n=400):
        a = SearchArchive()
        a.replay(hist, baseline_direction="min")
        a._newfam_wins, a._newfam_losses = new_wins, new_losses
        rng = random.Random(11)
        c = Counter(a.select_action(500, 1000, rng=rng)["action"] for _ in range(n))
        return {k: c[k] / n for k in ("deepen", "widen", "new_family")}

    improving = [_ln(1, "F", 0.10)] + [_ln(i, "F", 0.10 - 0.005 * i, parent=i - 1)
                                       for i in range(2, 6)]
    flat = [_ln(1, "F", 0.10)] + [_ln(i, "F", 0.10, parent=i - 1) for i in range(2, 6)]

    good_chain = share(improving, 1, 12)   # chain works, new families do not
    dead_chain = share(flat, 12, 1)        # chain stalled, new families work

    check("a productive chain is deepened more than a stalled one",
          good_chain["deepen"] > dead_chain["deepen"],
          f"{good_chain['deepen']:.2f} vs {dead_chain['deepen']:.2f}")
    check("new families are opened more when they have been paying off",
          dead_chain["new_family"] > good_chain["new_family"],
          f"{dead_chain['new_family']:.2f} vs {good_chain['new_family']:.2f}")


def test_deepen_does_not_win_by_arithmetic() -> None:
    """The maximum of N Beta(1,1) draws concentrates at N/(N+1).

    Sampling every lineage and taking the max would pick "deepen" ~98% of the
    time with 39 lineages -- as it did on our own archive -- however badly
    those chains were doing. That is the count winning, not the evidence.
    """
    import random
    from collections import Counter
    many = SearchArchive()
    many.replay([_ln(i, f"F{i}", 0.10) for i in range(1, 40)], baseline_direction="min")
    check("39 unrefined roots exist", len(many.lineages()) == 39)
    rng = random.Random(3)
    c = Counter(many.select_action(500, 1000, rng=rng)["action"] for _ in range(400))
    deepen = c["deepen"] / 400
    check("deepen does not dominate merely because there are many lineages",
          deepen < 0.60, f"deepen share {deepen:.2f} over 39 unrefined roots")


def test_replay_relearns_the_arms() -> None:
    a = SearchArchive()
    a.replay([_ln(1, "F", 0.10, action="new_family"),
              _ln(2, "F", 0.09, parent=1, action="deepen"),
              _ln(3, "G", 0.20, action="new_family")], baseline_direction="min")
    # One new_family entry is recorded, not two: the FIRST scored candidate in
    # a study has no incumbent to beat, so counting it as a win would credit
    # every arm for merely going first.
    check("a resumed study remembers which arms paid off",
          (a._newfam_wins, a._newfam_wins + a._newfam_losses) == (0, 1),
          f"{a._newfam_wins}/{a._newfam_wins + a._newfam_losses}")

    b = SearchArchive()
    b.replay([_ln(1, "F", 0.10), _ln(2, "F", 0.09, parent=1)], baseline_direction="min")
    check("history without search_action leaves the arms at their priors",
          b._newfam_wins == 0 and b._widen_wins == 0)


def test_widen_is_not_mistaken_for_a_refinement() -> None:
    """`widen` clears the elite on purpose -- it starts a NEW chain.

    The proposer's prompt builder had no branch for that, so a widen pick fell
    through to the "build on the elite" text with an empty elite and produced
    "Build on family 'X' (best result so far, from iteration ?): ." -- a
    literal question mark, no formula, no runtime coefficients -- and then
    asked for a base_case_dir that had never been shown. A candidate answering
    with action_type=experiment was dropped for having no valid base case.

    Invisible on a wide archive, where widen is served by the empty-strategy-
    cell branch, and live as soon as a family's four strategy cells fill up --
    which is what a small focused study looks like.
    """
    import random
    from pathlib import Path as _P

    def e(i, fam, strat, v):
        return {"action_type": "code_mod", "variant_name": f"v{i}", "family": fam,
                "strategy": strat, "iteration": i, "model_description": f"model {i}",
                "case_dir": f"/tmp/c{i}",
                "score": {"metric": "m", "value": v, "direction": "min"}}

    # All four strategy cells filled, so there is no empty cell to offer and
    # select_niche must return a real niche -- the shape that used to break.
    a = SearchArchive()
    a.replay([e(1, "A", "analytic", 0.10), e(2, "A", "sweep", 0.11),
              e(3, "A", "solver_fit", 0.12), e(4, "A", "offline_fit", 0.13)],
             baseline_direction="min")

    broken_shape = 0
    for seed in range(400):
        d = a.select_action(500, 1000, rng=random.Random(seed))
        if d["action"] != "widen":
            continue
        check_once = (not d.get("is_new")) and (not d.get("is_new_strategy"))
        if check_once:
            broken_shape += 1
            check("a widen pick carries no elite to refine", d.get("elite") in (None, {}))
            check("a widen pick still names its family", bool(d.get("family")))
            break
    check("the previously-broken widen shape is reachable at all", broken_shape > 0)

    # The prompt builder must special-case it rather than falling through.
    src = _P("src/cfd_langgraph/manager/tools.py").read_text()
    check("the proposer prompt has a widen branch", "WIDEN family" in src)
    check("widen tells the proposer not to reuse a parent model",
          "do NOT use action_type=experiment" in src)
    check("widen asks for a genuinely different formulation",
          "attack the same" in src and "different way" in src)


def _ch(i, fam, v, parent=None, strat="analytic"):
    d = {"action_type": "code_mod", "variant_name": f"v{i}", "family": fam,
         "strategy": strat, "iteration": i,
         "score": {"metric": "m", "value": v, "direction": "min"}}
    if parent is not None:
        d["parent_iteration"] = parent
    return d


def _chfail(i, fam, parent, strat="analytic"):
    return {"action_type": "code_mod", "variant_name": f"f{i}", "family": fam,
            "strategy": strat, "iteration": i, "parent_iteration": parent,
            "score": None}


def _deepen_share(hist, n=1200):
    import random
    from collections import Counter
    a = SearchArchive()
    a.replay(hist, baseline_direction="min")
    c = Counter()
    for seed in range(n):
        d = a.select_action(500, 1000, rng=random.Random(seed))
        if d["action"] == "deepen":
            c[d["lineage_id"]] += 1
    total = sum(c.values()) or 1
    return {k: v / total for k, v in c.items()}


def test_a_chains_history_is_not_capped_by_the_population() -> None:
    """The per-cell cap bounds stored artifacts, not what the allocator knows.

    A six-step chain living in one cell reported a three-point trace, so its
    momentum evidence was clipped to population_size and the trace shown to the
    proposer was simply wrong.
    """
    a = SearchArchive(population_size=3)
    a.replay([_ch(1, "A", 0.120)] + [_ch(i, "A", 0.120 - 0.004 * i, i - 1) for i in range(2, 7)],
             baseline_direction="min")
    lin = list(a.lineages().values())[0]
    check("a 6-step chain reports all 6 scores", len(lin["score_trace"]) == 6,
          len(lin["score_trace"]))
    check("depth is still right", lin["depth"] == 5, lin["depth"])
    check("the population itself stays capped",
          len(list(a.niches.values())[0]["population"]) == 3)


def test_failed_attempts_count_against_their_chain() -> None:
    """A chain whose builds keep failing is not as promising as one that works.

    Only scored candidates entered the population, so a chain that had failed
    to compile three times running was indistinguishable from one that never
    failed -- same depth, same trace, same last_gain -- and kept collecting
    refinements it could not use.
    """
    a = SearchArchive()
    a.replay([_ch(1, "A", 0.10), _ch(2, "A", 0.09, 1)] + [_chfail(10 + k, "A", 2) for k in range(3)],
             baseline_direction="min")
    lin = list(a.lineages().values())[0]
    check("failures are recorded against the chain", lin["failures"] == 3, lin["failures"])
    check("they do not corrupt the score trace", lin["score_trace"] == [0.10, 0.09])

    base = [_ch(1, "A", 0.1000), _ch(2, "A", 0.0985, 1), _ch(3, "A", 0.0970, 2),
            _ch(10, "B", 0.0971)]
    clean = _deepen_share(base).get(1, 0.0)
    failing = _deepen_share(base + [_chfail(20 + k, "A", 3) for k in range(6)]).get(1, 0.0)
    check("repeated build failures reduce a chain's share of refinements",
          failing < clean - 0.15, f"clean {clean:.2f} -> failing {failing:.2f}")


def test_duplicate_models_do_not_multiply_their_odds() -> None:
    """Re-implementations of one model are one piece of evidence, not N.

    Each landed as its own root with the same tip score and drew its own
    sample, so a model implemented eight times was eight times as likely to be
    picked on no extra evidence.
    """
    import random
    from collections import Counter
    # Eight copies of a mediocre model against one genuinely better model.
    # Before deduplication the copies won on count alone; the better model has
    # to win, or the search refines whatever happened to be re-implemented most.
    dupes = [_ch(i, f"F{i}", 0.100) for i in range(1, 9)]
    better = [_ch(20, "G", 0.090)]
    a = SearchArchive()
    a.replay(dupes + better, baseline_direction="min")
    check("all nine start as separate lineages", len(a.lineages()) == 9)

    c = Counter()
    for seed in range(1200):
        d = a.select_action(500, 1000, rng=random.Random(seed))
        if d["action"] == "deepen":
            c[d["lineage_id"]] += 1
    total = sum(c.values()) or 1
    dup_roots = set(range(1, 9))
    picked = {k for k, v in c.items() if v}
    check("only one representative of the duplicate set is ever offered",
          len(picked & dup_roots) <= 1, sorted(picked & dup_roots))
    check("eight copies cannot outvote one better model",
          c[20] / total > sum(c[r] for r in dup_roots) / total,
          f"better {c[20] / total:.2f} vs copies {sum(c[r] for r in dup_roots) / total:.2f}")


def test_every_arm_carries_the_same_kind_of_evidence() -> None:
    """deepen was judged per-lineage while the others were judged globally.

    record_action_outcome dropped "deepen" on the floor, so a study in which
    every refinement failed learned nothing from it while widen and new_family
    accumulated win rates -- two scales compared as one.
    """
    a = SearchArchive()
    for action, improved in [("deepen", True), ("deepen", False), ("widen", True),
                             ("new_family", False)]:
        a.record_action_outcome(action, improved)
    check("deepen outcomes are recorded", (a._deepen_wins, a._deepen_losses) == (1, 1),
          (a._deepen_wins, a._deepen_losses))
    check("widen outcomes are recorded", (a._widen_wins, a._widen_losses) == (1, 0))
    check("new_family outcomes are recorded", (a._newfam_wins, a._newfam_losses) == (0, 1))

    b = SearchArchive()
    b.replay([dict(_ch(1, "A", 0.10), search_action="new_family"),
              dict(_ch(2, "A", 0.09, 1), search_action="deepen"),
              dict(_ch(3, "B", 0.20), search_action="new_family")],
             baseline_direction="min")
    check("a resumed study relearns the deepen arm too",
          b._deepen_wins + b._deepen_losses == 1,
          (b._deepen_wins, b._deepen_losses))


def test_a_lineage_is_never_deleted_by_the_population_cap() -> None:
    """The cap bounds stored artifacts; it must not bound WHO can be chosen.

    Deriving lineage membership from the capped per-cell populations deleted
    whole chains: one whose members all rank below the top `population_size`
    of their cell vanished from the allocator entirely -- not truncated, gone
    -- while _chain_scores still held it, so nothing looked broken. The chain
    most worth continuing is often exactly the one still climbing from a poor
    start, which is the one this dropped.
    """
    import random
    from collections import Counter
    a = SearchArchive(population_size=3)
    a.replay([_ch(1, "A", 0.090), _ch(2, "A", 0.091), _ch(3, "A", 0.092),
              _ch(4, "A", 0.20), _ch(5, "A", 0.15, 4), _ch(6, "A", 0.12, 5)],
             baseline_direction="min")
    lin = a.lineages()
    check("the buried chain is still a lineage", 4 in lin, sorted(lin))
    check("its history is intact", lin[4]["score_trace"] == [0.20, 0.15, 0.12])
    check("the cell population is still capped",
          len(list(a.niches.values())[0]["population"]) == 3)

    c = Counter()
    for seed in range(1200):
        d = a.select_action(500, 1000, rng=random.Random(seed))
        if d["action"] == "deepen":
            c[d["lineage_id"]] += 1
    check("and it can actually be selected", c[4] > 0, dict(c))
    check("its momentum earns it a real share", c[4] / max(1, sum(c.values())) > 0.15,
          c[4] / max(1, sum(c.values())))


def test_quality_survives_a_degenerate_or_outlier_archive() -> None:
    """CFD produces both cases routinely, and min-max broke on each.

    A closure that destabilises the solver returns an enormous error and, as
    the single maximum, compressed every real lineage toward the same quality.
    And with one lineage or all-equal scores, `(hi - lo) or 1.0` handed 0.0 to
    everything, so the allocator refused to deepen the only chain it had --
    the state of every campaign's opening rounds.
    """
    import random
    from collections import Counter

    def actions(hist, n=900):
        a = SearchArchive()
        a.replay(hist, baseline_direction="min")
        return Counter(a.select_action(500, 1000, rng=random.Random(s))["action"]
                       for s in range(n))

    one = actions([_ch(1, "A", 0.09)])
    check("a single-lineage archive still deepens", one["deepen"] / 900 > 0.20,
          one["deepen"] / 900)
    tied = actions([_ch(1, "A", 0.09), _ch(2, "B", 0.09), _ch(3, "C", 0.09)])
    check("an all-equal archive still deepens", tied["deepen"] / 900 > 0.20,
          tied["deepen"] / 900)

    def top_share(hist, n=900):
        a = SearchArchive()
        a.replay(hist, baseline_direction="min")
        c = Counter()
        for s in range(n):
            d = a.select_action(500, 1000, rng=random.Random(s))
            if d["action"] == "deepen":
                c[round(a.lineages()[d["lineage_id"]]["tip"]["score"], 3)] += 1
        return c[0.09] / max(1, sum(c.values()))

    clean = top_share([_ch(1, "A", 0.09), _ch(2, "B", 0.10), _ch(3, "C", 0.11)])
    withdiv = top_share([_ch(1, "A", 0.09), _ch(2, "B", 0.10), _ch(3, "C", 0.11),
                         _ch(4, "D", 5.0)])
    check("one diverged candidate does not flatten the ranking",
          withdiv > 0.5 * clean, f"clean {clean:.2f} -> with outlier {withdiv:.2f}")


def test_widen_can_never_open_a_new_family() -> None:
    """select_action zeroes the new_family arm when the budget reserve forbids
    one, then delegated `widen` to select_niche, which appended its own
    unconditional new-family option with no budget gate. The reserve was
    circumvented, the proposer was told "target a NEW model family", and the
    outcome was credited to the widen arm.
    """
    import random
    from collections import Counter
    a = SearchArchive()
    a.replay([_ch(1, "famA", 0.10), _ch(2, "famA", 0.11)], baseline_direction="min")
    c = Counter()
    for seed in range(1500):
        # budget 50 against a reserve of 400: new families are forbidden.
        d = a.select_action(50, 4000, rng=random.Random(seed))
        c[(d["action"], bool(d.get("is_new")))] += 1
    leaked = sum(v for k, v in c.items() if k == ("widen", True))
    check("no widen pick comes back as a new family", leaked == 0, dict(c))
    check("widen still happens", sum(v for k, v in c.items() if k[0] == "widen") > 0)
    check("and it names a real family",
          a.select_niche(50, 4000, allow_new_family=False).get("family") is not None)


def test_a_batch_does_not_pick_the_same_lineage_twice() -> None:
    """Two identical "refine lineage 17" instructions in one prompt cost a
    slot: the duplicate is rejected downstream, the batch shrinks and the round
    is wasted. The caller's visit bump cannot prevent it because the deepen
    path never reads `visits`."""
    import random
    a = SearchArchive()
    a.replay([_ch(i, f"F{i}", 0.10 + 0.001 * i) for i in range(1, 6)],
             baseline_direction="min")
    repeats = 0
    for trial in range(300):
        rng = random.Random(trial)
        picked, seen_repeat = set(), False
        for _ in range(4):
            d = a.select_action(500, 4000, rng=rng, exclude_lineages=picked)
            lid = d.get("lineage_id")
            if lid is not None:
                if lid in picked:
                    seen_repeat = True
                picked.add(lid)
        repeats += seen_repeat
    check("no batch repeats a lineage", repeats == 0, repeats)


def test_a_failed_candidate_is_a_loss_for_the_arm_that_chose_it() -> None:
    """The arms learned only from scored candidates, so an arm that reliably
    produced uncompilable candidates was never charged -- 11 of 55 candidates
    and 21% of the budget on the real archive -- and kept being bought."""
    hist = [
        dict(_ch(1, "A", 0.10), search_action="new_family"),
        {"action_type": "code_mod", "variant_name": "b", "family": "B",
         "strategy": "analytic", "iteration": 2, "search_action": "new_family",
         "score": None},
        {"action_type": "code_mod", "variant_name": "c", "family": "C",
         "strategy": "analytic", "iteration": 3, "search_action": "new_family",
         "score": None},
    ]
    a = SearchArchive()
    a.replay(hist, baseline_direction="min")
    check("both failures are charged to the arm",
          a._newfam_wins + a._newfam_losses == 2,
          (a._newfam_wins, a._newfam_losses))
    check("and neither counts as a win", a._newfam_wins == 0, a._newfam_wins)

    # The first scored candidate has no incumbent to beat; it is a baseline,
    # not evidence that the arm works.
    b = SearchArchive()
    b.replay([dict(_ch(1, "A", 0.10), search_action="new_family")],
             baseline_direction="min")
    check("the first scored candidate is not recorded as a win",
          b._newfam_wins == 0, b._newfam_wins)


def test_a_lineage_is_a_tree_not_a_sequence() -> None:
    """deepen hands back the lineage's BEST member, so a regression makes the
    next refinement a SIBLING rather than a next step.

    Reading every member in iteration order as a chain then invents momentum
    out of the gap between two siblings: on a six-candidate tree `gained` came
    out 0.0710 against a true best-path gain of 0.0183 -- a 3.9x inflation,
    worth +4.3 pseudo-counts at _gain_weight 60 against a _lineage_prior of
    3.0. Every regression manufactured a large fake gain on the recovery step.
    """
    a = SearchArchive()
    a.replay([_ch(1, "F", 0.110), _ch(2, "F", 0.112, 1), _ch(3, "F", 0.109, 1),
              _ch(4, "F", 0.113, 3), _ch(5, "F", 0.108, 3), _ch(6, "F", 0.111, 5)],
             baseline_direction="min")
    lin = a.lineages()[1]

    check("the trace is the path from root to tip, not every attempt",
          lin["score_trace"] == [0.110, 0.109, 0.108], lin["score_trace"])
    check("every scored attempt is still retained separately",
          len(lin["all_scored"]) == 6, len(lin["all_scored"]))
    check("depth is the length of that path", lin["depth"] == 2, lin["depth"])
    check("the tip is the best member", lin["tip"]["iteration"] == 5)

    hist = lin["history"]
    rel = [(hist[i - 1]["norm_score"] - hist[i]["norm_score"]) / abs(hist[i - 1]["norm_score"])
           for i in range(1, len(hist))]
    gained = sum(max(0.0, g) for g in rel)
    check("momentum is not inflated by sibling-to-sibling gaps",
          abs(gained - 0.0183) < 0.001, f"{gained:.4f} (inflated value was 0.0710)")

    # A pure star -- one root, five siblings, no chain -- must not read as depth.
    star = SearchArchive()
    star.replay([_ch(1, "F", 0.110)] + [_ch(i, "F", 0.111 + 0.001 * i, 1) for i in range(2, 7)],
                baseline_direction="min")
    check("a star of siblings has depth 0", star.lineages()[1]["depth"] == 0,
          star.lineages()[1]["depth"])


def test_select_niche_can_actually_hand_over_an_elite() -> None:
    """At strategy_transfer=1.0 / prior_visits=0 an empty strategy cell carries
    the family's full q PLUS the maximal zero-visit bonus, so it strictly
    dominates the niche it inherited from -- and select_niche could never
    return a real elite while budget_remaining >= the new-family reserve. Since
    select_action's `widen` arm is served entirely by select_niche, every widen
    came back elite=None: a scratch start, not a new lineage in a known family.
    """
    import json as _json
    from pathlib import Path as _P
    from collections import Counter
    # runs/ is gitignored, so the real archive ships as a fixture: the fields
    # SearchArchive reads from runs/closure_20260826_codex/.../history.json.
    hist = _json.loads(
        (_P(__file__).resolve().parent / "fixtures" / "closure_20260826_codex_history.json").read_text()
    )
    a = SearchArchive()
    a.replay(hist, baseline_direction="min")
    c = Counter()
    for budget in range(1, 4000, 7):
        sel = a.select_niche(budget, 4000)
        if sel.get("is_new"):
            c["new"] += 1
        elif sel.get("is_new_strategy"):
            c["empty_cell"] += 1
        elif sel.get("elite"):
            c["real_exploit"] += 1
    check("an elite is reachable at ordinary budgets",
          c["real_exploit"] > c["empty_cell"], dict(c))
    check("the defaults match the calibration the comments argue for",
          (SearchArchive().strategy_transfer, SearchArchive().strategy_prior_visits) == (0.5, 1),
          (SearchArchive().strategy_transfer, SearchArchive().strategy_prior_visits))


def test_dedup_tolerance_clears_solver_reproducibility() -> None:
    """Two builds of the same closure do not return bit-identical scores.

    The dedup added earlier used a 1e-9 relative tolerance, which only ever
    collapsed the no-op candidates that returned the baseline number
    bit-for-bit. On the real archive (closure_20260826_codex) iterations
    44/52/39 are the same b1=0.90 Bradshaw limiter implemented three times,
    spread by 2.2e-6 relative -- 2200x that tolerance -- and took 52% of ALL
    deepen mass between them.

    The previous version of this test built its duplicates at EXACTLY 0.100, so
    it tested the mechanism and never the constant, and passed throughout.
    """
    # Same model, three builds, differing at the 7th significant figure --
    # gentler than the 2.2e-6 the real archive shows.
    clones = [_ch(1, "F", 0.0739291), _ch(2, "F", 0.0739292), _ch(3, "F", 0.0739293)]
    distinct = [_ch(4, "G", 0.0921980), _ch(5, "H", 0.0928690)]
    share = _deepen_share(clones + distinct)
    offered = set(share)

    check("round-off clones collapse to a single representative",
          len(offered & {1, 2, 3}) == 1, f"offered {sorted(offered & {1, 2, 3})}")

    # The right comparison is not an absolute cap -- this model IS the best in
    # a three-model archive, so its representative legitimately takes most of
    # deepen. What must not happen is the GROUP drawing more than one copy of
    # the model would, which is what three independent samples bought.
    clone_mass = sum(v for k, v in share.items() if k in {1, 2, 3})
    solo_mass = sum(v for k, v in _deepen_share(clones[:1] + distinct).items()
                    if k in {1, 2, 3})
    solo_offered = set(_deepen_share(clones[:1] + distinct))
    check("three copies offer the allocator no more choices than one copy does",
          len(offered) == len(solo_offered),
          f"{len(offered)} lineages offered with three copies, "
          f"{len(solo_offered)} with one")
    check("and they draw no more mass between them",
          abs(clone_mass - solo_mass) < 0.10,
          f"{clone_mass:.0%} with three copies vs {solo_mass:.0%} with one")

    # The other half: genuinely distinct models must NOT be merged. These two
    # differ by 6.2e-4 relative, the tightest real pair in the archive.
    check("genuinely distinct models stay separate lineages",
          {4, 5} <= offered or len(offered) >= 3,
          f"offered {sorted(offered)}")

    a = SearchArchive()
    a.replay(clones + distinct, baseline_direction="min")
    rel_clone = abs(0.0739291 - 0.0739293) / 0.0739293
    rel_distinct = abs(0.0921980 - 0.0928690) / 0.0928690
    check("the tolerance sits between reproducibility noise and real spacing",
          rel_clone < a._duplicate_rtol < rel_distinct,
          f"clone {rel_clone:.2e} < rtol {a._duplicate_rtol:.0e} < distinct {rel_distinct:.2e}")


def test_a_stalled_chain_stops_being_bought() -> None:
    """A chain whose refinements keep failing to beat its tip must decay.

    Reading momentum off the root->tip path removed a 3.9x gain inflation, but
    the tip is by definition the chain's best member -- so a refinement that
    scored and lost is a SIBLING and never appears on the path. `lost` stayed
    0, `gained` kept its old value, and `failures` counts only SCORELESS
    attempts, so a chain that had burned five consecutive refinements looked
    identical to one that had just improved.

    Chain A improved once, then missed five times. Chain B improved once. Chain
    C is a fresh root at a comparable score. A took 87% of deepen before this.
    """
    hist = [_ch(1, "A", 0.110), _ch(2, "A", 0.090, 1)]
    # Five refinements of A's tip, every one worse -- so all five are siblings.
    for it, v in zip(range(3, 8), (0.098, 0.101, 0.0955, 0.112, 0.0999)):
        hist.append(_ch(it, "A", v, 2))
    hist += [_ch(10, "B", 0.110), _ch(11, "B", 0.091, 10), _ch(20, "C", 0.092)]

    a = SearchArchive()
    a.replay(hist, baseline_direction="min")
    lin = a.lineages()

    check("the stalled attempts are counted", lin[1]["stalled"] == 5, lin[1]["stalled"])
    check("a clean chain has no stall", lin[10]["stalled"] == 0, lin[10]["stalled"])
    check("the tip is still the best member, not the last attempt",
          lin[1]["tip"]["iteration"] == 2, lin[1]["tip"]["iteration"])
    check("the last ATTEMPT is known to have regressed",
          lin[1]["last_attempt_regressed"] is True)
    check("a chain that has not stalled reports no regression",
          lin[10]["last_attempt_regressed"] is False)

    share = _deepen_share(hist)
    # Same archive with the five misses deleted, i.e. what the allocator saw
    # before the stall signal existed.
    unstalled = _deepen_share([c for c in hist if c["iteration"] not in range(3, 8)])
    check("the stalled chain no longer monopolises deepen",
          share.get(1, 0) < 0.30,
          f"{share.get(1, 0):.0%} of deepen, vs {unstalled.get(1, 0):.0%} "
          f"when its five misses are hidden")
    check("the healthy chain overtakes it",
          share.get(10, 0) > share.get(1, 0),
          f"stalled {share.get(1, 0):.0%} vs healthy {share.get(10, 0):.0%}")
    check("hiding the misses really does flip the order (else this proves nothing)",
          unstalled.get(1, 0) > unstalled.get(10, 0),
          f"{unstalled.get(1, 0):.0%} vs {unstalled.get(10, 0):.0%}")


def test_select_niche_quality_survives_a_diverged_outlier() -> None:
    """select_niche must rank, not min-max, for the reason select_action does.

    A closure that destabilises the solver returns an enormous error. Under
    min-max that one outlier sets `hi`, every real niche compresses toward 1.0,
    and the visit-count exploration bonus decides instead. select_action was
    fixed for this; select_niche -- the entire `widen` arm -- was not, and no
    test here ever called it with an outlier.

    This asserts on what select_niche actually PICKS. An earlier version of
    this test recomputed the percentile rank inline and compared it to itself,
    so it passed with the min-max code still in place.
    """
    # A is decisively the best mechanism and has been visited three times;
    # B is clearly worse and fresh, so only the exploration bonus favours it.
    base = [_ch(1, "A", 0.090), _ch(2, "A", 0.092, 1), _ch(3, "A", 0.091, 2),
            _ch(4, "B", 0.110)]

    def pick(hist):
        a = SearchArchive()
        a.replay(hist, baseline_direction="min")
        # allow_new_family=False so this is the widen decision, not an escape
        # into an untried mechanism.
        return a.select_niche(budget_remaining=500, budget_total=1000,
                              allow_new_family=False)["family"]

    clean = pick(base)
    # One diverged candidate in a third family: the solver blew up and the
    # metric came back three orders of magnitude high.
    outlier = pick(base + [_ch(5, "D", 55.0)])

    check("without an outlier, widen goes to the better mechanism",
          clean == "A", f"picked {clean}")
    check("one diverged candidate does not flip the widen decision",
          outlier == "A", f"picked {outlier} once a candidate diverged")


def test_the_endgame_pick_asks_for_an_experiment() -> None:
    """The last-scraps branch must emit experiment instructions, not code_mod.

    Labelling that pick `action="deepen"` (so replay charges the arms for it)
    made it fall into the deepen prompt branch, which ends in `continue` and so
    skipped the experiment_only sentence entirely. The deepen text says "use
    action_type=code_mod", while the caller force-sets action="experiment" and
    then requires non-empty finite `parameters` -- which a proposal written as
    a code_mod has no reason to supply, so the candidate was dropped and this
    branch returned an empty batch. It is the last-scraps branch, so an empty
    batch there ends the study.
    """
    import ast
    src = Path(__file__).resolve().parents[1] / "src/cfd_langgraph/manager/tools.py"
    text = src.read_text(encoding="utf-8")
    fn = next(n for n in ast.walk(ast.parse(text))
              if isinstance(n, ast.FunctionDef) and "propose_candidates" in n.name)

    # Only the branches that BUILD PROMPT TEXT. `experiment_only` is also
    # tested later where the candidate is normalised, and ast.walk is not in
    # source order, so match on the body rather than taking the first hit.
    prompt_ifs = [
        n for n in ast.walk(fn)
        if isinstance(n, ast.If)
        and "niche_lines.append" in (ast.get_source_segment(text, n) or "")
    ]

    def branch(token):
        hits = [n for n in prompt_ifs if token in ast.dump(n.test)]
        return min(hits, key=lambda n: n.lineno) if hits else None

    exp = branch("experiment_only")
    deep = branch("deepen")
    check("the experiment_only prompt branch exists", exp is not None)
    check("the deepen prompt branch still exists", deep is not None)
    check("experiment_only is checked BEFORE deepen",
          exp is not None and deep is not None and exp.lineno < deep.lineno,
          f"experiment_only at {exp and exp.lineno}, deepen at {deep and deep.lineno}")

    # And that the branch actually reached asks for an experiment. Read the
    # STRING LITERALS, not the source text: the comments in this branch
    # explain the bug and quote both action types, so matching on raw source
    # reports whatever the comment says rather than what the prompt says.
    emitted = " ".join(
        n.value for n in ast.walk(exp)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    )
    check("the endgame text asks for action_type=experiment",
          "action_type=experiment" in emitted)
    check("the endgame text does not tell the proposer to rebuild",
          "action_type=code_mod" not in emitted, emitted[:120])
    check("the endgame branch does not fall through into deepen",
          any(isinstance(n, ast.Continue) for n in ast.walk(exp)))


def test_the_tip_survives_a_lineage_spanning_two_cells() -> None:
    """`tip` must come from the uncapped chain record, not the capped cells.

    "The cap never drops the best member" holds only WITHIN one cell, and a
    lineage stops being confined to one cell as soon as a refinement is
    reclassified -- which the DEEPEN prompt actively causes by steering toward
    action_type=experiment, which normalize_strategy bins as `sweep`. The
    parent then sits in a crowded `analytic` cell and can be evicted while its
    worse child sits safely in `sweep`.
    """
    hist = [
        _ch(1, "F", 0.100),                       # root, analytic
        _ch(2, "F", 0.080, 1),                    # the true best, analytic
        _ch(3, "F", 0.090, 2, strat="sweep"),     # reclassified refinement
        # Three unrelated candidates crowd the analytic cell (population 3).
        _ch(4, "F", 0.050), _ch(5, "F", 0.060), _ch(6, "F", 0.070),
    ]
    a = SearchArchive()
    a.replay(hist, baseline_direction="min")
    lin = a.lineages()[1]

    survivors = [m["iteration"] for m in a.niches[("F", "analytic")]["population"]]
    check("iteration 2 really was evicted from its cell (else this proves nothing)",
          2 not in survivors, f"population {survivors}")
    check("the tip is still the chain's best member",
          lin["tip"]["iteration"] == 2, f"tip is iteration {lin['tip']['iteration']}")
    check("the tip carries a history_entry the proposer can mutate",
          isinstance(lin["tip"].get("history_entry"), dict)
          and lin["tip"]["history_entry"].get("variant_name") == "v2",
          str(lin["tip"].get("history_entry"))[:80])
    check("best_norm_score is not understated",
          abs(lin["best_norm_score"] - 0.080) < 1e-12, lin["best_norm_score"])
    check("the trace does not show a regression that never happened",
          lin["score_trace"] == [0.100, 0.080], lin["score_trace"])


def test_excluding_a_lineage_does_not_promote_its_twin() -> None:
    """Batch de-correlation must exclude the whole duplicate group.

    The exclusion runs before the `_duplicate_rtol` dedup, so removing a
    representative simply handed its slot to the near-identical
    re-implementation the dedup exists to hide. Measured on the real archive:
    excluding lineage 39 made lineage 44 selectable, and the two differ by
    1.6e-7 relative -- three orders inside the tolerance. 18% of four-candidate
    batches came back holding two deepen picks the archive itself calls the
    same model, at ~48 solver runs each. Nothing downstream catches it.
    """
    import random
    # Three builds of one model plus two genuinely distinct ones.
    hist = [_ch(1, "F", 0.073929), _ch(2, "F", 0.0739292), _ch(3, "F", 0.0739294),
            _ch(4, "G", 0.092198), _ch(5, "H", 0.092869)]
    a = SearchArchive()
    a.replay(hist, baseline_direction="min")

    def offered(excl):
        seen = set()
        for seed in range(400):
            d = a.select_action(500, 1000, rng=random.Random(seed), exclude_lineages=excl)
            if d["action"] == "deepen":
                seen.add(d["lineage_id"])
        return seen

    rep = next(iter(offered(set()) & {1, 2, 3}))
    after = offered({rep})
    check("excluding the representative does not offer its twins",
          not (after & {1, 2, 3}), f"still offered {sorted(after & {1, 2, 3})}")
    check("but genuinely distinct lineages are still available",
          after & {4, 5}, f"offered {sorted(after)}")

    # And the batch-level symptom is gone.
    bad = 0
    for seed in range(600):
        rng = random.Random(seed); excl = set(); picks = []
        for _ in range(4):
            d = a.select_action(500, 1000, rng=rng, exclude_lineages=excl)
            if d["action"] == "deepen" and d["lineage_id"] is not None:
                picks.append(d["lineage_id"]); excl.add(d["lineage_id"])
        if any(a._same_model(a.lineages()[x]["best_norm_score"],
                             a.lineages()[y]["best_norm_score"])
               for i, x in enumerate(picks) for y in picks[i + 1:]):
            bad += 1
    check("no batch proposes two picks the archive calls the same model",
          bad == 0, f"{bad}/600 batches")


def test_one_lucky_step_cannot_capture_the_whole_budget() -> None:
    """A step's credit must not be scaled by the objective's distance from zero.

    `denom = abs(prev)` is only valid for a ratio-scale metric. The metric
    proposer may author correlation, r2, iou, skill or accuracy (baseline_setup
    lists them), and all of those sit near or cross zero for a poor closure. One
    ordinary refinement of IoU 0.02 -> 0.45 was credited a relative gain of
    21.5 -- 1290 pseudo-counts against a _lineage_prior of 3.0 -- so alpha
    swamped beta, the draw was ~1.0 deterministically, and 98.2% of every
    decision went to the WORST lineage in the archive. `gained` is a property of
    the whole path, so the lock was permanent.
    """
    import random
    from collections import Counter

    def iou(i, fam, v, parent=None):
        d = {"action_type": "code_mod", "variant_name": f"v{i}", "family": fam,
             "strategy": "analytic", "iteration": i,
             "score": {"metric": "recirculation_region_iou", "value": v, "direction": "max"}}
        if parent is not None:
            d["parent_iteration"] = parent
        return d

    # Lineage 1 climbs from near zero but is still the WORST model in the archive.
    hist = [iou(1, "A", 0.02), iou(2, "A", 0.45, 1),
            iou(3, "B", 0.85), iou(4, "C", 0.83), iou(5, "D", 0.82)]
    a = SearchArchive()
    a.replay(hist, baseline_direction="max")
    c = Counter()
    for seed in range(1500):
        d = a.select_action(500, 1000, rng=random.Random(seed))
        c[(d["action"], d.get("lineage_id"))] += 1
    worst = c[("deepen", 1)] / 1500.0
    check("the worst lineage does not capture the archive",
          worst < 0.25, f"{worst:.1%} of all decisions (was 98.2%)")
    check("the better lineages remain reachable",
          c[("deepen", 3)] + c[("widen", None)] + c[("new_family", None)] > 0.5 * 1500,
          f"{(c[('deepen', 3)] + c[('widen', None)] + c[('new_family', None)]) / 1500:.0%}")

    # The clamp must not flatten every good step into one value -- if it did,
    # two chains with very different momentum would be indistinguishable.
    fast = _deepen_share([_ch(1, "A", 0.1000), _ch(2, "A", 0.0800, 1),
                          _ch(10, "B", 0.1000), _ch(11, "B", 0.0995, 10)])
    check("a fast chain still outranks a crawling one after clamping",
          fast.get(1, 0) > fast.get(10, 0) + 0.20,
          f"fast {fast.get(1, 0):.2f} vs slow {fast.get(10, 0):.2f}")


def test_a_scoreless_build_is_charged_once_and_still_bites() -> None:
    """Failures were charged through two channels at ~2.5x the stated weight.

    `buildable` shrank the quality prior (lowering alpha and raising beta at
    once) AND `_failure_weight * failures` was added to beta. Charging once at
    weight 1.0 made the penalty far too weak -- a chain that was the best model
    with momentum kept 96% of refinements through six failed builds. The weight
    now says what it costs.
    """
    a = SearchArchive()
    check("the failure weight is stated, not implied by two channels",
          a._failure_weight > 1.0, f"_failure_weight={a._failure_weight}")
    check("a scored miss is weighed separately from a build that will not compile",
          a._stall_weight < a._failure_weight,
          f"stall={a._stall_weight} failure={a._failure_weight}")

    base = [_ch(1, "A", 0.1000), _ch(2, "A", 0.0985, 1), _ch(3, "A", 0.0970, 2),
            _ch(10, "B", 0.0971)]
    clean = _deepen_share(base).get(1, 0.0)
    six = _deepen_share(base + [_chfail(20 + k, "A", 3) for k in range(6)]).get(1, 0.0)
    check("six failed builds still substantially reduce a chain's share",
          six < clean - 0.15, f"clean {clean:.2f} -> six failures {six:.2f}")


def test_an_exhausted_batch_still_respects_the_new_family_reserve() -> None:
    """`if not lineages` returned new_family with no budget check.

    Every other path checks `budget_remaining >= new_family_reserve` before
    opening a mechanism, because a new family cannot be developed on scraps.
    This path skipped it, and it is reachable whenever a batch has already
    excluded every lineage -- common early on, when num_candidates exceeds the
    number of lineages. The rationale also claimed the archive was empty.
    """
    import random
    a = SearchArchive()
    a.replay([_ch(1, "A", 0.10), _ch(2, "B", 0.11)], baseline_direction="min")
    # Every lineage excluded, and almost no budget left.
    d = a.select_action(3, 4000, rng=random.Random(0), exclude_lineages={1, 2})
    check("it does not claim an empty archive when the archive has entries",
          "archive is empty" not in d["rationale"], d["rationale"])
    check("and it flags that there is no budget for a new mechanism",
          d.get("budget_exhausted") is True, str(d))

    plenty = a.select_action(3000, 4000, rng=random.Random(0), exclude_lineages={1, 2})
    check("with budget available it is not flagged",
          not plenty.get("budget_exhausted"), str(plenty))


def test_a_refinement_is_judged_against_its_own_parent() -> None:
    """`deepen` is credited for beating ITS PARENT, not the archive best.

    A refinement's job is to improve the chain it is refining. select_action's
    own design note says a chain improving 1.7% per step deserves another pull
    "even while it trails a flat chain that is already better" -- and scoring
    every refinement against the archive best charged exactly that chain a loss
    on every step of a winning streak.

    Measured on the real run: all 5 refinements beat their parent, only 3 were
    credited. Constructed below: a chain that improved on its parent five times
    running, under a separate unbeatable elite, taught the deepen arm nothing
    but losses and fell to ~1% of decisions while `widen` took ~49% sitting at
    its untouched coin-flip prior.
    """
    import random
    from collections import Counter

    hist = [{"action_type": "code_mod", "variant_name": "elite", "family": "A",
             "strategy": "analytic", "iteration": 1,
             "score": {"metric": "m", "value": 0.090, "direction": "min"},
             "search_action": "new_family"}]
    v = 0.1261
    for i in range(2, 7):  # five steps, under the exploration floor of 8
        v = round(v * 0.97, 6)
        hist.append({"action_type": "code_mod", "variant_name": f"r{i}", "family": "B",
                     "strategy": "analytic", "iteration": i, "parent_iteration": i - 1,
                     "score": {"metric": "m", "value": v, "direction": "min"},
                     "search_action": "deepen", "lineage_id": 2})
    a = SearchArchive()
    a.replay(hist, baseline_direction="min")

    check("the chain never reaches the archive best (else this proves nothing)",
          v > 0.090, f"chain reached {v}, elite is 0.090")
    check("a winning streak teaches the deepen arm wins, not losses",
          a._deepen_wins > a._deepen_losses,
          f"{a._deepen_wins} wins / {a._deepen_losses} losses")

    c = Counter()
    for seed in range(1500):
        c[a.select_action(500, 1000, rng=random.Random(seed))["action"]] += 1
    deepen = c["deepen"] / 1500.0
    check("and the streak keeps being refined",
          deepen > 0.30, f"deepen {deepen:.3f} of decisions (was 0.013)")


def test_momentum_survives_a_diverged_candidate() -> None:
    """The gain denominator's floor must be outlier-proof.

    Flooring with the min-max range put back the exact sensitivity that
    percentile-rank `_quality` was introduced to remove: a closure that
    destabilises the solver returns an enormous error and is still recorded
    with a score. On the real archive the min-max spread is 0.237 against
    typical scores of 0.113, so the floor was ALWAYS active and halved every
    chain's momentum -- a 1.7% refinement earned 0.47 pseudo-counts where
    _gain_weight = 60 is calibrated for ~1.0.
    """
    a = SearchArchive()
    # Five lineages: the opening of a campaign, where one diverged closure is a
    # fifth of the archive. This is the case the IQR cannot survive.
    clean = [0.090, 0.095, 0.100, 0.105, 0.110]
    check("the robust scale reflects the bulk of the archive",
          0.001 < a._robust_scale(clean) < 0.05, f"{a._robust_scale(clean):.4f}")
    check("one diverged candidate barely moves it",
          a._robust_scale(clean + [5.0]) < 2 * a._robust_scale(clean),
          f"{a._robust_scale(clean):.4f} -> {a._robust_scale(clean + [5.0]):.4f}")
    check("nor does an astronomically diverged one",
          a._robust_scale(clean + [5.2e52]) < 0.05,
          f"{a._robust_scale(clean + [5.2e52]):.4g}")
    check("a young archive degrades to a usable scale, not a crash",
          a._robust_scale([0.09, 0.11]) > 0 and a._robust_scale([0.1]) == 0.0)
    check("all-tied lineages give no scale rather than a spurious one",
          a._robust_scale([0.1, 0.1, 0.1, 0.1]) == 0.0)

    # Behaviour, on the case the whole momentum channel exists for: lineage 1
    # is MOVING but TRAILS, lineage 10 is flat and already BETTER. The design
    # note says the moving chain "deserves another pull even while it trails a
    # flat chain that is already better", and momentum is the only thing that
    # can express that -- quality alone ranks it last.
    #
    # The two chains must not end on the same score, or the duplicate check
    # merges them and the fixture measures nothing. They must also differ by
    # more than a comparison of RATIOS can hide: an outlier suppresses both
    # chains' momentum equally, so a ratio between two deepen shares is
    # unchanged by it, and an earlier version of this check passed with the
    # fix reverted for exactly that reason.
    base = [_ch(1, "A", 0.1400), _ch(2, "A", 0.1200, 1), _ch(3, "A", 0.1000, 2),
            _ch(10, "B", 0.0992), _ch(11, "B", 0.0991, 10), _ch(12, "B", 0.0990, 11)]
    clean = _deepen_share(base)
    check("the moving chain earns a real share despite trailing",
          clean.get(1, 0) > 0.15, f"{clean.get(1, 0):.3f} of deepen")
    outlier = _deepen_share(base + [_ch(20, "D", 5.0)])
    check("and one diverged candidate does not erase its momentum",
          outlier.get(1, 0) > 0.30,
          f"{clean.get(1, 0):.3f} -> {outlier.get(1, 0):.3f} with a diverged "
          f"candidate (min-max floor gave 0.109)")


def main() -> int:
    test_classify_degrades_gracefully()
    test_update_tracks_elite_per_family()
    test_update_handles_missing_score()
    test_invalid_scores_do_not_become_elites()
    test_selection_prefers_promising_over_stale()
    test_selection_offers_new_family_when_archive_empty()
    test_selection_conditions_on_elite_history_entry()
    test_q_is_normalized_not_raw_score()
    test_exploration_constant_is_calibrated_for_normalized_q()
    test_budget_horizon_shifts_toward_exploitation()
    test_empty_strategy_cells_are_selectable()
    test_an_empty_cell_carries_no_elite_to_mutate_from()
    test_a_mechanism_that_never_scored_gets_no_strategy_cells()
    test_strategy_axis_does_not_starve_the_mechanism_axis()
    test_classify_family_does_not_confuse_source_with_rotation_curvature()
    test_saturation_tolerance_scales_with_the_metric()
    test_mixed_metric_directions_do_not_corrupt_the_ranking()
    test_replay_survives_a_malformed_iteration()
    test_saturation_detects_plateau()
    test_saturation_false_when_still_improving()
    test_failed_attempts_do_not_fake_score_saturation()
    test_max_direction_and_budget_exhaustion()
    test_replay_reconstructs_state_from_history()
    test_render_summary_is_bounded_by_niche_count_not_iteration_count()
    test_a_mined_out_family_stops_monopolising_the_search()
    test_a_still_improving_family_keeps_being_exploited()
    test_a_no_op_candidate_does_not_count_against_its_family()
    test_replay_skips_no_ops()
    test_exploration_floor_breaks_a_family_monopoly()
    test_exploration_floor_resets_when_a_new_family_appears()
    test_strategy_binning_is_coarse_and_deterministic()
    test_archive_niches_on_mechanism_and_strategy()
    test_strategy_scoreboard_reports_what_each_approach_returned()
    test_exploration_floor_counts_mechanisms_not_strategies()
    test_replay_reconstructs_the_strategy_dimension()
    test_a_fit_claim_must_be_supported_by_its_plan()
    test_keywords_cannot_judge_a_fit_claim_that_merely_reads_data()
    test_llm_decides_strategy_and_may_correct_either_way()
    test_replay_never_calls_the_model()
    test_archive_shows_where_the_score_is_being_lost()
    test_an_aggregate_comparator_does_not_fake_a_breakdown()
    test_missing_per_case_data_is_harmless()
    test_case_difficulty_respects_metric_direction()
    test_widen_is_not_mistaken_for_a_refinement()
    test_a_chains_history_is_not_capped_by_the_population()
    test_failed_attempts_count_against_their_chain()
    test_duplicate_models_do_not_multiply_their_odds()
    test_every_arm_carries_the_same_kind_of_evidence()
    test_a_lineage_is_never_deleted_by_the_population_cap()
    test_quality_survives_a_degenerate_or_outlier_archive()
    test_widen_can_never_open_a_new_family()
    test_a_batch_does_not_pick_the_same_lineage_twice()
    test_a_failed_candidate_is_a_loss_for_the_arm_that_chose_it()
    test_a_lineage_is_a_tree_not_a_sequence()
    test_select_niche_can_actually_hand_over_an_elite()
    test_a_cell_keeps_more_than_its_winner()
    test_lineages_are_reconstructed_from_parents()
    test_a_chain_gets_its_minimum_attempts()
    test_allocator_asks_the_allocation_question()
    test_allocation_follows_the_evidence()
    test_deepen_does_not_win_by_arithmetic()
    test_replay_relearns_the_arms()
    test_dedup_tolerance_clears_solver_reproducibility()
    test_a_stalled_chain_stops_being_bought()
    test_select_niche_quality_survives_a_diverged_outlier()
    test_the_endgame_pick_asks_for_an_experiment()
    test_the_tip_survives_a_lineage_spanning_two_cells()
    test_excluding_a_lineage_does_not_promote_its_twin()
    test_one_lucky_step_cannot_capture_the_whole_budget()
    test_a_scoreless_build_is_charged_once_and_still_bites()
    test_an_exhausted_batch_still_respects_the_new_family_reserve()
    test_a_refinement_is_judged_against_its_own_parent()
    test_momentum_survives_a_diverged_candidate()

    print(f"\n{'ALL PASS' if FAILURES == 0 else f'{FAILURES} FAILURE(S)'}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())

