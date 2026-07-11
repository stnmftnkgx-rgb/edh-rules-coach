from pathlib import Path
import unittest

from mtg_ai.coach import Coach, load_state
from mtg_ai.core import CardRef, LegalAction


class RecommendTests(unittest.TestCase):
    def test_recommendations_are_from_legal_actions(self):
        root = Path(__file__).resolve().parents[1]
        state = load_state(root / "data" / "sample_state.json")
        legal_texts = {action.text for action in state.legal_actions}
        recs = Coach().recommend(state, top_k=3)
        self.assertTrue(recs)
        self.assertTrue(all(rec.action.text in legal_texts for rec in recs))

    def test_recommendation_has_reason(self):
        root = Path(__file__).resolve().parents[1]
        state = load_state(root / "data" / "sample_state.json")
        rec = Coach().recommend(state, top_k=1)[0]
        self.assertTrue(rec.reasons)
        self.assertGreater(rec.confidence, 0)

    def test_low_confidence_state_returns_uncertain_no_recommendation(self):
        root = Path(__file__).resolve().parents[1]
        state = load_state(root / "data" / "sample_state.json")
        state.confidence = 0.18
        state.source = "tts_screenshot"
        state.notes = ["Only rough card regions were detected."]
        state.legal_actions = []

        recs = Coach().recommend(state, top_k=3)

        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].action.kind, "no_recommendation")
        self.assertIn("不确定", recs[0].action.text)
        self.assertTrue(recs[0].action.metadata["not_a_game_action"])
        self.assertTrue(recs[0].warnings)

    def test_target_scoring_prefers_opponent_commander_over_own_permanent(self):
        root = Path(__file__).resolve().parents[1]
        state = load_state(root / "data" / "sample_state.json")
        beast_within = next(card for card in state.active.hand if card.name == "Beast Within")
        actions = [
            LegalAction(
                kind="cast_spell",
                text="Cast Beast Within targeting Llanowar Elves",
                card=beast_within,
                target_player="You",
                target_card="Llanowar Elves",
                mana_cost=3,
            ),
            LegalAction(
                kind="cast_spell",
                text="Cast Beast Within targeting Captivating Vampire",
                card=beast_within,
                target_player="Opponent A",
                target_card="Captivating Vampire",
                mana_cost=3,
            ),
            LegalAction(
                kind="cast_spell",
                text="Cast Beast Within targeting Krenko, Mob Boss",
                card=beast_within,
                target_player="Opponent C",
                target_card="Krenko, Mob Boss",
                mana_cost=3,
            ),
        ]
        recs = Coach(policy=None).policy.recommend(state, actions, top_k=3)
        self.assertEqual(recs[0].action.text, "Cast Beast Within targeting Krenko, Mob Boss")
        self.assertEqual(recs[-1].action.text, "Cast Beast Within targeting Llanowar Elves")
        self.assertTrue(recs[-1].warnings)

    def test_counterspell_target_on_stack_is_not_flagged_as_missing_board_card(self):
        root = Path(__file__).resolve().parents[1]
        state = load_state(root / "data" / "sample_state.json")
        stack_card = CardRef(
            name="Craterhoof Behemoth",
            mana_value=8,
            types=["Creature"],
            colors=["G"],
            oracle_text="Creatures you control gain trample and get +X/+X until end of turn.",
        )
        counterspell = CardRef(
            name="Counterspell",
            mana_value=2,
            types=["Instant"],
            colors=["U"],
            oracle_text="Counter target spell.",
        )
        state.visible_stack = [stack_card]
        actions = [
            LegalAction(
                kind="cast_spell",
                text="Cast Counterspell targeting Craterhoof Behemoth",
                card=counterspell,
                target_card="Craterhoof Behemoth",
                mana_cost=2,
            )
        ]

        rec = Coach(policy=None).policy.recommend(state, actions, top_k=1)[0]

        self.assertTrue(any("堆叠" in reason for reason in rec.reasons))
        self.assertFalse(any("公开战场" in warning for warning in rec.warnings))


if __name__ == "__main__":
    unittest.main()
