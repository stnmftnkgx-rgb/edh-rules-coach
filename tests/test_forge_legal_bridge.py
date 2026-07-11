import unittest
from pathlib import Path

from mtg_ai.coach import load_state
from mtg_ai.core import CardRef, Permanent
from mtg_ai.forge_legal_bridge import (
    forge_probe_payload_to_actions,
    state_to_forge_scenario_tsv,
)


class ForgeLegalBridgeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1]

    def test_state_to_scenario_tsv_includes_public_zones(self):
        state = load_state(self.root / "data" / "forge_probe_state.json")
        tsv = state_to_forge_scenario_tsv(state)
        self.assertIn("FORMAT\tconstructed", tsv)
        self.assertIn("ACTIVE\tYou", tsv)
        self.assertIn("HAND\tYou\tShock", tsv)
        self.assertIn("BATTLEFIELD\tOpponent\tRuneclaw Bear\tfalse", tsv)
        self.assertIn("BATTLEFIELD\tYou\tMountain\tfalse", tsv)

    def test_state_to_scenario_tsv_includes_commanders(self):
        state = load_state(self.root / "data" / "sample_state.json")
        tsv = state_to_forge_scenario_tsv(state)
        self.assertIn("FORMAT\tcommander", tsv)
        self.assertIn("COMMANDER\tYou\tAesi, Tyrant of Gyre Strait", tsv)
        self.assertIn("COMMANDER\tOpponent C\tKrenko, Mob Boss", tsv)

    def test_payload_to_actions_maps_target_card_owner(self):
        state = load_state(self.root / "data" / "forge_probe_state.json")
        payload = {
            "engine": "forge",
            "actions": [
                {
                    "text": "Shock deals 2 damage to any target.",
                    "host": "Shock",
                    "target_card": "Runeclaw Bear",
                    "target_player": "",
                    "is_land": False,
                    "is_spell": True,
                    "chosen": True,
                }
            ],
        }
        actions = forge_probe_payload_to_actions(payload, state)
        self.assertEqual(actions[0].text, "Cast Shock targeting Runeclaw Bear")
        self.assertEqual(actions[0].target_player, "Opponent")
        self.assertEqual(actions[0].metadata["source"], "forge_probe")

    def test_payload_to_actions_expands_forge_target_options(self):
        state = load_state(self.root / "data" / "sample_state.json")
        payload = {
            "engine": "forge",
            "actions": [
                {
                    "text": "Destroy target permanent. Its controller creates a 3/3 green Beast creature token.",
                    "host": "Beast Within",
                    "target_card": "",
                    "target_player": "",
                    "target_options": [
                        {"type": "card", "name": "Krenko, Mob Boss", "controller": "Opponent C"},
                        {"type": "card", "name": "Captivating Vampire", "controller": "Opponent A"},
                    ],
                    "is_land": False,
                    "is_spell": True,
                    "chosen": False,
                }
            ],
        }
        actions = forge_probe_payload_to_actions(payload, state)
        self.assertEqual(actions[0].text, "Cast Beast Within targeting Krenko, Mob Boss")
        self.assertEqual(actions[0].target_player, "Opponent C")
        self.assertEqual(actions[0].metadata["targeting"], "forge_target_restrictions")
        self.assertEqual(actions[0].metadata["target_option_count"], 2)

    def test_payload_to_actions_keeps_forge_selected_target_first(self):
        state = load_state(self.root / "data" / "forge_probe_state.json")
        payload = {
            "engine": "forge",
            "actions": [
                {
                    "text": "Shock deals 2 damage to any target.",
                    "host": "Shock",
                    "target_card": "Runeclaw Bear",
                    "target_player": "",
                    "target_options": [
                        {"type": "player", "name": "Opponent", "controller": "Opponent"},
                        {"type": "card", "name": "Runeclaw Bear", "controller": "Opponent"},
                    ],
                    "is_land": False,
                    "is_spell": True,
                    "chosen": True,
                }
            ],
        }
        actions = forge_probe_payload_to_actions(payload, state)
        self.assertEqual(actions[0].text, "Cast Shock targeting Runeclaw Bear")
        self.assertTrue(actions[0].metadata["target_chosen_by_forge_ai"])
        self.assertEqual(actions[1].text, "Cast Shock targeting Opponent")

    def test_payload_to_actions_filters_virtual_mana_source_targets(self):
        state = load_state(self.root / "data" / "sample_state.json")
        payload = {
            "engine": "forge",
            "actions": [
                {
                    "text": "Destroy target permanent. Its controller creates a 3/3 green Beast creature token.",
                    "host": "Beast Within",
                    "target_card": "",
                    "target_player": "",
                    "target_options": [
                        {"type": "card", "name": "City of Brass", "controller": "You"},
                        {"type": "card", "name": "Krenko, Mob Boss", "controller": "Opponent C"},
                    ],
                    "is_land": False,
                    "is_spell": True,
                    "chosen": False,
                }
            ],
        }
        actions = forge_probe_payload_to_actions(payload, state)
        self.assertEqual([action.text for action in actions], ["Cast Beast Within targeting Krenko, Mob Boss"])
        self.assertEqual(actions[0].metadata["target_option_count"], 1)

    def test_payload_to_actions_infers_targets_after_forge_playability(self):
        state = load_state(self.root / "data" / "sample_state.json")
        payload = {
            "engine": "forge",
            "actions": [
                {
                    "text": "Destroy target permanent. Its controller creates a 3/3 green Beast creature token.",
                    "host": "Beast Within",
                    "target_card": "",
                    "target_player": "",
                    "is_land": False,
                    "is_spell": True,
                    "chosen": False,
                }
            ],
        }
        actions = forge_probe_payload_to_actions(payload, state)
        self.assertEqual(actions[0].text, "Cast Beast Within targeting Krenko, Mob Boss")
        self.assertEqual(actions[0].target_player, "Opponent C")
        self.assertEqual(actions[0].target_card, "Krenko, Mob Boss")
        self.assertEqual(actions[0].metadata["targeting"], "inferred_after_forge_playability")

    def test_payload_inference_skips_uncounterable_stack_spell(self):
        state = load_state(self.root / "data" / "sample_state.json")
        state.visible_stack = [
            CardRef(
                name="Carnage Tyrant",
                mana_value=6,
                types=["Creature"],
                colors=["G"],
                oracle_text="This spell can't be countered.\nTrample, hexproof",
            )
        ]
        state.active.hand = [
            CardRef(
                name="Counterspell",
                mana_value=2,
                types=["Instant"],
                colors=["U"],
                oracle_text="Counter target spell.",
            )
        ]
        payload = {
            "engine": "forge",
            "actions": [
                {
                    "text": "Counter target spell.",
                    "host": "Counterspell",
                    "target_card": "",
                    "target_player": "",
                    "is_land": False,
                    "is_spell": True,
                    "chosen": False,
                }
            ],
        }

        actions = forge_probe_payload_to_actions(payload, state)

        self.assertEqual([action.text for action in actions], ["Pass the turn"])

    def test_payload_inference_keeps_counterable_stack_spell(self):
        state = load_state(self.root / "data" / "sample_state.json")
        state.visible_stack = [
            CardRef(
                name="Carnage Tyrant",
                mana_value=6,
                types=["Creature"],
                colors=["G"],
                oracle_text="This spell can't be countered.\nTrample, hexproof",
            ),
            CardRef(
                name="Craterhoof Behemoth",
                mana_value=8,
                types=["Creature"],
                colors=["G"],
                oracle_text="Haste\nWhen this creature enters, creatures you control get +X/+X.",
            ),
        ]
        state.active.hand = [
            CardRef(
                name="Counterspell",
                mana_value=2,
                types=["Instant"],
                colors=["U"],
                oracle_text="Counter target spell.",
            )
        ]
        payload = {
            "engine": "forge",
            "actions": [
                {
                    "text": "Counter target spell.",
                    "host": "Counterspell",
                    "target_card": "",
                    "target_player": "",
                    "is_land": False,
                    "is_spell": True,
                    "chosen": False,
                }
            ],
        }

        actions = forge_probe_payload_to_actions(payload, state)
        action_texts = [action.text for action in actions]

        self.assertEqual(action_texts, ["Cast Counterspell targeting Craterhoof Behemoth"])
        self.assertEqual(actions[0].metadata["targeting"], "inferred_after_forge_playability")

    def test_payload_inference_respects_noncreature_permanent_target(self):
        state = load_state(self.root / "data" / "sample_state.json")
        state.active.hand = [
            CardRef(
                name="Break the Machine",
                mana_value=2,
                types=["Instant"],
                colors=["W"],
                oracle_text="Destroy target noncreature permanent.",
            )
        ]
        state.players[1].battlefield = [
            Permanent(
                card=CardRef(
                    name="Sol Ring",
                    mana_value=1,
                    types=["Artifact"],
                    colors=[],
                    oracle_text="{T}: Add {C}{C}.",
                ),
                controller="Opponent A",
            ),
            Permanent(
                card=CardRef(
                    name="Captivating Vampire",
                    mana_value=3,
                    types=["Creature"],
                    colors=["B"],
                    oracle_text="Other Vampire creatures you control get +1/+1.",
                ),
                controller="Opponent A",
            ),
        ]
        state.players[2].battlefield = []
        state.players[3].battlefield = []
        payload = {
            "engine": "forge",
            "actions": [
                {
                    "text": "Destroy target noncreature permanent.",
                    "host": "Break the Machine",
                    "target_card": "",
                    "target_player": "",
                    "is_land": False,
                    "is_spell": True,
                    "chosen": False,
                }
            ],
        }

        actions = forge_probe_payload_to_actions(payload, state)
        action_texts = [action.text for action in actions]

        self.assertEqual(action_texts, ["Cast Break the Machine targeting Sol Ring"])

    def test_payload_inference_skips_opponent_hexproof_target(self):
        state = load_state(self.root / "data" / "sample_state.json")
        state.active.hand = [
            CardRef(
                name="Beast Within",
                mana_value=3,
                types=["Instant"],
                colors=["G"],
                oracle_text="Destroy target permanent. Its controller creates a 3/3 green Beast creature token.",
            )
        ]
        state.players[1].battlefield = [
            Permanent(
                card=CardRef(
                    name="Invisible Stalker",
                    mana_value=2,
                    types=["Creature"],
                    colors=["U"],
                    oracle_text="Hexproof\nThis creature can't be blocked.",
                ),
                controller="Opponent A",
            ),
            Permanent(
                card=CardRef(
                    name="Sol Ring",
                    mana_value=1,
                    types=["Artifact"],
                    colors=[],
                    oracle_text="{T}: Add {C}{C}.",
                ),
                controller="Opponent A",
            ),
        ]
        state.players[2].battlefield = []
        state.players[3].battlefield = []
        payload = {
            "engine": "forge",
            "actions": [
                {
                    "text": "Destroy target permanent. Its controller creates a 3/3 green Beast creature token.",
                    "host": "Beast Within",
                    "target_card": "",
                    "target_player": "",
                    "is_land": False,
                    "is_spell": True,
                    "chosen": False,
                }
            ],
        }

        actions = forge_probe_payload_to_actions(payload, state)
        action_texts = [action.text for action in actions]

        self.assertEqual(action_texts, ["Cast Beast Within targeting Sol Ring"])

    def test_payload_inference_skips_protection_from_source_color(self):
        state = load_state(self.root / "data" / "sample_state.json")
        state.active.hand = [
            CardRef(
                name="Beast Within",
                mana_value=3,
                types=["Instant"],
                colors=["G"],
                oracle_text="Destroy target permanent. Its controller creates a 3/3 green Beast creature token.",
            )
        ]
        state.players[1].battlefield = [
            Permanent(
                card=CardRef(
                    name="Protection Bear",
                    mana_value=2,
                    types=["Creature"],
                    colors=["W"],
                    oracle_text="Protection from green",
                ),
                controller="Opponent A",
            ),
            Permanent(
                card=CardRef(
                    name="Sol Ring",
                    mana_value=1,
                    types=["Artifact"],
                    colors=[],
                    oracle_text="{T}: Add {C}{C}.",
                ),
                controller="Opponent A",
            ),
        ]
        state.players[2].battlefield = []
        state.players[3].battlefield = []
        payload = {
            "engine": "forge",
            "actions": [
                {
                    "text": "Destroy target permanent. Its controller creates a 3/3 green Beast creature token.",
                    "host": "Beast Within",
                    "target_card": "",
                    "target_player": "",
                    "is_land": False,
                    "is_spell": True,
                    "chosen": False,
                }
            ],
        }

        actions = forge_probe_payload_to_actions(payload, state)
        action_texts = [action.text for action in actions]

        self.assertEqual(action_texts, ["Cast Beast Within targeting Sol Ring"])

    def test_payload_inference_allows_own_hexproof_but_skips_shroud(self):
        state = load_state(self.root / "data" / "sample_state.json")
        state.active.hand = [
            CardRef(
                name="Snakeskin Veil",
                mana_value=1,
                types=["Instant"],
                colors=["G"],
                oracle_text=(
                    "Put a +1/+1 counter on target creature you control. "
                    "It gains hexproof until end of turn."
                ),
            )
        ]
        state.active.battlefield = [
            Permanent(
                card=CardRef(
                    name="Slippery Bogle",
                    mana_value=1,
                    types=["Creature"],
                    colors=["G", "U"],
                    oracle_text="Hexproof",
                ),
                controller="You",
            ),
            Permanent(
                card=CardRef(
                    name="Shrouded Bear",
                    mana_value=2,
                    types=["Creature"],
                    colors=["G"],
                    oracle_text="Shroud",
                ),
                controller="You",
            ),
        ]
        payload = {
            "engine": "forge",
            "actions": [
                {
                    "text": "Put a +1/+1 counter on target creature you control.",
                    "host": "Snakeskin Veil",
                    "target_card": "",
                    "target_player": "",
                    "is_land": False,
                    "is_spell": True,
                    "chosen": False,
                }
            ],
        }

        actions = forge_probe_payload_to_actions(payload, state)
        action_texts = [action.text for action in actions]

        self.assertEqual(action_texts, ["Cast Snakeskin Veil targeting Slippery Bogle"])

    def test_payload_inference_skips_own_protection_from_source_color(self):
        state = load_state(self.root / "data" / "sample_state.json")
        state.active.hand = [
            CardRef(
                name="Snakeskin Veil",
                mana_value=1,
                types=["Instant"],
                colors=["G"],
                oracle_text=(
                    "Put a +1/+1 counter on target creature you control. "
                    "It gains hexproof until end of turn."
                ),
            )
        ]
        state.active.battlefield = [
            Permanent(
                card=CardRef(
                    name="Llanowar Elves",
                    mana_value=1,
                    types=["Creature"],
                    colors=["G"],
                    oracle_text="Tap: Add G.",
                ),
                controller="You",
            ),
            Permanent(
                card=CardRef(
                    name="Protection Bear",
                    mana_value=2,
                    types=["Creature"],
                    colors=["W"],
                    oracle_text="Protection from green",
                ),
                controller="You",
            ),
        ]
        payload = {
            "engine": "forge",
            "actions": [
                {
                    "text": "Put a +1/+1 counter on target creature you control.",
                    "host": "Snakeskin Veil",
                    "target_card": "",
                    "target_player": "",
                    "is_land": False,
                    "is_spell": True,
                    "chosen": False,
                }
            ],
        }

        actions = forge_probe_payload_to_actions(payload, state)
        action_texts = [action.text for action in actions]

        self.assertEqual(action_texts, ["Cast Snakeskin Veil targeting Llanowar Elves"])

    def test_payload_inference_skips_attacking_target_without_combat_role(self):
        state = load_state(self.root / "data" / "sample_state.json")
        state.active.hand = [
            CardRef(
                name="Condemn",
                mana_value=1,
                types=["Instant"],
                colors=["W"],
                oracle_text="Put target attacking creature on the bottom of its owner's library.",
            )
        ]
        payload = {
            "engine": "forge",
            "actions": [
                {
                    "text": "Put target attacking creature on the bottom of its owner's library.",
                    "host": "Condemn",
                    "target_card": "",
                    "target_player": "",
                    "is_land": False,
                    "is_spell": True,
                    "chosen": False,
                }
            ],
        }

        actions = forge_probe_payload_to_actions(payload, state)

        self.assertEqual([action.text for action in actions], ["Pass the turn"])


if __name__ == "__main__":
    unittest.main()
