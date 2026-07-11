from copy import deepcopy
from pathlib import Path
import unittest

from mtg_ai.coach import load_state
from mtg_ai.core import CardRef, Permanent
from mtg_ai.rules import ManualRulesEngine


class ManualRulesEngineTests(unittest.TestCase):
    def test_trusts_provided_legal_actions_by_default(self):
        root = Path(__file__).resolve().parents[1]
        state = load_state(root / "data" / "sample_state.json")
        actions = ManualRulesEngine().legal_actions(state)
        self.assertEqual([action.text for action in actions], [action.text for action in state.legal_actions])

    def test_generates_targeted_removal_when_actions_missing(self):
        root = Path(__file__).resolve().parents[1]
        state = load_state(root / "data" / "sample_state.json")
        state.legal_actions = []
        actions = ManualRulesEngine().legal_actions(state)
        removal_texts = [action.text for action in actions if action.card and action.card.name == "Beast Within"]
        self.assertIn("Cast Beast Within targeting Krenko, Mob Boss", removal_texts)
        self.assertTrue(any(action.target_player == "Opponent C" for action in actions))

    def test_extra_land_permanent_allows_second_land_candidate(self):
        root = Path(__file__).resolve().parents[1]
        state = load_state(root / "data" / "sample_state.json")
        state = deepcopy(state)
        state.legal_actions = []
        state.active.lands_played_this_turn = 1
        state.active.battlefield.append(Permanent(card=state.active.commander, controller="You"))
        actions = ManualRulesEngine().legal_actions(state)
        self.assertIn("Play Forest", {action.text for action in actions})

    def test_commander_text_does_not_grant_extra_land_from_command_zone(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.lands_played_this_turn = 1

        actions = ManualRulesEngine().legal_actions(state)

        self.assertNotIn("Play Forest", {action.text for action in actions})

    def test_land_drop_requires_empty_stack(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.visible_stack = [CardRef(name="Craterhoof Behemoth", mana_value=8, types=["Creature"])]

        actions = ManualRulesEngine().legal_actions(state)

        self.assertNotIn("Play Forest", {action.text for action in actions})

    def test_target_spell_is_not_generated_without_stack_target(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.visible_stack = []
        state.active.available_mana = 2
        state.active.hand = [
            CardRef(
                name="Counterspell",
                mana_value=2,
                types=["Instant"],
                colors=["U"],
                oracle_text="Counter target spell.",
            )
        ]

        actions = ManualRulesEngine().legal_actions(state)

        self.assertNotIn("Cast Counterspell", {action.text for action in actions})

    def test_target_spell_skips_uncounterable_stack_spell(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.visible_stack = [
            CardRef(
                name="Carnage Tyrant",
                mana_value=6,
                types=["Creature"],
                colors=["G"],
                oracle_text="This spell can't be countered.\nTrample, hexproof",
            )
        ]
        state.active.available_mana = 2
        state.active.hand = [
            CardRef(
                name="Counterspell",
                mana_value=2,
                types=["Instant"],
                colors=["U"],
                oracle_text="Counter target spell.",
            )
        ]

        actions = ManualRulesEngine().legal_actions(state)
        action_texts = {action.text for action in actions}

        self.assertNotIn("Cast Counterspell targeting Carnage Tyrant", action_texts)
        self.assertFalse(any(action.text.startswith("Cast Counterspell") for action in actions))

    def test_target_spell_keeps_counterable_stack_spell(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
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
        state.active.available_mana = 2
        state.active.hand = [
            CardRef(
                name="Counterspell",
                mana_value=2,
                types=["Instant"],
                colors=["U"],
                oracle_text="Counter target spell.",
            )
        ]

        actions = ManualRulesEngine().legal_actions(state)
        action_texts = {action.text for action in actions}

        self.assertNotIn("Cast Counterspell targeting Carnage Tyrant", action_texts)
        self.assertIn("Cast Counterspell targeting Craterhoof Behemoth", action_texts)

    def test_targeted_removal_is_not_generated_without_target(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.available_mana = 3
        state.active.hand = [
            CardRef(
                name="Murder",
                mana_value=3,
                types=["Instant"],
                colors=["B"],
                oracle_text="Destroy target creature.",
            )
        ]
        for opponent in state.opponents:
            opponent.battlefield = [
                Permanent(
                    card=CardRef(name="Sol Ring", mana_value=1, types=["Artifact"]),
                    controller=opponent.name,
                )
            ]

        actions = ManualRulesEngine().legal_actions(state)

        self.assertFalse(any(action.text.startswith("Cast Murder") for action in actions))

    def test_attacking_creature_target_is_not_inferred_without_combat_role(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.phase = "combat"
        state.active.available_mana = 1
        state.active.hand = [
            CardRef(
                name="Condemn",
                mana_value=1,
                types=["Instant"],
                colors=["W"],
                oracle_text="Put target attacking creature on the bottom of its owner's library.",
            )
        ]

        actions = ManualRulesEngine().legal_actions(state)

        self.assertFalse(any(action.text.startswith("Cast Condemn") for action in actions))

    def test_blocking_creature_target_is_not_inferred_without_combat_role(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.phase = "combat"
        state.active.available_mana = 2
        state.active.hand = [
            CardRef(
                name="Smite the Monstrous Blocker",
                mana_value=2,
                types=["Instant"],
                colors=["W"],
                oracle_text="Destroy target blocking creature.",
            )
        ]

        actions = ManualRulesEngine().legal_actions(state)

        self.assertFalse(any(action.text.startswith("Cast Smite the Monstrous Blocker") for action in actions))

    def test_flashback_text_does_not_grant_instant_timing(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.phase = "combat"
        state.active.available_mana = 4
        state.active.hand = [
            CardRef(
                name="Deep Analysis",
                mana_value=4,
                types=["Sorcery"],
                colors=["U"],
                oracle_text="Target player draws two cards.\nFlashback {1}{U}",
            )
        ]

        actions = ManualRulesEngine().legal_actions(state)

        self.assertFalse(any(action.text.startswith("Cast Deep Analysis") for action in actions))

    def test_flash_keyword_grants_instant_timing(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.phase = "combat"
        state.active.available_mana = 2
        state.active.hand = [
            CardRef(
                name="Ambush Viper",
                mana_value=2,
                types=["Creature"],
                colors=["G"],
                oracle_text="Flash\nDeathtouch",
            )
        ]

        actions = ManualRulesEngine().legal_actions(state)

        self.assertIn("Cast Ambush Viper", {action.text for action in actions})

    def test_becomes_target_text_does_not_require_cast_target(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.phase = "precombat_main"
        state.visible_stack = []
        state.active.available_mana = 2
        state.active.hand = [
            CardRef(
                name="Heroic Bear",
                mana_value=2,
                types=["Creature"],
                colors=["G"],
                oracle_text="Whenever Heroic Bear becomes the target of a spell you control, draw a card.",
            )
        ]

        actions = ManualRulesEngine().legal_actions(state)
        action_texts = {action.text for action in actions}

        self.assertIn("Cast Heroic Bear", action_texts)
        self.assertFalse(any(text.startswith("Cast Heroic Bear targeting") for text in action_texts))

    def test_attack_is_not_generated_in_main_phase(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.phase = "precombat_main"

        actions = ManualRulesEngine().legal_actions(state)

        self.assertFalse(any(action.kind == "attack" for action in actions))

    def test_attack_is_generated_in_declare_attackers_phase(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.phase = "declare_attackers"

        actions = ManualRulesEngine().legal_actions(state)

        self.assertIn("Attack Opponent C with Llanowar Elves", {action.text for action in actions})

    def test_defender_creature_is_not_generated_as_attacker(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.phase = "declare_attackers"
        state.active.battlefield.append(
            Permanent(
                card=CardRef(
                    name="Wall of Omens",
                    mana_value=2,
                    types=["Creature"],
                    oracle_text="Defender\nWhen Wall of Omens enters, draw a card.",
                ),
                controller="You",
                power=0,
                toughness=4,
            )
        )

        actions = ManualRulesEngine().legal_actions(state)

        self.assertFalse(
            any("Wall of Omens" in action.metadata.get("attackers", []) for action in actions)
        )

    def test_cannot_attack_creature_is_not_generated_as_attacker(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.phase = "declare_attackers"
        state.active.battlefield.append(
            Permanent(
                card=CardRef(
                    name="Pacified Beast",
                    mana_value=3,
                    types=["Creature"],
                    oracle_text="Pacified Beast can't attack.",
                ),
                controller="You",
                power=4,
                toughness=4,
            )
        )

        actions = ManualRulesEngine().legal_actions(state)

        self.assertFalse(
            any("Pacified Beast" in action.metadata.get("attackers", []) for action in actions)
        )

    def test_defender_can_attack_when_public_effect_allows_it(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.phase = "declare_attackers"
        state.active.battlefield = [
            Permanent(
                card=CardRef(
                    name="Wall of Blossoms",
                    mana_value=2,
                    types=["Creature"],
                    oracle_text="Defender (This creature can't attack.)\nWhen Wall of Blossoms enters, draw a card.",
                ),
                controller="You",
                power=0,
                toughness=4,
            ),
            Permanent(
                card=CardRef(
                    name="Arcades Stand-In",
                    mana_value=4,
                    types=["Creature"],
                    oracle_text=(
                        "Creatures you control with defender can attack as though they didn't have defender."
                    ),
                ),
                controller="You",
                power=3,
                toughness=5,
            ),
        ]

        actions = ManualRulesEngine().legal_actions(state)

        self.assertTrue(
            any("Wall of Blossoms" in action.metadata.get("attackers", []) for action in actions)
        )

    def test_summoning_sick_creature_cannot_attack_or_tap_for_mana(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.phase = "declare_attackers"
        state.active.battlefield[0].summoning_sick = True

        actions = ManualRulesEngine().legal_actions(state)
        action_texts = {action.text for action in actions}

        self.assertNotIn("Attack Opponent C with Llanowar Elves", action_texts)
        self.assertNotIn("Activate Llanowar Elves for mana", action_texts)

    def test_haste_creature_ignores_summoning_sickness_for_attack(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.phase = "declare_attackers"
        state.active.battlefield[0] = Permanent(
            card=CardRef(
                name="Charging Monstrosaur",
                mana_value=5,
                types=["Creature"],
                colors=["R"],
                oracle_text="Trample, haste",
            ),
            controller="You",
            summoning_sick=True,
            power=5,
            toughness=5,
        )

        actions = ManualRulesEngine().legal_actions(state)

        self.assertIn("Attack Opponent C with Charging Monstrosaur", {action.text for action in actions})

    def test_tap_colon_text_generates_activation(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.battlefield.append(
            Permanent(
                card=CardRef(
                    name="Manual Mana Rock",
                    mana_value=2,
                    types=["Artifact"],
                    oracle_text="Tap: Add G.",
                ),
                controller="You",
            )
        )

        actions = ManualRulesEngine().legal_actions(state)

        self.assertIn("Activate Manual Mana Rock for mana", {action.text for action in actions})

    def test_becomes_target_text_does_not_require_activation_target(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.battlefield.append(
            Permanent(
                card=CardRef(
                    name="Protective Idol",
                    mana_value=2,
                    types=["Artifact"],
                    oracle_text=(
                        "Tap: Until end of turn, whenever Protective Idol becomes the target "
                        "of a spell, draw a card."
                    ),
                ),
                controller="You",
            )
        )

        actions = ManualRulesEngine().legal_actions(state)
        action_texts = {action.text for action in actions}

        self.assertIn("Activate Protective Idol", action_texts)
        self.assertFalse(any(text.startswith("Activate Protective Idol targeting") for text in action_texts))

    def test_sorcery_speed_activation_is_not_generated_in_combat(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.phase = "combat"
        state.active.battlefield.append(
            Permanent(
                card=CardRef(
                    name="Slow Tome",
                    mana_value=2,
                    types=["Artifact"],
                    oracle_text="Tap: Draw a card. Activate only as a sorcery.",
                ),
                controller="You",
            )
        )

        actions = ManualRulesEngine().legal_actions(state)

        self.assertNotIn("Activate Slow Tome", {action.text for action in actions})

    def test_sorcery_speed_activation_requires_empty_stack(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.phase = "precombat_main"
        state.visible_stack = [CardRef(name="Craterhoof Behemoth", mana_value=8, types=["Creature"])]
        state.active.battlefield.append(
            Permanent(
                card=CardRef(
                    name="Slow Tome",
                    mana_value=2,
                    types=["Artifact"],
                    oracle_text="Tap: Draw a card. Activate only as a sorcery.",
                ),
                controller="You",
            )
        )

        actions = ManualRulesEngine().legal_actions(state)

        self.assertNotIn("Activate Slow Tome", {action.text for action in actions})

    def test_sorcery_speed_activation_is_generated_in_main_phase_with_empty_stack(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.phase = "precombat_main"
        state.visible_stack = []
        state.active.battlefield.append(
            Permanent(
                card=CardRef(
                    name="Slow Tome",
                    mana_value=2,
                    types=["Artifact"],
                    oracle_text="Tap: Draw a card. Activate only as a sorcery.",
                ),
                controller="You",
            )
        )

        actions = ManualRulesEngine().legal_actions(state)

        self.assertIn("Activate Slow Tome", {action.text for action in actions})

    def test_enters_tapped_text_is_not_tap_ability(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.battlefield.append(
            Permanent(
                card=CardRef(
                    name="Sleepy Statue",
                    mana_value=2,
                    types=["Artifact"],
                    oracle_text="Sleepy Statue enters the battlefield tapped.",
                ),
                controller="You",
            )
        )

        actions = ManualRulesEngine().legal_actions(state)

        self.assertNotIn("Activate Sleepy Statue", {action.text for action in actions})

    def test_tap_target_text_is_not_self_tap_ability(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.battlefield.append(
            Permanent(
                card=CardRef(
                    name="Frost Alarm",
                    mana_value=3,
                    types=["Enchantment"],
                    oracle_text="Whenever Frost Alarm enters, tap target creature an opponent controls.",
                ),
                controller="You",
            )
        )

        actions = ManualRulesEngine().legal_actions(state)

        self.assertFalse(any(action.text.startswith("Activate Frost Alarm") for action in actions))

    def test_targeted_tap_ability_is_not_generated_without_target(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.battlefield.append(
            Permanent(
                card=CardRef(
                    name="Goblin Welder Stand-In",
                    mana_value=1,
                    types=["Artifact"],
                    oracle_text="Tap: Destroy target artifact.",
                ),
                controller="You",
            )
        )

        actions = ManualRulesEngine().legal_actions(state)

        self.assertFalse(any(action.text.startswith("Activate Goblin Welder Stand-In") for action in actions))

    def test_targeted_tap_ability_is_generated_with_target(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.players[1].battlefield.append(
            Permanent(
                card=CardRef(name="Sol Ring", mana_value=1, types=["Artifact"]),
                controller="Opponent A",
            )
        )
        state.active.battlefield.append(
            Permanent(
                card=CardRef(
                    name="Goblin Welder Stand-In",
                    mana_value=1,
                    types=["Artifact"],
                    oracle_text="Tap: Destroy target artifact.",
                ),
                controller="You",
            )
        )

        actions = ManualRulesEngine().legal_actions(state)

        self.assertIn(
            "Activate Goblin Welder Stand-In targeting Sol Ring",
            {action.text for action in actions},
        )

    def test_generates_commander_cast_from_command_zone_with_tax(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.available_mana = 8
        state.active.commander_casts = 1

        actions = ManualRulesEngine().legal_actions(state)
        commander_actions = [
            action
            for action in actions
            if action.text == "Cast Aesi, Tyrant of Gyre Strait from command zone"
        ]

        self.assertEqual(len(commander_actions), 1)
        self.assertEqual(commander_actions[0].mana_cost, 8)
        self.assertEqual(commander_actions[0].metadata["commander_tax"], 2)

    def test_does_not_generate_commander_cast_when_visible_elsewhere_or_unaffordable(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.available_mana = 7
        state.active.commander_casts = 1

        actions = ManualRulesEngine().legal_actions(state)
        self.assertNotIn(
            "Cast Aesi, Tyrant of Gyre Strait from command zone",
            {action.text for action in actions},
        )

        state.active.available_mana = 8
        state.active.battlefield.append(Permanent(card=state.active.commander, controller="You"))
        actions = ManualRulesEngine().legal_actions(state)
        self.assertNotIn(
            "Cast Aesi, Tyrant of Gyre Strait from command zone",
            {action.text for action in actions},
        )

    def test_artifact_or_enchantment_removal_does_not_target_creatures(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.available_mana = 1
        state.active.hand = [
            CardRef(
                name="Nature's Claim",
                mana_value=1,
                types=["Instant"],
                colors=["G"],
                oracle_text="Destroy target artifact or enchantment. Its controller gains 4 life.",
            )
        ]
        state.players[1].battlefield.extend(
            [
                Permanent(
                    card=CardRef(name="Sol Ring", mana_value=1, types=["Artifact"]),
                    controller="Opponent A",
                ),
                Permanent(
                    card=CardRef(name="Phyrexian Arena", mana_value=3, types=["Enchantment"]),
                    controller="Opponent A",
                ),
            ]
        )

        actions = ManualRulesEngine().legal_actions(state)
        target_cards = {
            action.target_card
            for action in actions
            if action.card and action.card.name == "Nature's Claim"
        }

        self.assertIn("Sol Ring", target_cards)
        self.assertIn("Phyrexian Arena", target_cards)
        self.assertNotIn("Captivating Vampire", target_cards)
        self.assertNotIn("Krenko, Mob Boss", target_cards)

    def test_noncreature_permanent_removal_does_not_target_creatures(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.available_mana = 3
        state.active.hand = [
            CardRef(
                name="Break the Relic Line",
                mana_value=3,
                types=["Instant"],
                colors=["B"],
                oracle_text="Destroy target noncreature permanent.",
            )
        ]
        state.players[1].battlefield.extend(
            [
                Permanent(
                    card=CardRef(name="Sol Ring", mana_value=1, types=["Artifact"]),
                    controller="Opponent A",
                ),
                Permanent(
                    card=CardRef(name="Phyrexian Arena", mana_value=3, types=["Enchantment"]),
                    controller="Opponent A",
                ),
            ]
        )
        state.players[2].battlefield.append(
            Permanent(
                card=CardRef(name="Jace Beleren", mana_value=3, types=["Planeswalker"]),
                controller="Opponent B",
            )
        )

        actions = ManualRulesEngine().legal_actions(state)
        target_cards = {
            action.target_card
            for action in actions
            if action.card and action.card.name == "Break the Relic Line"
        }

        self.assertIn("Sol Ring", target_cards)
        self.assertIn("Phyrexian Arena", target_cards)
        self.assertIn("Jace Beleren", target_cards)
        self.assertNotIn("Captivating Vampire", target_cards)
        self.assertNotIn("Krenko, Mob Boss", target_cards)

    def test_opponent_hexproof_creature_is_not_targeted_by_removal(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.available_mana = 3
        state.active.hand = [
            CardRef(
                name="Murder",
                mana_value=3,
                types=["Instant"],
                colors=["B"],
                oracle_text="Destroy target creature.",
            )
        ]
        state.players[1].battlefield.append(
            Permanent(
                card=CardRef(
                    name="Invisible Stalker",
                    mana_value=2,
                    types=["Creature"],
                    colors=["U"],
                    oracle_text="Hexproof\nThis creature can't be blocked.",
                ),
                controller="Opponent A",
                power=1,
                toughness=1,
            )
        )

        actions = ManualRulesEngine().legal_actions(state)
        target_cards = {
            action.target_card
            for action in actions
            if action.card and action.card.name == "Murder"
        }

        self.assertIn("Krenko, Mob Boss", target_cards)
        self.assertNotIn("Invisible Stalker", target_cards)

    def test_opponent_protection_from_source_color_is_not_targeted(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.available_mana = 3
        state.active.hand = [
            CardRef(
                name="Murder",
                mana_value=3,
                types=["Instant"],
                colors=["B"],
                oracle_text="Destroy target creature.",
            )
        ]
        state.players[1].battlefield.append(
            Permanent(
                card=CardRef(
                    name="White Knight",
                    mana_value=2,
                    types=["Creature"],
                    colors=["W"],
                    oracle_text="First strike\nProtection from black",
                ),
                controller="Opponent A",
                power=2,
                toughness=2,
            )
        )

        actions = ManualRulesEngine().legal_actions(state)
        target_cards = {
            action.target_card
            for action in actions
            if action.card and action.card.name == "Murder"
        }

        self.assertIn("Krenko, Mob Boss", target_cards)
        self.assertNotIn("White Knight", target_cards)

    def test_any_target_includes_players_and_damageable_permanents(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.available_mana = 1
        state.active.hand = [
            CardRef(
                name="Lightning Bolt",
                mana_value=1,
                types=["Instant"],
                colors=["R"],
                oracle_text="Lightning Bolt deals 3 damage to any target.",
            )
        ]
        state.players[1].battlefield.append(
            Permanent(
                card=CardRef(name="Sol Ring", mana_value=1, types=["Artifact"]),
                controller="Opponent A",
            )
        )
        state.players[2].battlefield.append(
            Permanent(
                card=CardRef(name="Jace Beleren", mana_value=3, types=["Planeswalker"]),
                controller="Opponent B",
            )
        )

        actions = ManualRulesEngine().legal_actions(state)
        bolt_targets = {
            action.target_card or action.target_player
            for action in actions
            if action.card and action.card.name == "Lightning Bolt"
        }

        self.assertIn("Opponent A", bolt_targets)
        self.assertIn("Krenko, Mob Boss", bolt_targets)
        self.assertIn("Jace Beleren", bolt_targets)
        self.assertNotIn("Sol Ring", bolt_targets)

    def test_you_control_target_filters_to_own_matching_type(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.available_mana = 1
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
        state.active.battlefield.append(
            Permanent(
                card=CardRef(name="Sol Ring", mana_value=1, types=["Artifact"]),
                controller="You",
            )
        )

        actions = ManualRulesEngine().legal_actions(state)
        veil_targets = {
            action.target_card
            for action in actions
            if action.card and action.card.name == "Snakeskin Veil"
        }

        self.assertEqual(veil_targets, {"Llanowar Elves"})

    def test_you_control_target_allows_own_hexproof_but_skips_shroud(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.available_mana = 1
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
                power=1,
                toughness=1,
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
                power=2,
                toughness=2,
            ),
        ]

        actions = ManualRulesEngine().legal_actions(state)
        veil_targets = {
            action.target_card
            for action in actions
            if action.card and action.card.name == "Snakeskin Veil"
        }

        self.assertEqual(veil_targets, {"Slippery Bogle"})

    def test_you_control_target_skips_protection_from_source_color(self):
        root = Path(__file__).resolve().parents[1]
        state = deepcopy(load_state(root / "data" / "sample_state.json"))
        state.legal_actions = []
        state.active.available_mana = 1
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
        state.active.battlefield.append(
            Permanent(
                card=CardRef(
                    name="Protection Bear",
                    mana_value=2,
                    types=["Creature"],
                    colors=["W"],
                    oracle_text="Protection from green",
                ),
                controller="You",
                power=2,
                toughness=2,
            )
        )

        actions = ManualRulesEngine().legal_actions(state)
        veil_targets = {
            action.target_card
            for action in actions
            if action.card and action.card.name == "Snakeskin Veil"
        }

        self.assertEqual(veil_targets, {"Llanowar Elves"})


if __name__ == "__main__":
    unittest.main()
