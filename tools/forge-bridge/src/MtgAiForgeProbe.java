import com.google.common.collect.Lists;
import forge.StaticData;
import forge.ai.LobbyPlayerAi;
import forge.ai.simulation.SpellAbilityPicker;
import forge.deck.Deck;
import forge.game.Game;
import forge.game.GameEntity;
import forge.game.GameRules;
import forge.game.GameStage;
import forge.game.GameType;
import forge.game.Match;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.player.RegisteredPlayer;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.TargetChoices;
import forge.game.spellability.TargetRestrictions;
import forge.game.zone.ZoneType;
import forge.gui.GuiBase;
import forge.gui.interfaces.IGuiBase;
import forge.item.IPaperCard;
import forge.localinstance.properties.ForgePreferences.FPref;
import forge.model.FModel;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.lang.reflect.Proxy;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public final class MtgAiForgeProbe {
    private static boolean initialized = false;

    public static void main(String[] args) {
        try {
            ensureInitialized();
            Scenario scenario = args.length >= 2 && args[0].equals("--scenario-file")
                    ? Scenario.fromFile(Path.of(args[1]))
                    : Scenario.shockVsBear();
            ProbeResult result = runScenario(scenario);
            System.out.println(result.toJson());
        } catch (Throwable error) {
            System.err.println(error.getClass().getName() + ": " + error.getMessage());
            error.printStackTrace(System.err);
            System.exit(1);
        }
    }

    private static ProbeResult runScenario(Scenario scenario) {
        Game game = initAndCreateGame(scenario);
        Map<String, Player> players = new LinkedHashMap<>();
        for (Player player : game.getPlayers()) {
            players.put(player.getName(), player);
        }

        for (CardPlacement placement : scenario.cards) {
            Player owner = players.get(placement.playerName);
            if (owner == null) {
                throw new IllegalArgumentException("Unknown player in scenario: " + placement.playerName);
            }
            Card card = addCardToZone(placement.cardName, owner, placement.zone);
            if (placement.tapped) {
                card.setTapped(true);
            }
            if (placement.commander) {
                owner.addCommander(card);
            }
        }

        Player active = players.get(scenario.activePlayer);
        if (active == null) {
            throw new IllegalArgumentException("Unknown active player: " + scenario.activePlayer);
        }
        game.getPhaseHandler().devModeSet(scenario.phase, active);
        game.getAction().checkStateEffects(true);

        SpellAbilityPicker picker = new SpellAbilityPicker(game, active);
        List<SpellAbility> candidates = picker.getCandidateSpellsAndAbilities();
        SpellAbility chosen = null;
        String choiceError = "";
        try {
            if (game.getPhaseHandler().getCombat() == null) {
                game.getPhaseHandler().setCombat(new Combat(active));
            }
            chosen = picker.chooseSpellAbilityToPlay(null);
        } catch (RuntimeException error) {
            choiceError = error.getClass().getSimpleName() + ": " + error.getMessage();
        }
        return new ProbeResult(scenario.name, scenario.commanderFormat, candidates, chosen, choiceError);
    }

    private static void ensureInitialized() {
        if (!initialized) {
            GuiBase.setInterface(headlessGui());
            FModel.initialize(null, preferences -> {
                preferences.setPref(FPref.LOAD_CARD_SCRIPTS_LAZILY, false);
                preferences.setPref(FPref.UI_LANGUAGE, "en-US");
                return null;
            });
            initialized = true;
        }
    }

    private static Game initAndCreateGame(Scenario scenario) {
        ensureInitialized();
        List<RegisteredPlayer> players = Lists.newArrayList();
        Deck emptyDeck = new Deck();
        for (PlayerSpec spec : scenario.players) {
            players.add(new RegisteredPlayer(emptyDeck).setPlayer(new LobbyPlayerAi(spec.name, null)));
        }
        GameRules rules = new GameRules(scenario.commanderFormat ? GameType.Commander : GameType.Constructed);
        if (scenario.commanderFormat) {
            rules.setAppliedVariants(EnumSet.of(GameType.Commander));
        }
        Match match = new Match(rules, players, "MTG AI Probe");
        Game game = new Game(players, rules, match);
        game.setAge(GameStage.Play);
        for (int i = 0; i < scenario.players.size(); i++) {
            PlayerSpec spec = scenario.players.get(i);
            Player player = game.getPlayers().get(i);
            player.setName(spec.name);
            player.setLife(spec.life, null);
            player.setTeam(spec.name.equals(scenario.activePlayer) ? 0 : i + 1);
        }
        Player active = game.getPlayers().stream()
                .filter(player -> player.getName().equals(scenario.activePlayer))
                .findFirst()
                .orElse(game.getPlayers().get(0));
        game.getPhaseHandler().devModeSet(PhaseType.MAIN1, active);
        game.getPhaseHandler().onStackResolved();
        return game;
    }

    private static IGuiBase headlessGui() {
        return (IGuiBase) Proxy.newProxyInstance(
                IGuiBase.class.getClassLoader(),
                new Class<?>[]{IGuiBase.class},
                (proxy, method, args) -> {
                    String name = method.getName();
                    if (name.equals("getCurrentVersion")) {
                        return "mtg-ai-headless";
                    }
                    if (name.equals("getAssetsDir")) {
                        return new File(System.getProperty("user.dir")).getAbsolutePath() + File.separator;
                    }
                    if (name.equals("getScreenScale")) {
                        return 1.0f;
                    }
                    if (name.equals("isGuiThread")) {
                        return true;
                    }
                    if (name.equals("invokeInEdtNow") || name.equals("invokeInEdtLater")
                            || name.equals("invokeInEdtAndWait")) {
                        ((Runnable) args[0]).run();
                        return null;
                    }
                    if (name.equals("runBackgroundTask")) {
                        ((Runnable) args[1]).run();
                        return null;
                    }
                    if (name.equals("encodeSymbols")) {
                        return args[0];
                    }
                    Class<?> returnType = method.getReturnType();
                    if (returnType.equals(Void.TYPE)) {
                        return null;
                    }
                    if (returnType.equals(Boolean.TYPE)) {
                        return false;
                    }
                    if (returnType.equals(Integer.TYPE)) {
                        return 0;
                    }
                    if (returnType.equals(Float.TYPE)) {
                        return 1.0f;
                    }
                    if (List.class.isAssignableFrom(returnType)) {
                        return Collections.emptyList();
                    }
                    return null;
                }
        );
    }

    private static Card createCard(String name, Player player) {
        IPaperCard paperCard = FModel.getMagicDb().getCommonCards().getCard(name);
        if (paperCard == null) {
            StaticData.instance().attemptToLoadCard(name);
            paperCard = FModel.getMagicDb().getCommonCards().getCard(name);
        }
        if (paperCard == null) {
            throw new IllegalArgumentException("Forge card not found: " + name);
        }
        return Card.fromPaperCard(paperCard, player);
    }

    private static Card addCardToZone(String name, Player player, ZoneType zone) {
        Card card = createCard(name, player);
        card.setGameTimestamp(player.getGame().getNextTimestamp());
        player.getZone(zone).add(card);
        return card;
    }

    private static Card addCard(String name, Player player) {
        return addCardToZone(name, player, ZoneType.Battlefield);
    }

    private static String abilityJson(SpellAbility ability, boolean chosen) {
        Card host = ability.getHostCard();
        Card targetCard = ability.getTargetCard();
        Player targetPlayer = ability.getTargets() == null ? null : ability.getTargets().getFirstTargetedPlayer();
        return "{"
                + "\"text\":" + quote(abilityText(ability)) + ","
                + "\"host\":" + quote(host == null ? "" : host.getName()) + ","
                + "\"target_card\":" + quote(targetCard == null ? "" : targetCard.getName()) + ","
                + "\"target_player\":" + quote(targetPlayer == null ? "" : targetPlayer.getName()) + ","
                + "\"is_land\":" + ability.isLandAbility() + ","
                + "\"is_spell\":" + ability.isSpell() + ","
                + "\"chosen\":" + chosen + ","
                + "\"target_min\":" + targetMin(ability) + ","
                + "\"target_max\":" + targetMax(ability) + ","
                + "\"target_desc\":" + quote(targetDescription(ability)) + ","
                + "\"target_options\":" + targetOptionsJson(ability)
                + "}";
    }

    private static String targetOptionsJson(SpellAbility ability) {
        TargetRestrictions restrictions = ability.getTargetRestrictions();
        Card host = ability.getHostCard();
        if (restrictions == null || host == null) {
            return "[]";
        }
        TargetChoices originalTargets = ability.getTargets() == null ? null : ability.getTargets().clone();
        try {
            if (ability.getActivatingPlayer() == null) {
                ability.setActivatingPlayer(host.getController());
            }
            ability.resetTargets();
            List<String> rows = new ArrayList<>();
            for (GameEntity target : restrictions.getAllCandidates(ability, true)) {
                rows.add(targetOptionJson(target));
            }
            return "[" + String.join(",", rows) + "]";
        } catch (RuntimeException error) {
            return "[]";
        } finally {
            if (originalTargets != null) {
                ability.setTargets(originalTargets);
            }
        }
    }

    private static String targetOptionJson(GameEntity target) {
        if (target instanceof Card card) {
            return "{"
                    + "\"type\":\"card\","
                    + "\"name\":" + quote(card.getName()) + ","
                    + "\"controller\":" + quote(card.getController() == null ? "" : card.getController().getName())
                    + "}";
        }
        if (target instanceof Player player) {
            return "{"
                    + "\"type\":\"player\","
                    + "\"name\":" + quote(player.getName()) + ","
                    + "\"controller\":" + quote(player.getName())
                    + "}";
        }
        return "{"
                + "\"type\":" + quote(target.getClass().getSimpleName()) + ","
                + "\"name\":" + quote(target.getName()) + ","
                + "\"controller\":\"\""
                + "}";
    }

    private static int targetMin(SpellAbility ability) {
        TargetRestrictions restrictions = ability.getTargetRestrictions();
        return restrictions == null ? 0 : restrictions.getMinTargets(ability.getHostCard(), ability);
    }

    private static int targetMax(SpellAbility ability) {
        TargetRestrictions restrictions = ability.getTargetRestrictions();
        return restrictions == null ? 0 : restrictions.getMaxTargets(ability.getHostCard(), ability);
    }

    private static String targetDescription(SpellAbility ability) {
        TargetRestrictions restrictions = ability.getTargetRestrictions();
        return restrictions == null ? "" : restrictions.getValidDesc();
    }

    private static String abilityText(SpellAbility ability) {
        String description = ability.toString();
        if (description == null || description.isBlank()) {
            description = ability.getDescription();
        }
        if (description == null || description.isBlank()) {
            Card host = ability.getHostCard();
            description = host == null ? "Unknown ability" : host.getName();
        }
        return description;
    }

    private static String quote(String value) {
        if (value == null) {
            value = "";
        }
        StringBuilder out = new StringBuilder("\"");
        for (int i = 0; i < value.length(); i++) {
            char ch = value.charAt(i);
            switch (ch) {
                case '\\' -> out.append("\\\\");
                case '"' -> out.append("\\\"");
                case '\n' -> out.append("\\n");
                case '\r' -> out.append("\\r");
                case '\t' -> out.append("\\t");
                default -> out.append(ch);
            }
        }
        return out.append("\"").toString();
    }

    private record PlayerSpec(String name, int life) {
    }

    private record CardPlacement(String playerName, String cardName, ZoneType zone, boolean tapped, boolean commander) {
    }

    private static final class Scenario {
        final String name;
        final String activePlayer;
        final PhaseType phase;
        final boolean commanderFormat;
        final List<PlayerSpec> players;
        final List<CardPlacement> cards;

        Scenario(String name, String activePlayer, PhaseType phase, boolean commanderFormat, List<PlayerSpec> players, List<CardPlacement> cards) {
            this.name = name;
            this.activePlayer = activePlayer;
            this.phase = phase;
            this.commanderFormat = commanderFormat;
            this.players = players;
            this.cards = cards;
        }

        static Scenario shockVsBear() {
            List<PlayerSpec> players = List.of(
                    new PlayerSpec("Opponent", 20),
                    new PlayerSpec("You", 20)
            );
            List<CardPlacement> cards = List.of(
                    new CardPlacement("You", "Mountain", ZoneType.Battlefield, false, false),
                    new CardPlacement("You", "Shock", ZoneType.Hand, false, false),
                    new CardPlacement("Opponent", "Runeclaw Bear", ZoneType.Battlefield, false, false)
            );
            return new Scenario("shock_vs_bear", "You", PhaseType.MAIN2, false, players, cards);
        }

        static Scenario fromFile(Path path) throws Exception {
            String name = "state_file";
            String active = null;
            PhaseType phase = PhaseType.MAIN1;
            boolean commanderFormat = false;
            List<PlayerSpec> players = new ArrayList<>();
            List<CardPlacement> cards = new ArrayList<>();

            for (String rawLine : Files.readAllLines(path, StandardCharsets.UTF_8)) {
                String line = rawLine.trim();
                if (line.isEmpty() || line.startsWith("#")) {
                    continue;
                }
                String[] parts = line.split("\t", -1);
                switch (parts[0]) {
                    case "SCENARIO" -> name = parts[1];
                    case "FORMAT" -> commanderFormat = parts[1].equalsIgnoreCase("commander");
                    case "ACTIVE" -> active = parts[1];
                    case "PHASE" -> phase = parsePhase(parts[1]);
                    case "PLAYER" -> players.add(new PlayerSpec(parts[1], Integer.parseInt(parts[2])));
                    case "COMMANDER" -> {
                        commanderFormat = true;
                        cards.add(new CardPlacement(parts[1], parts[2], ZoneType.Command, false, true));
                    }
                    case "HAND" -> cards.add(new CardPlacement(parts[1], parts[2], ZoneType.Hand, false, false));
                    case "BATTLEFIELD" -> cards.add(new CardPlacement(parts[1], parts[2], ZoneType.Battlefield, Boolean.parseBoolean(parts[3]), false));
                    case "LIBRARY" -> cards.add(new CardPlacement(parts[1], parts[2], ZoneType.Library, false, false));
                    case "GRAVEYARD" -> cards.add(new CardPlacement(parts[1], parts[2], ZoneType.Graveyard, false, false));
                    default -> throw new IllegalArgumentException("Unknown scenario line type: " + parts[0]);
                }
            }
            if (players.isEmpty()) {
                throw new IllegalArgumentException("Scenario has no PLAYER rows.");
            }
            if (active == null || active.isBlank()) {
                active = players.get(0).name;
            }
            return new Scenario(name, active, phase, commanderFormat, players, cards);
        }

        private static PhaseType parsePhase(String raw) {
            String value = raw == null ? "" : raw.toLowerCase();
            if (value.contains("main2") || value.contains("postcombat")) {
                return PhaseType.MAIN2;
            }
            if (value.contains("combat") && value.contains("attack")) {
                return PhaseType.COMBAT_DECLARE_ATTACKERS;
            }
            if (value.contains("combat")) {
                return PhaseType.COMBAT_BEGIN;
            }
            if (value.contains("end")) {
                return PhaseType.END_OF_TURN;
            }
            return PhaseType.MAIN1;
        }
    }

    private static final class ProbeResult {
        final String scenarioName;
        final boolean commanderFormat;
        final List<SpellAbility> candidates;
        final SpellAbility chosen;
        final String choiceError;

        ProbeResult(String scenarioName, boolean commanderFormat, List<SpellAbility> candidates, SpellAbility chosen, String choiceError) {
            this.scenarioName = scenarioName;
            this.commanderFormat = commanderFormat;
            this.candidates = candidates;
            this.chosen = chosen;
            this.choiceError = choiceError;
        }

        String toJson() {
            List<String> rows = new ArrayList<>();
            for (SpellAbility ability : candidates) {
                rows.add(abilityJson(ability, ability == chosen));
            }
            return "{"
                    + "\"engine\":\"forge\","
                    + "\"scenario\":" + quote(scenarioName) + ","
                    + "\"format\":\"" + (commanderFormat ? "commander" : "constructed") + "\","
                    + "\"candidate_count\":" + candidates.size() + ","
                    + "\"chosen\":" + (chosen == null ? "null" : quote(abilityText(chosen))) + ","
                    + "\"choice_error\":" + quote(choiceError) + ","
                    + "\"actions\":[" + String.join(",", rows) + "]"
                    + "}";
        }
    }
}
