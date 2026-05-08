#!/usr/bin/env python3
"""Build a synthetic 320-prompt corpus for the current distance-expansion study."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


CATEGORY_WORDS: dict[str, list[str]] = {
    "ocean_navigation": ["harbor", "anchor", "sail", "mast", "buoy", "compass", "deck", "pier", "vessel", "channel", "mooring", "lighthouse"],
    "coral_reef": ["coral", "reef", "lagoon", "anemone", "parrotfish", "kelp", "snorkel", "tidepool", "urchin", "seabed", "sponge", "seagrass"],
    "forest_trail": ["forest", "pine", "moss", "branch", "cedar", "fern", "grove", "canopy", "bark", "acorn", "woodland", "underbrush"],
    "city_transit": ["subway", "taxi", "street", "signal", "bridge", "platform", "turnstile", "station", "avenue", "traffic", "tram", "crosswalk"],
    "kitchen_baking": ["oven", "bread", "flour", "yeast", "dough", "whisk", "tray", "crust", "butter", "recipe", "apron", "pastry"],
    "spice_cooking": ["garlic", "pepper", "basil", "cumin", "ladle", "simmer", "broth", "skillet", "onion", "thyme", "sauce", "paprika"],
    "classical_music": ["violin", "piano", "cello", "melody", "harmony", "chorus", "tempo", "sonata", "concert", "baton", "symphony", "rehearsal"],
    "concert_stage": ["drum", "cymbal", "amplifier", "spotlight", "lyric", "encore", "microphone", "stage", "chord", "bass", "speaker", "setlist"],
    "spaceflight": ["planet", "orbit", "rocket", "module", "lunar", "capsule", "thruster", "telemetry", "docking", "eclipse", "astronaut", "launch"],
    "deep_astronomy": ["nebula", "galaxy", "comet", "asteroid", "cosmos", "telescope", "quasar", "starlight", "meteor", "observatory", "pulsar", "supernova"],
    "storm_weather": ["cloud", "rain", "lightning", "thunder", "storm", "gust", "barometer", "squall", "hail", "forecast", "pressure", "cyclone"],
    "flower_garden": ["garden", "petal", "seed", "flower", "soil", "sprout", "orchid", "lily", "pollen", "leaf", "vine", "greenhouse"],
    "track_athletics": ["stadium", "runner", "sprint", "trophy", "relay", "hurdle", "lane", "stopwatch", "baton", "medal", "training", "warmup"],
    "library_archives": ["library", "shelf", "chapter", "author", "index", "margin", "volume", "catalog", "reader", "archive", "footnote", "binding"],
    "mountain_climbing": ["mountain", "summit", "ridge", "cliff", "valley", "glacier", "granite", "altitude", "snow", "camp", "ascent", "crampon"],
    "farm_harvest": ["farm", "tractor", "field", "barn", "harvest", "pasture", "fence", "grain", "orchard", "furrow", "wagon", "silo"],
    "medical_clinic": ["nurse", "doctor", "patient", "clinic", "stethoscope", "chart", "vaccine", "thermometer", "ward", "diagnosis", "bandage", "pharmacy"],
    "courtroom_law": ["courtroom", "judge", "jury", "attorney", "verdict", "docket", "witness", "statute", "appeal", "clerk", "counsel", "evidence"],
    "software_systems": ["server", "cache", "compiler", "kernel", "thread", "packet", "router", "dashboard", "database", "latency", "script", "deploy"],
    "cybersecurity": ["firewall", "malware", "token", "breach", "cipher", "exploit", "patch", "sandbox", "phishing", "audit", "login", "incident"],
    "pottery_studio": ["clay", "kiln", "glaze", "wheel", "amphora", "porcelain", "slip", "shard", "sculptor", "firing", "bowl", "ceramic"],
    "carpentry_shop": ["timber", "saw", "plane", "chisel", "joinery", "cabinet", "walnut", "dowel", "clamp", "workshop", "board", "veneer"],
    "photography_studio": ["camera", "lens", "shutter", "aperture", "tripod", "portrait", "exposure", "focus", "negative", "flash", "frame", "darkroom"],
    "chemistry_lab": ["beaker", "reagent", "flask", "pipette", "solvent", "crystal", "burner", "acid", "titration", "molecule", "labcoat", "centrifuge"],
    "auto_garage": ["engine", "tire", "wrench", "piston", "brake", "axle", "garage", "coolant", "gasket", "sensor", "mechanic", "chassis"],
    "electrical_work": ["circuit", "voltage", "breaker", "wire", "socket", "conduit", "solder", "fuse", "transformer", "switch", "amperage", "resistor"],
    "beekeeping": ["hive", "comb", "queen", "nectar", "wax", "smoker", "beekeeper", "apiary", "larva", "swarm", "honey", "brood"],
    "aquarium_care": ["aquarium", "stingray", "tunnel", "diver", "tank", "glass", "seahorse", "plankton", "filter", "gill", "otter", "exhibit"],
    "coffee_service": ["espresso", "barista", "counter", "cup", "grinder", "roast", "crema", "latte", "saucer", "cafe", "kettle", "pour"],
    "dog_training": ["shepherd", "leash", "kennel", "command", "reward", "gate", "trainer", "collar", "heel", "treat", "obedience", "paws"],
    "cycling_road": ["bicycle", "pedal", "brake", "cable", "roadside", "hill", "helmet", "chain", "saddle", "gear", "handlebar", "cyclist"],
    "theater_backstage": ["actor", "monologue", "curtain", "prop", "costume", "cue", "flyrail", "backdrop", "stagehand", "greenroom", "matinee", "dialogue"],
    "machine_shop": ["machinist", "lathe", "steel", "shaft", "tolerance", "blueprint", "mill", "vise", "caliper", "drill", "burr", "spindle"],
    "pastry_dessert": ["custard", "sugar", "torch", "caramel", "tart", "ganache", "meringue", "sorbet", "cream", "piping", "eclair", "brulee"],
    "classroom_teaching": ["teacher", "projector", "lesson", "textbook", "chalk", "worksheet", "pupil", "quiz", "lecture", "notebook", "diagram", "attendance"],
    "wildlife_rescue": ["ranger", "turtle", "tag", "riverbank", "release", "habitat", "enclosure", "rehabilitation", "tracking", "permit", "wetland", "nest"],
    "museum_conservation": ["museum", "conservator", "bronze", "brush", "wax", "statue", "restoration", "coating", "patina", "gallery", "artifact", "display"],
    "civic_planning": ["council", "zoning", "proposal", "resident", "committee", "ordinance", "hearing", "district", "ballot", "mayor", "neighborhood", "minutes"],
    "irrigation_farming": ["irrigation", "valve", "channel", "row", "grower", "vegetable", "ditch", "sprinkler", "pump", "acre", "seedbed", "reservoir"],
    "satellite_tracking": ["satellite", "antenna", "receiver", "tracking", "drift", "orbital", "frequency", "beacon", "alignment", "downlink", "ephemeris", "transponder"],
    "marine_weather": ["meteorologist", "bulletin", "coast", "wind", "alert", "crew", "gale", "mariner", "swell", "tidewatch", "front", "beaufort"],
    "relay_coaching": ["exchange", "sprinter", "handoff", "marker", "lap", "trainer", "split", "anchorleg", "finish", "pace", "starter", "meet"],
    "manuscript_history": ["historian", "manuscript", "parchment", "ink", "folio", "scribe", "seal", "chronicle", "annotation", "vault", "transcript", "quill"],
    "rocket_fueling": ["fuel", "pad", "engineer", "cart", "gantry", "oxidizer", "nozzle", "countdown", "flame", "booster", "umbilical", "tankage"],
    "soccer_match": ["referee", "whistle", "midfielder", "circle", "kickoff", "striker", "goalkeeper", "penalty", "sideline", "tackle", "jersey", "scoreboard"],
    "river_ferry": ["ferry", "horn", "bay", "passenger", "ramp", "ticket", "gangway", "terminal", "captain", "wake", "crossing", "dock"],
    "pediatric_care": ["child", "temperature", "exam", "pediatrician", "caregiver", "dosage", "growth", "checkup", "blanket", "pulse", "syringe", "otoscope"],
    "florist_market": ["florist", "bouquet", "wrapping", "ribbon", "vase", "wedding", "stem", "corsage", "daisy", "tulip", "greenery", "arrangement"],
    "turtle_habitat": ["shell", "basking", "pond", "reed", "hatchling", "terrapin", "nesting", "mudflat", "algae", "sanctuary", "bask", "waterline"],
    "winter_camping": ["tent", "pole", "snowmelt", "stove", "sleepingbag", "parka", "gaiter", "snowshoe", "campfire", "thermos", "iceaxe", "windbreak"],
    "textile_weaving": ["loom", "thread", "shuttle", "warp", "weft", "fiber", "dye", "pattern", "textile", "spool", "tapestry", "selvage"],
    "architecture_design": ["architect", "facade", "atrium", "column", "stairwell", "model", "sketch", "arch", "beam", "courtyard", "rendering", "studio"],
    "geology_fieldwork": ["geologist", "strata", "shale", "fossil", "hammer", "outcrop", "survey", "core", "sediment", "fault", "mineral", "clinometer"],
    "mining_operations": ["mine", "ore", "shaft", "crusher", "headlamp", "cart", "ventilation", "seam", "tailing", "loader", "quarry", "winch"],
    "finance_trading": ["trader", "equity", "bond", "option", "portfolio", "yield", "broker", "dividend", "ticker", "futures", "spread", "arbitrage"],
    "journalism_newsroom": ["editor", "reporter", "headline", "newsroom", "source", "deadline", "column", "byline", "press", "interview", "copydesk", "article"],
    "film_editing": ["footage", "timeline", "splice", "clip", "colorgrade", "audio", "render", "subtitle", "sequence", "cutaway", "montage", "codec"],
    "dance_rehearsal": ["dancer", "ballet", "pirouette", "mirror", "choreography", "barre", "leap", "ensemble", "stagefloor", "routine", "gesture", "turnout"],
    "robotics_lab": ["robot", "servo", "actuator", "gripper", "firmware", "prototype", "encoder", "motor", "autonomy", "wiring", "bench", "controller"],
    "drone_mapping": ["drone", "waypoint", "map", "rotor", "aerial", "altimeter", "geofence", "payload", "imagery", "flightpath", "landing", "overlap"],
    "archaeology_dig": ["archaeologist", "trench", "trowel", "grid", "bone", "sherd", "site", "excavation", "stratum", "catalogue", "relic", "carbon"],
    "linguistics_class": ["linguist", "phoneme", "syntax", "vowel", "grammar", "dialect", "corpus", "morphology", "seminar", "lexicon", "utterance", "translation"],
    "confectionery_shop": ["chocolate", "toffee", "praline", "fudge", "candy", "truffle", "nougat", "syrup", "mold", "sprinkle", "bonbon", "wrapper"],
    "public_health": ["epidemiology", "screening", "outbreak", "survey", "mask", "sanitation", "hotline", "prevention", "contacttrace", "immunity", "population", "risk"],
}

RANDOM_100W_CATEGORIES = list(CATEGORY_WORDS)
CORRELATED_100W_CATEGORIES = list(CATEGORY_WORDS)[:32]
CORRELATED_WORD_CATEGORIES = list(CATEGORY_WORDS)[:16]
RANDOM_WORD_CATEGORIES = list(CATEGORY_WORDS)[16:48]

MEANINGFUL_CORRELATED_SENTENCE_PAIRS = [
    (
        "The librarian placed the rare atlas on a padded cradle before opening it for the visiting students.",
        "The archivist unfolded the old map on a foam support so the class could study its faded markings.",
    ),
    (
        "A chef stirred the tomato soup slowly while tasting the broth for extra basil and black pepper.",
        "The cook adjusted the simmering stew after checking whether it needed more herbs and cracked pepper.",
    ),
    (
        "The harbor pilot radioed the tugboat before guiding the cargo ship between the storm barriers.",
        "The port captain called the escort vessel before steering the freighter through the narrow sea gate.",
    ),
    (
        "During rehearsal, the violinist softened the phrase so the piano melody could float above the strings.",
        "At practice, the cellist eased the passage so the singer's line could rise clearly over the accompaniment.",
    ),
    (
        "The botanist labeled each orchid sample after measuring how much light reached the greenhouse bench.",
        "The researcher tagged every seed tray after recording how much sunlight fell across the glasshouse shelf.",
    ),
    (
        "After the snowfall, the climber checked the ridge markers before leading the team toward the summit camp.",
        "Once the storm passed, the guide inspected the trail flags before moving the group toward the high base camp.",
    ),
    (
        "The engineer calibrated the satellite antenna after the orbit report showed a slight drift to the east.",
        "The technician tuned the space receiver after the tracking log revealed a small shift in the orbital path.",
    ),
    (
        "At dawn, the farmer inspected the irrigation lines before opening the valves for the vegetable rows.",
        "Early in the morning, the grower walked the water channels before releasing flow to the planted beds.",
    ),
    (
        "The museum conservator cleaned the bronze figure with a soft brush before sealing the surface with wax.",
        "The restoration specialist dusted the metal statue carefully before applying a thin protective coating.",
    ),
    (
        "When the forecast changed, the meteorologist updated the coastal bulletin to warn ships about rising winds.",
        "After the pressure map shifted, the weather analyst revised the marine alert to caution crews about stronger gusts.",
    ),
    (
        "The coach reviewed the relay exchange zone with the sprinters before timing one final practice run.",
        "The trainer walked through the baton handoff marks with the runners before measuring the last rehearsal lap.",
    ),
    (
        "The cybersecurity analyst isolated the infected server after noticing unusual traffic in the overnight logs.",
        "The incident responder quarantined the compromised machine after spotting abnormal network activity in the night report.",
    ),
    (
        "In the studio, the potter centered the clay again after the first bowl leaned too far to one side.",
        "At the wheel, the ceramic artist reset the spinning clay after the early vase began tilting off balance.",
    ),
    (
        "The marine biologist counted juvenile reef fish while divers held steady lights over the coral shelf.",
        "The ocean researcher tallied young sea fish as the dive team kept lamps fixed above the reef ledge.",
    ),
    (
        "Before the vote, the council chair summarized the zoning proposal and answered questions from local residents.",
        "Ahead of the decision, the committee head reviewed the land-use plan and responded to concerns from neighbors.",
    ),
    (
        "The software lead postponed the release after the final test uncovered a memory leak in the sync service.",
        "The engineering manager delayed deployment when the last validation run exposed a memory bug in the sync worker.",
    ),
    (
        "The attorney highlighted the signed contract before asking the witness about the disputed payment date.",
        "The lawyer pointed to the archived agreement before questioning the witness about the contested invoice timeline.",
    ),
    (
        "The robotics team recalibrated the gripper after the prototype dropped a plastic block during the demo.",
        "The lab engineers retuned the robot hand when the test arm released the cube too early.",
    ),
    (
        "The weaver adjusted the shuttle tension before starting the blue border on the tapestry loom.",
        "The textile artist tightened the warp threads before adding the indigo edge to the woven panel.",
    ),
    (
        "The geologist labeled the shale sample after finding a fossil impression along the creek outcrop.",
        "The field researcher tagged the sediment layer after spotting a shell print in the exposed rock face.",
    ),
    (
        "The trader reduced the bond position after the yield curve moved sharply during the afternoon session.",
        "The portfolio manager cut the fixed-income exposure when rates shifted quickly near the market close.",
    ),
    (
        "The editor rewrote the headline after the reporter confirmed the mayor's statement with a second source.",
        "The newsroom lead revised the title once the journalist verified the council quote through another contact.",
    ),
    (
        "The film editor trimmed the final scene after the director said the pause slowed the ending.",
        "The postproduction lead shortened the closing sequence when the filmmaker felt the silence weakened the cut.",
    ),
    (
        "The health coordinator opened a screening clinic after the survey found symptoms in three nearby schools.",
        "The public health team launched a testing site when the questionnaire showed illness across several classrooms.",
    ),
    (
        "The architect revised the atrium model after the client requested more daylight near the central stairwell.",
        "The designer updated the lobby rendering when the owner asked for brighter light around the main stairs.",
    ),
    (
        "The drone operator adjusted the waypoint grid after the first aerial map missed part of the orchard.",
        "The mapping pilot changed the flight path when the initial survey left a corner of the field uncovered.",
    ),
    (
        "The archaeologist marked the trench edge after the trowel revealed a patterned ceramic shard.",
        "The excavation lead flagged the dig square when the small tool uncovered a decorated pottery fragment.",
    ),
    (
        "The linguist annotated the vowel shift after comparing the dialect recording with older village speech.",
        "The language researcher labeled the sound change after matching the interview audio against earlier local samples.",
    ),
    (
        "The confectioner cooled the chocolate molds before wrapping the pralines for the holiday display.",
        "The candy maker chilled the bonbon trays before boxing the sweets for the seasonal counter.",
    ),
    (
        "The clinic nurse checked the vaccine chart before preparing the next patient for the appointment.",
        "The medical assistant reviewed the immunization record before bringing another visitor into the exam room.",
    ),
    (
        "The cyclist replaced the worn chain after hearing it skip on the steep training climb.",
        "The rider changed the loose drivetrain when the gears slipped during the uphill practice route.",
    ),
    (
        "The teacher rearranged the worksheet after several students missed the diagram in the lesson packet.",
        "The instructor revised the handout when many pupils overlooked the figure in the classroom exercise.",
    ),
]

MEANINGFUL_CORRELATED_SENTENCE_CATEGORIES = [
    "archival_maps",
    "soup_cooking",
    "harbor_navigation",
    "chamber_music",
    "greenhouse_botany",
    "alpine_guiding",
    "satellite_tracking",
    "irrigation_farming",
    "museum_conservation",
    "marine_weather",
    "relay_coaching",
    "incident_response",
    "pottery_studio",
    "reef_biology",
    "zoning_governance",
    "software_release",
    "contract_dispute",
    "robot_gripper",
    "loom_weaving",
    "shale_fossil",
    "bond_trading",
    "headline_editing",
    "film_cutting",
    "school_screening",
    "atrium_design",
    "drone_survey",
    "ceramic_excavation",
    "dialect_annotation",
    "praline_display",
    "clinic_immunization",
    "cycling_drivetrain",
    "lesson_revision",
]

MEANINGFUL_NONCORRELATED_SENTENCE_PAIRS = [
    (
        "A child pressed his face to the bakery window while warm cinnamon rolls cooled on the wooden rack.",
        "The astronomer compared two faint galaxies after midnight and wrote careful notes beside the telescope mount.",
    ),
    (
        "Rainwater pooled beside the train platform while commuters folded their umbrellas and checked the arrival board.",
        "The violin maker carved a new bridge from maple and tested its height against the unfinished instrument.",
    ),
    (
        "The mayor planted a young oak in the town square during the spring festival parade.",
        "At the aquarium, a diver cleaned the viewing glass while stingrays drifted slowly above the tunnel.",
    ),
    (
        "A cyclist stopped by the roadside to tighten a loose brake cable before climbing the next hill.",
        "In the archive room, a historian photographed a handwritten letter with a tripod and a dim reading lamp.",
    ),
    (
        "The barista wiped the counter and lined up clean cups before the morning crowd reached the cafe door.",
        "Beyond the launch pad, engineers rolled a fuel cart toward the rocket under a sky turning orange at dusk.",
    ),
    (
        "The dog trainer rewarded the shepherd for waiting calmly at the gate instead of chasing passing scooters.",
        "Inside the lab, a chemist cooled the beaker in an ice bath before adding the final reagent.",
    ),
    (
        "A carpenter measured the cabinet frame twice before cutting the walnut panel for the kitchen island.",
        "The referee blew the whistle early when two midfielders collided near the center circle.",
    ),
    (
        "The photographer crouched in the grass to capture dew drops shining on a spider web at sunrise.",
        "At the courthouse, attorneys sorted binders on the table while the clerk prepared the afternoon docket.",
    ),
    (
        "The gardener tied the tomato vines to a bamboo stake after a heavy wind bent the stems sideways.",
        "A programmer rewrote the cache invalidation step after users reported stale dashboards during peak traffic.",
    ),
    (
        "The ferry horn echoed across the bay as passengers gathered their bags and moved toward the ramp.",
        "During chemistry class, students sketched the crystal lattice from a model built with colored plastic rods.",
    ),
    (
        "The nurse checked the child's temperature again before calling the doctor back into the exam room.",
        "A mountain guide melted snow in a steel pot while the team repaired a torn tent pole nearby.",
    ),
    (
        "At the market, a florist wrapped white lilies in brown paper for a customer heading to a wedding.",
        "In the machine shop, a machinist polished the steel shaft until the surface matched the blueprint tolerance.",
    ),
    (
        "The actor paced backstage and repeated the final monologue while the orchestra tuned below the curtain.",
        "On the riverbank, a wildlife officer recorded the tags of three rescued turtles before releasing them downstream.",
    ),
    (
        "A mechanic rotated the winter tires and reset the pressure sensor after the service light flashed.",
        "The pastry chef torched the sugar topping just before sending the row of custards into the dining room.",
    ),
    (
        "The classroom projector flickered once before the teacher switched to printed notes for the history lesson.",
        "An electrician traced the wiring behind the wall to find the breaker feeding the old workshop lights.",
    ),
    (
        "The drummer packed cymbals into padded cases while the stage crew lowered the last overhead spotlight.",
        "A beekeeper inspected the hive frames at noon and marked the queen's new location with a paint dot.",
    ),
    (
        "The groundskeeper swept confetti from the stadium aisle after the championship ceremony ended.",
        "The bookbinder pressed the repaired spine under a brass weight beside the archive desk.",
    ),
    (
        "A greenhouse technician replaced a cracked glass pane before the orchids cooled overnight.",
        "The satellite operator adjusted the downlink receiver after the tracking beacon drifted off frequency.",
    ),
    (
        "The potter tested a green glaze on a small tile before coating the entire vase.",
        "A commuter checked the platform sign twice before boarding the express train downtown.",
    ),
    (
        "The storm shelter volunteer stacked bottled water near the entrance before the siren test.",
        "The finance analyst compared option spreads while the trading dashboard refreshed every minute.",
    ),
    (
        "The museum guide unlocked the sculpture gallery before the first tour group arrived.",
        "A drone pilot packed spare rotors after finishing the hillside mapping flight.",
    ),
    (
        "The orchard worker sorted bruised apples into a separate crate behind the packing shed.",
        "The security auditor rotated the access token after reviewing the failed login report.",
    ),
    (
        "The robotics student tightened a servo bracket before the classroom demonstration began.",
        "A florist misted the tulip stems while arranging a wedding bouquet near the window.",
    ),
    (
        "The copy editor checked a source's name before sending the article to the print desk.",
        "A geologist sealed the core sample in wax paper beside the field truck.",
    ),
    (
        "The textile worker threaded the loom before starting the red-and-white table runner.",
        "The pediatric receptionist cleaned the waiting-room toys after the last appointment ended.",
    ),
    (
        "The mountain guide tied the windbreak tighter after snow began blowing through camp.",
        "The confectionery clerk stacked truffle boxes beneath a glass display case.",
    ),
    (
        "The architect carried a cardboard model across the studio before the client review.",
        "The beekeeper lifted the hive lid slowly while smoke drifted between the frames.",
    ),
    (
        "The public health nurse posted handwashing signs near the clinic entrance.",
        "The film assistant synced the audio track after the color grade finished rendering.",
    ),
    (
        "The aquarium keeper dropped measured feed into the tank while seahorses hovered near the filter.",
        "The court witness adjusted the microphone before answering the attorney's first question.",
    ),
    (
        "The software engineer watched the deployment log until the cache warmed successfully.",
        "The dancer practiced a slow turn beside the rehearsal mirror before the ensemble arrived.",
    ),
    (
        "The marine radio operator repeated the weather bulletin for boats leaving the harbor.",
        "The machinist checked the caliper reading before locking the steel shaft in the vise.",
    ),
    (
        "The linguistics lecturer wrote three vowel symbols on the board before playing the recording.",
        "The winter camper dried wool socks beside the stove after melting snow for tea.",
    ),
]

MEANINGFUL_NONCORRELATED_SENTENCE_CATEGORIES = [
    ("bakery_window", "galaxy_observatory"),
    ("rail_platform", "violin_luthiery"),
    ("civic_festival", "aquarium_maintenance"),
    ("road_cycling", "manuscript_history"),
    ("coffee_service", "rocket_fueling"),
    ("dog_training", "chemistry_lab"),
    ("cabinetmaking", "soccer_refereeing"),
    ("macro_photography", "courthouse_admin"),
    ("tomato_gardening", "dashboard_programming"),
    ("ferry_terminal", "classroom_crystallography"),
    ("pediatric_clinic", "mountain_camp"),
    ("florist_market", "machine_shop"),
    ("theater_backstage", "turtle_rescue"),
    ("auto_service", "pastry_dessert"),
    ("classroom_projector", "electrical_repair"),
    ("touring_drums", "beekeeping"),
    ("stadium_cleanup", "library_binding"),
    ("greenhouse_repair", "satellite_downlink"),
    ("pottery_glaze", "city_transit"),
    ("storm_shelter", "finance_trading"),
    ("museum_gallery", "drone_mapping"),
    ("farm_orchard", "cybersecurity_audit"),
    ("robotics_demo", "flower_arrangement"),
    ("newspaper_copydesk", "geology_core"),
    ("textile_loom", "pediatric_waiting_room"),
    ("mountain_weather", "confectionery_display"),
    ("architecture_model", "beekeeping_hive"),
    ("public_health_clinic", "film_editing"),
    ("aquarium_feeding", "courtroom_witness"),
    ("software_deploy", "dance_rehearsal"),
    ("marine_radio", "machine_calibration"),
    ("linguistics_lecture", "winter_camp"),
]

# Authored above in contrast tuples for readability, but emitted below as a
# standalone sampled pool rather than predefined pairs.
MEANINGFUL_NONCORRELATED_SENTENCES = [
    sentence
    for sentence_group in MEANINGFUL_NONCORRELATED_SENTENCE_PAIRS
    for sentence in sentence_group
]

MEANINGFUL_NONCORRELATED_SENTENCE_CATEGORY_NAMES = [
    category
    for category_group in MEANINGFUL_NONCORRELATED_SENTENCE_CATEGORIES
    for category in category_group
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="prompt_suites/synthetic_prompt_suite_320.jsonl", help="Output JSONL path.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    return parser.parse_args()


def all_words() -> list[str]:
    words: list[str] = []
    for category_words in CATEGORY_WORDS.values():
        words.extend(category_words)
    return words


def chunks(seq: list[str], size: int) -> list[list[str]]:
    return [seq[i : i + size] for i in range(0, len(seq), size)]


def make_sentence_prompt(words: list[str]) -> str:
    pieces = []
    for chunk in chunks(words, 5):
        if not chunk:
            continue
        pieces.append(" ".join(chunk).capitalize() + ".")
    return " ".join(pieces)


def verify_word_count(text: str, expected: int) -> None:
    actual = len(text.split())
    if actual != expected:
        raise ValueError(f"Expected {expected} words, found {actual}")


def build_random_sentence_words(rng: random.Random, category_name: str, count: int) -> list[str]:
    return rng.choices(CATEGORY_WORDS[category_name], k=count)


def build_correlated_sentence_words(
    rng: random.Random,
    category_name: str,
    count: int,
    shared_words: list[str],
) -> list[str]:
    category_words = CATEGORY_WORDS[category_name]
    words: list[str] = []
    while len(words) < count:
        draw = rng.choices(shared_words, k=2)
        draw.extend(rng.choices(category_words, k=3))
        words.extend(draw)
    return words[:count]


def category_for_pair(pair_idx: int, category_names: list[str]) -> str:
    if pair_idx >= len(category_names):
        raise ValueError(f"Need category {pair_idx}, but only {len(category_names)} categories were provided")
    return category_names[pair_idx]


def choose_category_word(rng: random.Random, category_name: str, used_words: set[str]) -> str:
    candidates = [word for word in CATEGORY_WORDS[category_name] if word not in used_words]
    if not candidates:
        raise ValueError(f"No unused words remain for category {category_name}")
    word = rng.choice(candidates)
    used_words.add(word)
    return word


def build_correlated_word_pair(category_name: str) -> tuple[str, str]:
    words = CATEGORY_WORDS[category_name]
    if len(words) < 2:
        raise ValueError(f"Category {category_name} needs at least two words")
    return words[0], words[1]


def make_prompt_row(
    *,
    text: str,
    cohort: str,
    pair_group: str,
    pair_family: str,
    pair_kind: str,
    pair_selection: str,
    word_count: int,
    designed_pair_id: str | None = None,
    item_index_in_pair: int | None = None,
    sampled_pair_count: int | None = None,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "text": text,
        "cohort": cohort,
        "pair_group": pair_group,
        "pair_family": pair_family,
        "pair_kind": pair_kind,
        "pair_selection": pair_selection,
        "word_count": word_count,
    }
    if designed_pair_id is not None:
        row["designed_pair_id"] = designed_pair_id
    if item_index_in_pair is not None:
        row["item_index_in_pair"] = item_index_in_pair
    if sampled_pair_count is not None:
        row["sampled_pair_count"] = sampled_pair_count
    if extra:
        row.update(extra)
    return row


def require_unique(values: list[str], label: str) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    if duplicates:
        joined = ", ".join(sorted(duplicates))
        raise ValueError(f"{label} must be unique; duplicates: {joined}")


def rows_for_cohort(rows: list[dict[str, object]], cohort: str, expected_count: int) -> list[dict[str, object]]:
    cohort_rows = [row for row in rows if row.get("cohort") == cohort]
    if len(cohort_rows) != expected_count:
        raise ValueError(f"{cohort} expected {expected_count} rows, found {len(cohort_rows)}")
    return cohort_rows


def validate_designed_pair_categories(
    rows: list[dict[str, object]],
    pair_group: str,
    expected_pair_count: int,
    *,
    correlated: bool,
) -> None:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if row.get("pair_group") == pair_group:
            grouped[str(row.get("designed_pair_id"))].append(row)
    if len(grouped) != expected_pair_count:
        raise ValueError(f"{pair_group} expected {expected_pair_count} pairs, found {len(grouped)}")

    pair_categories: list[str] = []
    sentence_categories: list[str] = []
    for pair_id, pair_rows in grouped.items():
        if len(pair_rows) != 2:
            raise ValueError(f"{pair_group}/{pair_id} expected 2 rows, found {len(pair_rows)}")
        categories = [str(row.get("category")) for row in pair_rows]
        if correlated and len(set(categories)) != 1:
            raise ValueError(f"{pair_group}/{pair_id} must use one shared category; found {categories}")
        if not correlated and len(set(categories)) != 2:
            raise ValueError(f"{pair_group}/{pair_id} must use two distinct categories; found {categories}")
        pair_category = str(pair_rows[0].get("pair_category", categories[0] if correlated else "__".join(categories)))
        pair_categories.append(pair_category)
        sentence_categories.extend(categories)

    require_unique(pair_categories, f"{pair_group} pair categories")
    if not correlated:
        require_unique(sentence_categories, f"{pair_group} sentence categories")


def validate_generated_rows(rows: list[dict[str, object]]) -> None:
    if len(rows) != 320:
        raise ValueError(f"Expected 320 prompts, found {len(rows)}")
    require_unique([str(row.get("text")) for row in rows], "all prompt texts")

    random_sentence_rows = rows_for_cohort(rows, "random_100w", 64)
    require_unique([str(row.get("category")) for row in random_sentence_rows], "random_100w categories")
    require_unique([str(row.get("text")) for row in random_sentence_rows], "random_100w texts")

    validate_designed_pair_categories(
        rows,
        "sentence_100w_correlated",
        32,
        correlated=True,
    )
    validate_designed_pair_categories(
        rows,
        "sentence_meaningful_correlated",
        32,
        correlated=True,
    )
    meaningful_noncorrelated_rows = rows_for_cohort(rows, "meaningful_sentence_noncorrelated", 64)
    require_unique(
        [str(row.get("category")) for row in meaningful_noncorrelated_rows],
        "sentence_meaningful_noncorrelated categories",
    )
    require_unique(
        [str(row.get("text")) for row in meaningful_noncorrelated_rows],
        "sentence_meaningful_noncorrelated texts",
    )
    sampled_counts = {int(row.get("sampled_pair_count", 0) or 0) for row in meaningful_noncorrelated_rows}
    if sampled_counts != {32}:
        raise ValueError(f"sentence_meaningful_noncorrelated sampled_pair_count must be 32; found {sampled_counts}")
    designed_ids = [row.get("designed_pair_id") for row in meaningful_noncorrelated_rows if row.get("designed_pair_id")]
    if designed_ids:
        raise ValueError("sentence_meaningful_noncorrelated must be sampled, not predefined as designed pairs")

    random_word_rows = rows_for_cohort(rows, "random_word", 32)
    require_unique([str(row.get("category")) for row in random_word_rows], "random_word categories")
    require_unique([str(row.get("text")) for row in random_word_rows], "random_word texts")

    validate_designed_pair_categories(
        rows,
        "word_correlated",
        16,
        correlated=True,
    )


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    out_path = Path(args.out)

    rows: list[dict[str, object]] = []

    # 64 random 100-word prompts sampled as category-disjoint pairs at analysis time.
    for category_name in RANDOM_100W_CATEGORIES:
        words = build_random_sentence_words(rng, category_name, 100)
        text = make_sentence_prompt(words)
        verify_word_count(text, 100)
        rows.append(
            make_prompt_row(
                text=text,
                cohort="random_100w",
                pair_group="sentence_100w_random",
                pair_family="sentence",
                pair_kind="random",
                pair_selection="sampled",
                sampled_pair_count=32,
                word_count=100,
                extra={
                    "category": category_name,
                    "theme": category_name,
                    "sample_constraint": "category_disjoint",
                },
            )
        )

    # 64 correlated 100-word prompts, arranged as 32 category-distinct pairs.
    for pair_idx in range(32):
        pair_id = f"sentence_100w_correlated_{pair_idx:02d}"
        category_name = category_for_pair(pair_idx, CORRELATED_100W_CATEGORIES)
        category_words = CATEGORY_WORDS[category_name]
        shared_words = rng.sample(category_words, k=min(6, len(category_words)))
        for item_idx in range(2):
            words = build_correlated_sentence_words(rng, category_name, 100, shared_words)
            rng.shuffle(words)
            text = make_sentence_prompt(words)
            verify_word_count(text, 100)
            rows.append(
                make_prompt_row(
                    text=text,
                    cohort="correlated_100w",
                    pair_group="sentence_100w_correlated",
                    pair_family="sentence",
                    pair_kind="correlated",
                    pair_selection="designed",
                    designed_pair_id=pair_id,
                    item_index_in_pair=item_idx,
                    word_count=100,
                    extra={
                        "category": category_name,
                        "pair_category": category_name,
                        "theme": category_name,
                        "shared_words": shared_words,
                    },
                )
            )

    # 128 meaningful sentence prompts: 32 designed correlated pairs plus 64 non-correlated
    # sentences that are sampled into category-disjoint pairs at analysis time.
    if len(MEANINGFUL_CORRELATED_SENTENCE_PAIRS) != len(MEANINGFUL_CORRELATED_SENTENCE_CATEGORIES):
        raise ValueError("Meaningful correlated sentence categories must align with sentence pairs")
    for pair_idx, (pair, category_name) in enumerate(
        zip(MEANINGFUL_CORRELATED_SENTENCE_PAIRS, MEANINGFUL_CORRELATED_SENTENCE_CATEGORIES, strict=True)
    ):
        pair_id = f"sentence_meaningful_correlated_{pair_idx:02d}"
        for item_idx, text in enumerate(pair):
            rows.append(
                make_prompt_row(
                    text=text,
                    cohort="meaningful_sentence_correlated",
                    pair_group="sentence_meaningful_correlated",
                    pair_family="sentence",
                    pair_kind="correlated",
                    pair_selection="designed",
                    designed_pair_id=pair_id,
                    item_index_in_pair=item_idx,
                    word_count=len(text.split()),
                    extra={
                        "category": category_name,
                        "pair_category": category_name,
                    },
                )
            )

    if len(MEANINGFUL_NONCORRELATED_SENTENCES) != len(MEANINGFUL_NONCORRELATED_SENTENCE_CATEGORY_NAMES):
        raise ValueError("Meaningful non-correlated sentence categories must align with sentences")
    for text, category_name in zip(
        MEANINGFUL_NONCORRELATED_SENTENCES,
        MEANINGFUL_NONCORRELATED_SENTENCE_CATEGORY_NAMES,
        strict=True,
    ):
        rows.append(
            make_prompt_row(
                text=text,
                cohort="meaningful_sentence_noncorrelated",
                pair_group="sentence_meaningful_noncorrelated",
                pair_family="sentence",
                pair_kind="noncorrelated",
                pair_selection="sampled",
                sampled_pair_count=32,
                word_count=len(text.split()),
                extra={
                    "category": category_name,
                    "sample_constraint": "category_disjoint",
                },
            )
        )

    # 32 random word prompts, one from each category, sampled as 16 disjoint pairs at analysis time.
    used_random_words: set[str] = set()
    for category_name in RANDOM_WORD_CATEGORIES:
        word = choose_category_word(rng, category_name, used_random_words)
        rows.append(
            make_prompt_row(
                text=word,
                cohort="random_word",
                pair_group="word_random",
                pair_family="word",
                pair_kind="random",
                pair_selection="sampled",
                sampled_pair_count=16,
                word_count=1,
                extra={
                    "category": category_name,
                    "sample_constraint": "category_disjoint",
                },
            )
        )

    for pair_idx, category_name in enumerate(CORRELATED_WORD_CATEGORIES):
        pair_id = f"word_correlated_{pair_idx:02d}"
        left, right = build_correlated_word_pair(category_name)
        for item_idx, word in enumerate([left, right]):
            rows.append(
                make_prompt_row(
                    text=word,
                    cohort="correlated_word",
                    pair_group="word_correlated",
                    pair_family="word",
                    pair_kind="correlated",
                    pair_selection="designed",
                    designed_pair_id=pair_id,
                    item_index_in_pair=item_idx,
                    word_count=1,
                    extra={
                        "category": category_name,
                        "pair_category": category_name,
                    },
                )
            )

    validate_generated_rows(rows)

    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    cohort_counts: dict[str, int] = {}
    for row in rows:
        cohort = str(row["cohort"])
        cohort_counts[cohort] = cohort_counts.get(cohort, 0) + 1

    print(f"wrote {len(rows)} prompts to {out_path}")
    print("cohorts", cohort_counts)


if __name__ == "__main__":
    main()
