#!/usr/bin/env python3
"""Build the anchor-v2 synthetic 320-prompt corpus."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MicroTopic:
    macro_domain: str
    micro_topic: str
    anchor: str
    near_anchor: str
    terms: tuple[str, ...]


MACRO_COMMON_TERMS: dict[str, tuple[str, ...]] = {
    "wild_ecosystems": ("field", "terrain", "habitat", "survey", "weather", "surface", "species", "ridge"),
    "mobility_infrastructure": ("passenger", "route", "signal", "schedule", "terminal", "operator", "platform", "traffic"),
    "laboratory_methods": ("sample", "protocol", "bench", "instrument", "measurement", "control", "reagent", "analysis"),
    "software_computation": ("runtime", "module", "process", "state", "trace", "cache", "request", "deployment"),
    "expressive_media": ("studio", "sequence", "practice", "composition", "audience", "frame", "gesture", "draft"),
    "civic_law_governance": ("hearing", "record", "review", "office", "document", "committee", "decision", "agenda"),
    "material_food_craft": ("workbench", "material", "tool", "finish", "batch", "surface", "pattern", "shop"),
    "finance_commerce": ("account", "price", "ledger", "client", "balance", "order", "settlement", "report"),
}


MICRO_TOPICS: tuple[MicroTopic, ...] = (
    MicroTopic("wild_ecosystems", "coral_reef", "coral", "reef", ("lagoon", "anemone", "parrotfish", "seagrass", "urchin", "tidepool", "sponge", "seabed")),
    MicroTopic("wild_ecosystems", "rainforest_canopy", "canopy", "jungle", ("orchid", "liana", "macaw", "humidity", "fern", "epiphyte", "trunk", "leaf")),
    MicroTopic("wild_ecosystems", "alpine_glacier", "glacier", "icefield", ("crevasse", "moraine", "snowpack", "summit", "firn", "icefall", "ridge", "altitude")),
    MicroTopic("wild_ecosystems", "desert_dune", "dune", "oasis", ("sand", "mirage", "cactus", "wadi", "sun", "scorpion", "dryness", "ridge")),
    MicroTopic("wild_ecosystems", "volcanic_crater", "lava", "caldera", ("ash", "basalt", "fumarole", "magma", "rim", "pumice", "eruption", "slope")),
    MicroTopic("wild_ecosystems", "thunderstorm_front", "lightning", "thunder", ("cloudburst", "gust", "barometer", "squall", "rainshaft", "hail", "front", "pressure")),
    MicroTopic("wild_ecosystems", "canyon_river", "canyon", "rapids", ("gorge", "sandstone", "current", "eddy", "cliff", "waterline", "basin", "channel")),
    MicroTopic("wild_ecosystems", "polar_tundra", "tundra", "permafrost", ("lichen", "ice", "caribou", "wind", "snowdrift", "moss", "frost", "horizon")),
    MicroTopic("mobility_infrastructure", "subway_platform", "subway", "turnstile", ("platform", "tunnel", "commuter", "station", "railcar", "metro", "arrival", "map")),
    MicroTopic("mobility_infrastructure", "airport_gate", "runway", "terminal", ("boarding", "jetway", "luggage", "tower", "airline", "taxiway", "departure", "hangar")),
    MicroTopic("mobility_infrastructure", "rail_yard", "locomotive", "freight", ("switch", "coupler", "track", "signal", "boxcar", "siding", "engineer", "brake")),
    MicroTopic("mobility_infrastructure", "highway_interchange", "freeway", "overpass", ("ramp", "lane", "merge", "asphalt", "signage", "median", "exit", "traffic")),
    MicroTopic("mobility_infrastructure", "bus_depot", "bus", "coach", ("depot", "driver", "fare", "timetable", "garage", "route", "seat", "dispatch")),
    MicroTopic("mobility_infrastructure", "bicycle_lane", "bicycle", "cycleway", ("pedal", "helmet", "saddle", "chain", "handlebar", "commuter", "lane", "brake")),
    MicroTopic("mobility_infrastructure", "tram_stop", "tram", "streetcar", ("stop", "overhead", "rail", "ticket", "downtown", "carriage", "bell", "loop")),
    MicroTopic("mobility_infrastructure", "container_yard", "container", "crane", ("stack", "chassis", "dock", "shipper", "manifest", "yard", "forklift", "seal")),
    MicroTopic("laboratory_methods", "chromatography_bench", "solvent", "column", ("eluent", "fraction", "vial", "peak", "pump", "gradient", "detector", "resin")),
    MicroTopic("laboratory_methods", "microscope_slide", "specimen", "slide", ("objective", "stain", "coverslip", "cell", "focus", "stage", "lens", "image")),
    MicroTopic("laboratory_methods", "cell_culture", "incubator", "culture", ("medium", "flask", "pipette", "sterility", "plate", "growth", "hood", "colonies")),
    MicroTopic("laboratory_methods", "dna_sequencing", "genome", "sequencer", ("primer", "read", "library", "barcode", "nucleotide", "adapter", "variant", "flowcell")),
    MicroTopic("laboratory_methods", "spectroscopy_laser", "laser", "spectrum", ("wavelength", "beam", "absorbance", "mirror", "detector", "sample", "peak", "calibration")),
    MicroTopic("laboratory_methods", "titration_station", "burette", "indicator", ("endpoint", "acid", "base", "flask", "drop", "solution", "molarity", "pipette")),
    MicroTopic("laboratory_methods", "cryogenic_freezer", "freezer", "nitrogen", ("vial", "rack", "dewar", "temperature", "storage", "frost", "label", "sample")),
    MicroTopic("laboratory_methods", "electrophoresis_gel", "gel", "ladder", ("lane", "band", "buffer", "agarose", "voltage", "well", "marker", "migration")),
    MicroTopic("software_computation", "compiler_pass", "parser", "optimizer", ("syntax", "token", "module", "instruction", "build", "diagnostic", "source", "stack")),
    MicroTopic("software_computation", "database_index", "index", "query", ("table", "join", "cursor", "row", "schema", "transaction", "cache", "lookup")),
    MicroTopic("software_computation", "network_packet", "packet", "router", ("socket", "latency", "header", "payload", "gateway", "protocol", "stream", "firewall")),
    MicroTopic("software_computation", "encryption_key", "cipher", "key", ("nonce", "hash", "signature", "secret", "token", "salt", "algorithm", "certificate")),
    MicroTopic("software_computation", "kubernetes_cluster", "pod", "cluster", ("node", "container", "scheduler", "service", "namespace", "replica", "ingress", "deployment")),
    MicroTopic("software_computation", "memory_allocator", "heap", "pointer", ("buffer", "malloc", "arena", "fragmentation", "address", "page", "object", "release")),
    MicroTopic("software_computation", "version_control", "commit", "branch", ("merge", "diff", "repository", "tag", "checkout", "history", "patch", "conflict")),
    MicroTopic("software_computation", "model_training", "gradient", "checkpoint", ("epoch", "batch", "loss", "optimizer", "tensor", "weight", "validation", "scheduler")),
    MicroTopic("expressive_media", "orchestra_rehearsal", "violin", "cello", ("conductor", "score", "tempo", "bow", "harmony", "section", "rehearsal", "phrase")),
    MicroTopic("expressive_media", "ballet_barre", "pirouette", "dancer", ("barre", "studio", "leap", "turnout", "mirror", "routine", "balance", "choreography")),
    MicroTopic("expressive_media", "theater_stage", "curtain", "stage", ("actor", "cue", "prop", "script", "spotlight", "audience", "scene", "backdrop")),
    MicroTopic("expressive_media", "film_editing", "montage", "footage", ("timeline", "clip", "splice", "audio", "sequence", "subtitle", "cutaway", "codec")),
    MicroTopic("expressive_media", "oil_painting", "canvas", "pigment", ("brush", "palette", "varnish", "easel", "portrait", "layer", "texture", "studio")),
    MicroTopic("expressive_media", "poetry_reading", "stanza", "verse", ("metaphor", "rhyme", "line", "cadence", "poet", "page", "recital", "image")),
    MicroTopic("expressive_media", "photo_darkroom", "aperture", "shutter", ("negative", "lens", "exposure", "developer", "print", "focus", "tripod", "contrast")),
    MicroTopic("expressive_media", "radio_studio", "microphone", "broadcast", ("mixer", "host", "signal", "segment", "headphones", "station", "voice", "script")),
    MicroTopic("civic_law_governance", "courtroom_trial", "verdict", "witness", ("judge", "jury", "attorney", "evidence", "testimony", "docket", "appeal", "clerk")),
    MicroTopic("civic_law_governance", "election_count", "ballot", "recount", ("precinct", "poll", "candidate", "tally", "observer", "machine", "turnout", "certificate")),
    MicroTopic("civic_law_governance", "city_budget", "budget", "council", ("appropriation", "mayor", "hearing", "department", "revenue", "agenda", "vote", "proposal")),
    MicroTopic("civic_law_governance", "zoning_permit", "permit", "ordinance", ("parcel", "variance", "hearing", "district", "planner", "notice", "setback", "application")),
    MicroTopic("civic_law_governance", "public_records", "dossier", "registry", ("filing", "clerk", "document", "request", "archive", "stamp", "index", "office")),
    MicroTopic("civic_law_governance", "legislative_debate", "statute", "amendment", ("bill", "speaker", "floor", "committee", "clause", "motion", "session", "vote")),
    MicroTopic("civic_law_governance", "treaty_table", "treaty", "delegate", ("summit", "accord", "envoy", "protocol", "border", "signature", "negotiation", "clause")),
    MicroTopic("civic_law_governance", "regulatory_inspection", "inspector", "compliance", ("audit", "standard", "violation", "checklist", "license", "agency", "report", "notice")),
    MicroTopic("material_food_craft", "bread_baking", "loaf", "dough", ("yeast", "flour", "oven", "crust", "starter", "knead", "tray", "butter")),
    MicroTopic("material_food_craft", "woodworking_jig", "chisel", "joinery", ("timber", "saw", "clamp", "dowel", "plane", "walnut", "bench", "grain")),
    MicroTopic("material_food_craft", "textile_loom", "loom", "shuttle", ("warp", "weft", "thread", "fiber", "dye", "selvage", "pattern", "spool")),
    MicroTopic("material_food_craft", "ceramic_glaze", "glaze", "kiln", ("clay", "wheel", "bowl", "firing", "slip", "porcelain", "tile", "surface")),
    MicroTopic("material_food_craft", "flower_arrangement", "bouquet", "florist", ("stem", "vase", "ribbon", "tulip", "greenery", "petal", "corsage", "wrapping")),
    MicroTopic("material_food_craft", "coffee_roast", "espresso", "roast", ("barista", "grinder", "crema", "bean", "kettle", "cup", "saucer", "counter")),
    MicroTopic("material_food_craft", "leather_stitching", "saddle", "stitch", ("hide", "awl", "strap", "seam", "wax", "needle", "buckle", "grain")),
    MicroTopic("material_food_craft", "glassblowing", "goblet", "furnace", ("molten", "pipe", "annealer", "flame", "blower", "rod", "vessel", "heat")),
    MicroTopic("finance_commerce", "equity_trading", "equity", "share", ("broker", "ticker", "portfolio", "dividend", "exchange", "order", "spread", "market")),
    MicroTopic("finance_commerce", "bank_loan", "loan", "collateral", ("interest", "credit", "underwriter", "principal", "borrower", "term", "approval", "bank")),
    MicroTopic("finance_commerce", "insurance_claim", "claim", "premium", ("policy", "adjuster", "coverage", "deductible", "damage", "payout", "risk", "form")),
    MicroTopic("finance_commerce", "retail_inventory", "inventory", "shelf", ("barcode", "warehouse", "stock", "checkout", "store", "shipment", "aisle", "restock")),
    MicroTopic("finance_commerce", "auction_catalog", "bid", "lot", ("auctioneer", "reserve", "buyer", "hammer", "catalog", "valuation", "gallery", "sale")),
    MicroTopic("finance_commerce", "payroll_ledger", "salary", "wage", ("hours", "timesheet", "employee", "deduction", "deposit", "benefit", "period", "payroll")),
    MicroTopic("finance_commerce", "commodity_exchange", "futures", "copper", ("contract", "delivery", "margin", "hedge", "barrel", "grain", "trader", "settlement")),
    MicroTopic("finance_commerce", "invoice_accounting", "invoice", "receipt", ("accounting", "vendor", "payment", "purchase", "balance", "due", "ledger", "statement")),
)

PAIR_GROUP_ORDER = [
    "sentence_100w_random",
    "sentence_100w_correlated",
    "sentence_meaningful_correlated",
    "sentence_meaningful_noncorrelated",
    "word_random",
    "word_correlated",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="prompt_suites/synthetic_prompt_suite_320_v2_anchor.jsonl")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def make_prompt_row(
    *,
    text: str,
    cohort: str,
    pair_group: str,
    pair_family: str,
    pair_kind: str,
    pair_selection: str,
    word_count: int,
    micro: MicroTopic,
    anchor: str,
    designed_pair_id: str | None = None,
    item_index_in_pair: int | None = None,
    sampled_pair_count: int | None = None,
    sample_constraint: str | None = None,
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
        "category": micro.micro_topic,
        "macro_domain": micro.macro_domain,
        "micro_topic": micro.micro_topic,
        "anchor": anchor,
        "prompt_version": "anchor_v2",
    }
    if designed_pair_id is not None:
        row["designed_pair_id"] = designed_pair_id
        row["pair_cluster_id"] = designed_pair_id
    if item_index_in_pair is not None:
        row["item_index_in_pair"] = item_index_in_pair
    if sampled_pair_count is not None:
        row["sampled_pair_count"] = sampled_pair_count
    if sample_constraint is not None:
        row["sample_constraint"] = sample_constraint
    if extra:
        row.update(extra)
    return row


def require_unique(values: list[str], label: str) -> None:
    counts = Counter(values)
    duplicates = sorted(value for value, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"{label} must be unique; duplicates: {', '.join(duplicates)}")


def topic_terms(micro: MicroTopic) -> list[str]:
    return list(dict.fromkeys([micro.anchor, micro.near_anchor, *MICRO_TOPICS_BY_NAME[micro.micro_topic].terms, *MACRO_COMMON_TERMS[micro.macro_domain]]))


def make_sentence_prompt(words: list[str]) -> str:
    pieces = []
    for start in range(0, len(words), 7):
        chunk = words[start : start + 7]
        pieces.append(" ".join(chunk).capitalize() + ".")
    return " ".join(pieces)


ANCHOR_CLOSERS = {
    "wild_ecosystems": "beside",
    "mobility_infrastructure": "toward",
    "laboratory_methods": "around",
    "software_computation": "through",
    "expressive_media": "with",
    "civic_law_governance": "under",
    "material_food_craft": "using",
    "finance_commerce": "against",
}


def make_anchor_prompt(words: list[str], anchor: str, total_words: int = 100) -> str:
    if len(anchor.split()) != 1:
        raise ValueError(f"Anchor must be a single whitespace-delimited word: {anchor}")
    body_word_count = total_words - 1
    if len(words) != body_word_count:
        raise ValueError(f"Expected {body_word_count} body words, found {len(words)}")
    text = f"{make_sentence_prompt(words)} {anchor}"
    actual = len(text.split())
    if actual != total_words:
        raise ValueError(f"Expected {total_words} words, found {actual}: {text}")
    return text


def random_100w_words(rng: random.Random, target: MicroTopic) -> list[str]:
    words = rng.choices(topic_terms(target), k=11)
    for macro_domain in MACRO_ORDER:
        macro_topics = TOPICS_BY_MACRO[macro_domain]
        chosen = rng.choice(macro_topics)
        words.extend(rng.choices(topic_terms(chosen), k=11))
    rng.shuffle(words)
    return words[:99]


def correlated_100w_words(rng: random.Random, micro: MicroTopic) -> list[str]:
    local_terms = topic_terms(micro)
    macro_terms = list(MACRO_COMMON_TERMS[micro.macro_domain])
    words = rng.choices(local_terms, k=75)
    words.extend(rng.choices(macro_terms, k=24))
    rng.shuffle(words)
    return words


def attach_anchor(text: str, micro: MicroTopic, anchor: str) -> str:
    clean_text = text.rstrip(".")
    return f"{clean_text} {ANCHOR_CLOSERS[micro.macro_domain]} {anchor}"


def meaningful_sentence(micro: MicroTopic, anchor: str, variant: int) -> str:
    terms = topic_terms(micro)
    macro_templates = {
        "wild_ecosystems": (
            "The field observer mapped the {t0} near the {t1} while {t2} marked the changing terrain.",
            "A second surveyor checked the {t1} beside the {t3} as the {t4} shifted across the habitat.",
        ),
        "mobility_infrastructure": (
            "The operations crew checked the {t0} beside the {t1} while passengers waited near the route display.",
            "A dispatcher watched the {t1} around the {t3} as the {t4} changed the schedule board.",
        ),
        "laboratory_methods": (
            "The technician prepared the {t0} near the {t1} while the control measurement stabilized on the bench.",
            "A researcher inspected the {t1} beside the {t3} as the {t4} confirmed the protocol result.",
        ),
        "software_computation": (
            "The engineer traced the {t0} through the {t1} while the runtime report highlighted the failing state.",
            "A developer inspected the {t1} beside the {t3} as the {t4} changed the diagnostic trace.",
        ),
        "expressive_media": (
            "The director adjusted the {t0} near the {t1} while the studio crew prepared the next sequence.",
            "A performer studied the {t1} beside the {t3} as the {t4} shaped the rehearsal draft.",
        ),
        "civic_law_governance": (
            "The clerk reviewed the {t0} beside the {t1} while the committee waited for the decision record.",
            "A legal aide checked the {t1} near the {t3} as the {t4} moved through the public agenda.",
        ),
        "material_food_craft": (
            "The craftsperson handled the {t0} near the {t1} while the workbench stayed ready for the next batch.",
            "An apprentice checked the {t1} beside the {t3} as the {t4} changed the surface finish.",
        ),
        "finance_commerce": (
            "The analyst reviewed the {t0} beside the {t1} while the client report updated the account balance.",
            "A manager checked the {t1} near the {t3} as the {t4} changed the settlement order.",
        ),
    }
    template = macro_templates[micro.macro_domain][variant]
    text = template.format(t0=terms[0], t1=terms[1], t2=terms[2], t3=terms[3], t4=terms[4])
    return attach_anchor(text, micro, anchor)


def noncorrelated_sentence(micro: MicroTopic) -> str:
    terms = topic_terms(micro)
    macro_templates = {
        "wild_ecosystems": "The field notebook described {t5} and {t6} around the {t7} after the morning survey crossed rough terrain.",
        "mobility_infrastructure": "The route supervisor logged {t5} and {t6} near the {t7} before the afternoon traffic report changed.",
        "laboratory_methods": "The lab assistant recorded {t5} and {t6} from the {t7} before storing the control sheet.",
        "software_computation": "The build monitor flagged {t5} and {t6} inside the {t7} before the deployment review started.",
        "expressive_media": "The studio notes mentioned {t5} and {t6} beside the {t7} before the final rehearsal began.",
        "civic_law_governance": "The public file listed {t5} and {t6} near the {t7} before the review office closed.",
        "material_food_craft": "The workshop log tracked {t5} and {t6} beside the {t7} before the next material batch arrived.",
        "finance_commerce": "The account memo compared {t5} and {t6} beside the {t7} before the settlement report printed.",
    }
    text = macro_templates[micro.macro_domain].format(
        t5=terms[5],
        t6=terms[6],
        t7=terms[7],
    )
    return attach_anchor(text, micro, micro.anchor)


def correlated_microtopics() -> list[MicroTopic]:
    selected: list[MicroTopic] = []
    for macro_domain in MACRO_ORDER:
        selected.extend(TOPICS_BY_MACRO[macro_domain][:4])
    return selected


def word_random_microtopics() -> list[MicroTopic]:
    selected: list[MicroTopic] = []
    for macro_domain in MACRO_ORDER:
        topics = TOPICS_BY_MACRO[macro_domain]
        selected.extend([topics[0], topics[2], topics[4], topics[6]])
    return selected


def word_correlated_microtopics() -> list[MicroTopic]:
    selected: list[MicroTopic] = []
    for macro_domain in MACRO_ORDER:
        topics = TOPICS_BY_MACRO[macro_domain]
        selected.extend([topics[1], topics[3]])
    return selected


def validate_taxonomy() -> None:
    if len(MICRO_TOPICS) != 64:
        raise ValueError(f"Expected 64 microtopics, found {len(MICRO_TOPICS)}")
    require_unique([topic.micro_topic for topic in MICRO_TOPICS], "microtopics")
    require_unique([topic.anchor for topic in MICRO_TOPICS], "anchors")
    require_unique([topic.near_anchor for topic in MICRO_TOPICS], "near anchors")
    overlap = sorted({topic.anchor for topic in MICRO_TOPICS} & {topic.near_anchor for topic in MICRO_TOPICS})
    if overlap:
        raise ValueError(f"Anchor/near-anchor overlap is not allowed: {overlap}")
    macro_counts = Counter(topic.macro_domain for topic in MICRO_TOPICS)
    if set(macro_counts.values()) != {8}:
        raise ValueError(f"Expected 8 microtopics per macro: {dict(macro_counts)}")


def validate_rows(rows: list[dict[str, object]]) -> None:
    if len(rows) != 320:
        raise ValueError(f"Expected 320 rows, found {len(rows)}")
    require_unique([str(row["text"]) for row in rows], "prompt texts")

    cohort_counts = Counter(str(row["cohort"]) for row in rows)
    expected = {
        "random_100w": 64,
        "correlated_100w": 64,
        "meaningful_sentence_correlated": 64,
        "meaningful_sentence_noncorrelated": 64,
        "random_word": 32,
        "correlated_word": 32,
    }
    if dict(cohort_counts) != expected:
        raise ValueError(f"Unexpected cohort counts: {dict(cohort_counts)}")

    random_groups = ["sentence_100w_random", "sentence_meaningful_noncorrelated", "word_random"]
    for group in random_groups:
        group_rows = [row for row in rows if row["pair_group"] == group]
        constraints = {str(row.get("sample_constraint")) for row in group_rows}
        if constraints != {"macro_disjoint"}:
            raise ValueError(f"{group} must use macro_disjoint sampling; found {constraints}")

    for group in ["sentence_100w_random", "sentence_meaningful_noncorrelated"]:
        group_rows = [row for row in rows if row["pair_group"] == group]
        require_unique([str(row["micro_topic"]) for row in group_rows], f"{group} microtopics")

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if row.get("designed_pair_id"):
            grouped[str(row["designed_pair_id"])].append(row)
    for pair_id, pair_rows in grouped.items():
        if len(pair_rows) != 2:
            raise ValueError(f"{pair_id} expected 2 rows, found {len(pair_rows)}")
        macros = {str(row["macro_domain"]) for row in pair_rows}
        micros = {str(row["micro_topic"]) for row in pair_rows}
        anchors = {str(row["anchor"]) for row in pair_rows}
        if len(macros) != 1 or len(micros) != 1 or len(anchors) != 2:
            raise ValueError(f"{pair_id} is not a tight correlated pair")


def build_rows(seed: int) -> list[dict[str, object]]:
    validate_taxonomy()
    rng = random.Random(seed)
    rows: list[dict[str, object]] = []

    for micro in MICRO_TOPICS:
        text = make_anchor_prompt(random_100w_words(rng, micro), micro.anchor)
        rows.append(
            make_prompt_row(
                text=text,
                cohort="random_100w",
                pair_group="sentence_100w_random",
                pair_family="sentence",
                pair_kind="random",
                pair_selection="sampled",
                sampled_pair_count=32,
                sample_constraint="macro_disjoint",
                word_count=100,
                micro=micro,
                anchor=micro.anchor,
            )
        )

    for pair_idx, micro in enumerate(correlated_microtopics()):
        pair_id = f"sentence_100w_correlated_anchor_v2_{pair_idx:02d}"
        base_words = correlated_100w_words(rng, micro)
        for item_idx, anchor in enumerate([micro.anchor, micro.near_anchor]):
            words = list(base_words)
            words[item_idx] = anchor
            text = make_anchor_prompt(words, anchor)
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
                    micro=micro,
                    anchor=anchor,
                    extra={"pair_category": micro.micro_topic},
                )
            )

    for pair_idx, micro in enumerate(correlated_microtopics()):
        pair_id = f"sentence_meaningful_correlated_anchor_v2_{pair_idx:02d}"
        for item_idx, anchor in enumerate([micro.anchor, micro.near_anchor]):
            text = meaningful_sentence(micro, anchor, item_idx)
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
                    micro=micro,
                    anchor=anchor,
                    extra={"pair_category": micro.micro_topic},
                )
            )

    for micro in MICRO_TOPICS:
        text = noncorrelated_sentence(micro)
        rows.append(
            make_prompt_row(
                text=text,
                cohort="meaningful_sentence_noncorrelated",
                pair_group="sentence_meaningful_noncorrelated",
                pair_family="sentence",
                pair_kind="noncorrelated",
                pair_selection="sampled",
                sampled_pair_count=32,
                sample_constraint="macro_disjoint",
                word_count=len(text.split()),
                micro=micro,
                anchor=micro.anchor,
            )
        )

    for micro in word_random_microtopics():
        text = micro.anchor
        rows.append(
            make_prompt_row(
                text=text,
                cohort="random_word",
                pair_group="word_random",
                pair_family="word",
                pair_kind="random",
                pair_selection="sampled",
                sampled_pair_count=16,
                sample_constraint="macro_disjoint",
                word_count=len(text.split()),
                micro=micro,
                anchor=micro.anchor,
            )
        )

    for pair_idx, micro in enumerate(word_correlated_microtopics()):
        pair_id = f"word_correlated_anchor_v2_{pair_idx:02d}"
        for item_idx, anchor in enumerate([micro.anchor, micro.near_anchor]):
            text = anchor
            rows.append(
                make_prompt_row(
                    text=text,
                    cohort="correlated_word",
                    pair_group="word_correlated",
                    pair_family="word",
                    pair_kind="correlated",
                    pair_selection="designed",
                    designed_pair_id=pair_id,
                    item_index_in_pair=item_idx,
                    word_count=len(text.split()),
                    micro=micro,
                    anchor=anchor,
                    extra={"pair_category": micro.micro_topic},
                )
            )

    validate_rows(rows)
    return rows


TOPICS_BY_MACRO: dict[str, list[MicroTopic]] = defaultdict(list)
for topic in MICRO_TOPICS:
    TOPICS_BY_MACRO[topic.macro_domain].append(topic)
MACRO_ORDER = list(MACRO_COMMON_TERMS)
MICRO_TOPICS_BY_NAME = {topic.micro_topic: topic for topic in MICRO_TOPICS}


def main() -> None:
    args = parse_args()
    rows = build_rows(args.seed)
    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"wrote {len(rows)} prompts to {out_path}")
    print("cohorts", dict(Counter(str(row["cohort"]) for row in rows)))
    print("macros", dict(Counter(str(row["macro_domain"]) for row in rows)))


if __name__ == "__main__":
    main()
