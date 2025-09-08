# data/datasets.py
from __future__ import annotations
from typing import List, Optional, Tuple
import re


def load_dataset(
        *,
        target_size: int = 15000,
        min_zipf: float = 3.6,  # raise (e.g., 3.8–4.0) for even simpler/commoner words
        max_len: int = 15,
        blacklist: Optional[set[str]] = None,
        include_animals: bool = True,
        include_structures: bool = True,
) -> List[str]:
    """
    Return ~target_size simple, concrete, visualizable ONE-WORD nouns.
    Enforces:
      - only letters a–z (lowercase), no hyphens
      - 3..max_len chars (default 15)
      - singular base forms (no plurals)
      - excludes proper-noun senses (countries, continents, cities, brands, people)
      - excludes abstract/role/generic bucket terms (e.g., product, member, color, rock)
      - keeps only sufficiently common words via Zipf frequency

    Requires: nltk (wordnet), wordfreq
      pip install nltk wordfreq
      python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
    """
    # --- deps ---
    try:
        from nltk.corpus import wordnet as wn
        from nltk.stem import WordNetLemmatizer
    except Exception:
        import nltk
        nltk.download("wordnet");
        nltk.download("omw-1.4")
        from nltk.corpus import wordnet as wn  # type: ignore
        from nltk.stem import WordNetLemmatizer  # type: ignore
    try:
        from wordfreq import zipf_frequency
    except Exception as e:
        raise RuntimeError("Please install wordfreq: pip install wordfreq") from e

    blacklist = {t.lower() for t in (blacklist or set())}
    lemm = WordNetLemmatizer()

    # keep concrete “thing” domains
    allow_lex = {
        "noun.object", "noun.artifact", "noun.food", "noun.plant"
    }
    if include_animals:
        allow_lex.add("noun.animal")
    if include_structures:
        allow_lex.add("noun.artifact")  # tools/vehicles/structures live here

    # forbid abstract/relational/people/org domains
    forbid_lex = {
        "noun.person", "noun.group", "noun.communication", "noun.cognition",
        "noun.possession", "noun.attribute", "noun.act", "noun.time",
        "noun.quantity", "noun.relation", "noun.state", "noun.phenomenon", "noun.shape",
        "noun.body",  # optional: drop body parts to avoid very generic items like 'ear'
        "noun.substance"  # drop generic materials (rock, steel, water) per your examples
    }

    token_pat = re.compile(r"^[a-z]+$")  # ONE word, letters only
    latin_like = re.compile(r"(idae|ales|acea|iformes|phoran|phora|phyta|mycetes)\b")
    agent_suffixes = ("er", "or", "ist", "ian", "ant", "ent")  # distributor/manager/etc.

    # too-generic / non-visual bucket (tweak anytime)
    generic_ban = {
        "product", "member", "share", "total", "substrate", "item", "unit", "amount",
        "device", "instrumentality", "implement", "object", "thing", "case", "advance",
        "part", "portion", "area", "region", "sector", "system", "component", "color", "colour",
        "rock", "steel", "metal", "plastic", "water", "liquid", "gas", "earth", "ground", "soil",
        "poster", "permit", "style", "crown", "top", "card", "stock", "stocks", "china", "asia", "guinea"
    }
    # add any one-offs you disliked earlier:
    generic_ban |= {"actinopod"}

    def norm(s: str) -> str:
        return s.strip().lower().replace("_", " ")

    def ok_surface(w: str) -> bool:
        if len(w) < 4 or len(w) > max_len:
            return False
        if not token_pat.match(w):  # ensures ONE token, letters only (no spaces/hyphens/digits)
            return False
        if w in generic_ban or w in blacklist:
            return False
        if latin_like.search(w):
            return False
        return True

    def is_proper_noun_synset(syn) -> bool:
        # WordNet marks instances (proper nouns) via instance_hypernyms (e.g., Asia.n.01)
        return bool(syn.instance_hypernyms())

    def has_sufficient_depth(syn) -> bool:
        # exclude ultra-generic category heads
        try:
            depths = [len(p) for p in syn.hypernym_paths()]
            return max(depths) >= 4
        except Exception:
            return False

    def geo_instance(syn) -> bool:
        # exclude if the instance rolls up to country/city/continent
        try:
            for inst in syn.instance_hypernyms():
                for h in inst.closure(lambda s: s.hypernyms()):
                    if h.name() in {"country.n.02", "city.n.01", "continent.n.01", "nation.n.02", "state.n.02"}:
                        return True
        except Exception:
            pass
        return False

    kept: dict[str, float] = {}  # term -> best zipf

    for syn in wn.all_synsets(pos="n"):
        lex = syn.lexname()
        if lex in forbid_lex or lex not in allow_lex:
            continue
        if is_proper_noun_synset(syn) or geo_instance(syn):
            continue
        if not has_sufficient_depth(syn):
            continue

        for lem in syn.lemmas():
            w = norm(lem.name())
            # singular-only: drop plurals; keep lemma form
            base = lemm.lemmatize(w, 'n')
            if base != w:
                continue

            if not ok_surface(w):
                continue

            # agent-like endings are often roles; only keep if some noun sense is clearly concrete
            if w.endswith(agent_suffixes):
                syns = wn.synsets(w, pos="n")
                if not syns:
                    continue
                if all(s.lexname() in forbid_lex for s in syns):
                    continue
                if not any((s.lexname() in allow_lex) and not is_proper_noun_synset(s) for s in syns):
                    continue

            # frequency filter → prefer common/simple words
            z = zipf_frequency(w, "en")
            if z < min_zipf:
                continue

            prev = kept.get(w)
            if prev is None or z > prev:
                kept[w] = z

    # rank by frequency and cap
    terms_scored: List[Tuple[str, float]] = sorted(kept.items(), key=lambda kv: (-kv[1], kv[0]))
    if target_size and len(terms_scored) > target_size:
        terms_scored = terms_scored[:target_size]

    return [t for t, _ in terms_scored]
