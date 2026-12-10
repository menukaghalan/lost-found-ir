"""
Synthetic-but-realistic WMU Lost-and-Found dataset generator.

Produces
  data/found_items.csv   -> the document collection (what finders turn in); held_at, the desk where the item
                            is kept, is a separate field and is NOT part of the text
  data/lost_reports.csv  -> the queries (what owners report)
  data/qrels.csv         -> graded relevance labels
  data/trec/             -> same data in TREC format (topics / qrels / docs) for Terrier / PyTerrier

Design idea: the OWNER and the FINDER describe the same object in different
vocabularies.  Owners know the brand, exact colour and where they *think* they
lost it; finders use generic words ("dark bag"), often skip the brand, misspell
it, and record the building where they picked it up or turned it in.

Relevance grades
  2 = true match (the exact item the owner lost)
  1 = plausible candidate (same item type AND same colour family AND found within
      -1..+5 days of the loss) -- what a staff member would still want to check
  0 = everything else
"""
import csv, json, os, random
from datetime import date, timedelta

SEED = 42
N_QUERIES = 400          # lost reports, each has exactly one true match
N_DISTRACTORS = 1600     # extra found items that belong to nobody in the query set
SEMESTER_START = date(2026, 9, 1)
SEMESTER_DAYS = 75

# ---------------------------------------------------------------------------
# Vocabulary.  "owner" words are how people describe their own item;
# "finder" words are how a stranger describes it.  Several finder variants are
# deliberately NOT in the attribute-aware tokenizer lexicon (held-out vocabulary)
# so the evaluation is not rigged in its favour.
# ---------------------------------------------------------------------------
ITEMS = {
    "backpack":   dict(owner=["backpack", "book bag", "school bag"],
                       finder=["bag", "backpack", "rucksack", "knapsack", "laptop bag", "black bag"],
                       brands=["JanSport", "North Face", "Herschel", "Nike", "Adidas", "Under Armour"],
                       colors=["black", "navy", "gray", "red", "green", "blue", "pink"],
                       details=["laptop inside", "keychain on the zipper", "notebooks in the front pocket",
                                "water bottle in the side pocket", "WMU patch on the front", "broken zipper on one side"]),
    "laptop":     dict(owner=["laptop", "MacBook", "computer"],
                       finder=["laptop", "computer", "notebook computer", "pc"],
                       brands=["Apple", "Dell", "HP", "Lenovo", "Asus"],
                       colors=["silver", "gray", "black"],
                       details=["stickers on the lid", "cracked corner", "in a gray sleeve", "WMU sticker on the lid"]),
    "phone":      dict(owner=["phone", "iPhone", "cell phone"],
                       finder=["cell phone", "smartphone", "mobile phone", "phone", "cellphone"],
                       brands=["Apple", "Samsung", "Google Pixel", "Motorola"],
                       colors=["black", "blue", "pink", "white", "purple", "green"],
                       details=["cracked screen", "clear case", "case with stickers", "popsocket on the back",
                                "wallet case with cards"]),
    "water_bottle": dict(owner=["water bottle", "bottle"],
                       finder=["bottle", "water bottle", "tumbler", "flask", "insulated bottle"],
                       brands=["Hydro Flask", "Yeti", "Stanley", "Nalgene", "Owala"],
                       colors=["blue", "green", "pink", "white", "black", "purple", "yellow"],
                       details=["covered in stickers", "dent on the bottom", "straw lid", "name written on tape"]),
    "wallet":     dict(owner=["wallet"],
                       finder=["wallet", "billfold", "card holder", "purse"],
                       brands=["Fossil", "Coach", "Michael Kors", "Kate Spade"],
                       colors=["brown", "black", "red", "pink"],
                       details=["Bronco card inside", "driver license inside", "zipper coin pocket", "leather, worn edges"]),
    "keys":       dict(owner=["keys", "key ring", "car keys"],
                       finder=["keys", "keychain", "set of keys", "key fob", "key ring"],
                       brands=["Toyota", "Honda", "Ford", "Chevy"],
                       colors=["silver", "black", "yellow"],
                       details=["on a WMU lanyard", "bottle opener keychain", "dorm key and car fob", "three keys"]),
    "headphones": dict(owner=["headphones", "AirPods", "earbuds"],
                       finder=["earbuds", "headphones", "earphones", "headset", "earbud case"],
                       brands=["Apple", "Beats", "Sony", "Bose", "JBL"],
                       colors=["white", "black", "gray", "blue"],
                       details=["in a charging case", "case has a silicone cover", "left earbud only", "over-ear"]),
    "jacket":     dict(owner=["jacket", "coat", "winter coat"],
                       finder=["coat", "jacket", "windbreaker", "parka", "rain jacket"],
                       brands=["North Face", "Columbia", "Patagonia", "Carhartt"],
                       colors=["black", "navy", "green", "red", "gray", "brown"],
                       details=["gloves in the pocket", "hood is detachable", "size medium", "zip pocket on the sleeve"]),
    "hoodie":     dict(owner=["hoodie", "sweatshirt"],
                       finder=["sweatshirt", "hooded sweatshirt", "hoodie", "pullover", "sweater"],
                       brands=["Nike", "Champion", "WMU Broncos", "Adidas"],
                       colors=["gray", "black", "yellow", "brown", "white", "navy"],
                       details=["WMU logo on the front", "size large", "paint stain on the sleeve", "Broncos print"]),
    "umbrella":   dict(owner=["umbrella"],
                       finder=["umbrella", "compact umbrella", "brolly"],
                       brands=["Totes", "Repel"],
                       colors=["black", "navy", "red", "yellow"],
                       details=["one bent spoke", "wooden handle", "folding", "auto-open button"]),
    "calculator": dict(owner=["calculator", "graphing calculator"],
                       finder=["calculator", "graphing calculator", "scientific calculator"],
                       brands=["Texas Instruments", "Casio", "HP"],
                       colors=["black", "blue", "gray"],
                       details=["name scratched on the back", "slide cover", "TI-84 Plus", "missing battery cover"]),
    "glasses":    dict(owner=["glasses", "eyeglasses", "prescription glasses"],
                       finder=["glasses", "eyeglasses", "spectacles", "eyewear", "glasses case"],
                       brands=["Ray-Ban", "Warby Parker", "Oakley"],
                       colors=["black", "brown", "silver", "red"],
                       details=["in a hard case", "round frames", "tortoise shell frames", "thin metal frames"]),
    "id_card":    dict(owner=["Bronco card", "student ID", "ID card"],
                       finder=["ID", "student ID card", "Bronco card", "id badge", "card"],
                       brands=["WMU"],
                       colors=["white", "yellow"],
                       details=["in a lanyard sleeve", "photo is faded", "attached to a key ring", "in a clear holder"]),
    "notebook":   dict(owner=["notebook", "binder"],
                       finder=["notebook", "binder", "folder", "spiral notebook", "composition book"],
                       brands=["Five Star", "Moleskine", "Mead"],
                       colors=["red", "blue", "green", "black", "purple", "yellow"],
                       details=["CS 5950 notes inside", "calculus homework inside", "name on the cover", "torn cover"]),
    "charger":    dict(owner=["charger", "laptop charger", "phone charger"],
                       finder=["charger", "charging cable", "power adapter", "cable", "power brick"],
                       brands=["Apple", "Anker", "Dell", "Samsung"],
                       colors=["white", "black"],
                       details=["USB-C", "frayed cable end", "wrapped with tape", "long cord"]),
    "tablet":     dict(owner=["iPad", "tablet"],
                       finder=["tablet", "iPad", "ipad"],
                       brands=["Apple", "Samsung", "Amazon Fire"],
                       colors=["silver", "gray", "black", "pink"],
                       details=["keyboard case", "Apple Pencil attached", "cracked screen protector", "folio cover"]),
    "watch":      dict(owner=["watch", "smartwatch", "Apple Watch"],
                       finder=["watch", "wristwatch", "smart watch", "fitness tracker"],
                       brands=["Apple", "Fitbit", "Garmin", "Casio"],
                       colors=["black", "silver", "pink", "white"],
                       details=["sport band", "scratched face", "leather strap", "metal band"]),
    "gloves":     dict(owner=["gloves"],
                       finder=["gloves", "mittens", "pair of gloves", "glove"],
                       brands=["North Face", "Under Armour", "Columbia"],
                       colors=["black", "gray", "navy", "red"],
                       details=["touchscreen fingertips", "fleece lined", "only the left glove", "knit"]),
}

# colour family -> (owner words, finder words).  Finders are vaguer.
COLORS = {
    "black":  (["black"], ["black", "dark", "dark colored", "jet black", "blk"]),
    "navy":   (["navy blue", "navy"], ["dark blue", "navy", "blue", "dark"]),
    "blue":   (["blue", "light blue", "royal blue"], ["blue", "light blue", "teal", "sky blue"]),
    "gray":   (["gray", "grey"], ["gray", "grey", "charcoal", "heather gray", "silver"]),
    "silver": (["silver", "space gray"], ["silver", "gray", "metallic", "grey"]),
    "red":    (["red", "maroon"], ["red", "maroon", "burgundy", "dark red"]),
    "green":  (["green", "olive", "forest green"], ["green", "olive", "dark green", "army green"]),
    "white":  (["white"], ["white", "off-white", "cream", "light colored"]),
    "brown":  (["brown", "tan"], ["brown", "tan", "khaki", "beige", "camel"]),
    "pink":   (["pink"], ["pink", "rose", "light pink", "magenta"]),
    "purple": (["purple"], ["purple", "lavender", "violet"]),
    "yellow": (["yellow", "gold"], ["yellow", "gold", "mustard"]),
}

BRAND_VARIANTS = {   # finder spellings of brands
    "North Face": ["North Face", "The North Face", "northface", "TNF", "north face"],
    "JanSport": ["JanSport", "Jansport", "jan sport"],
    "Hydro Flask": ["Hydro Flask", "Hydroflask", "hydro flask", "HydroFlask"],
    "Texas Instruments": ["TI-84", "TI 84", "Texas Instruments", "TI"],
    "Under Armour": ["Under Armour", "UnderArmour", "under armor", "UA"],
    "Ray-Ban": ["Ray-Ban", "RayBan", "rayban"],
    "Michael Kors": ["Michael Kors", "MK", "michael kors"],
    "Google Pixel": ["Pixel", "Google Pixel", "google"],
    "WMU Broncos": ["WMU", "Broncos", "Western Michigan"],
}

# campus locations: canonical id -> surface forms
LOCATIONS = {
    "waldo":     ["Waldo Library", "the library", "main library", "Waldo", "library"],
    "bernhard":  ["Bernhard Center", "the Bernhard", "student center", "Bernhard food court", "student union"],
    "floyd":     ["Floyd Hall", "engineering building", "CEAS building", "Parkview campus", "engineering college"],
    "schneider": ["Schneider Hall", "business building", "Haworth College of Business", "Schneider"],
    "sangren":   ["Sangren Hall", "Sangren", "education building"],
    "src":       ["Student Recreation Center", "rec center", "the gym", "SRC", "recreation center"],
    "miller":    ["Miller Auditorium", "Miller", "the auditorium"],
    "dunbar":    ["Dunbar Hall", "Dunbar"],
    "rood":      ["Rood Hall", "Rood", "math building"],
    "wood":      ["Wood Hall", "Wood", "biology building"],
    "chem":      ["Chemistry Building", "chem building", "chemistry"],
    "valley":    ["Valley Dining Center", "Valley dining hall", "dining hall", "Valley"],
    "bus":       ["Bronco Transit bus", "campus bus", "bus stop", "bus"],
    "kohrman":   ["Kohrman Hall", "Kohrman", "art building"],
}
# neighbouring buildings (finders often turn things in at a nearby desk)
NEARBY = {
    "waldo": ["bernhard", "sangren", "wood"], "bernhard": ["waldo", "miller", "valley"],
    "floyd": ["schneider", "bus"], "schneider": ["floyd", "bus"], "sangren": ["waldo", "wood", "rood"],
    "src": ["valley", "bus"], "miller": ["bernhard", "dunbar"], "dunbar": ["miller", "kohrman"],
    "rood": ["sangren", "wood", "chem"], "wood": ["rood", "sangren", "chem"], "chem": ["wood", "rood"],
    "valley": ["src", "bernhard"], "bus": ["floyd", "bernhard", "src"], "kohrman": ["dunbar", "sangren"],
}
SPOTS = ["2nd floor", "3rd floor", "a study room", "the lobby", "near the elevators", "a classroom",
         "the restroom", "the computer lab", "a lecture hall", "the hallway", "the front desk", "a table by the window"]
# Where a found item is held.  Kept out of the finder's text: the desk says where the item was turned in, not
# where it was found, and its words ("Waldo circulation desk", "WMU Public Safety") would otherwise be read as a
# place or a brand by the tokenizer.  The app stores it in its own column (items.dropoff).
DESKS = ["Bernhard Center info desk", "Waldo circulation desk", "Floyd Hall main office", "WMU Public Safety",
         "SRC front desk", "Building custodian"]


def fmt_date(d, rng):
    # no "%-d": that flag is glibc-only and raises ValueError on Windows
    styles = [d.strftime("%m/%d"), f"{d:%b} {d.day}", f"{d:%B} {d.day}",
              f"{d.month}/{d.day}/{d.year}", f"{d:%A %b} {d.day}"]
    return rng.choice(styles)


def typo(word, rng):
    if len(word) < 5:
        return word
    i = rng.randrange(1, len(word) - 1)
    op = rng.choice(["drop", "swap", "dup"])
    if op == "drop":
        return word[:i] + word[i + 1:]
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    return word[:i] + word[i] + word[i:]


def maybe_typo(text, rng, p):
    if rng.random() > p:
        return text
    words = text.split()
    j = rng.randrange(len(words))
    words[j] = typo(words[j], rng)
    return " ".join(words)


def make_item(rng, itype=None):
    itype = itype or rng.choice(list(ITEMS))
    spec = ITEMS[itype]
    return dict(type=itype, color=rng.choice(spec["colors"]), brand=rng.choice(spec["brands"]),
                detail=rng.choice(spec["details"]), loc=rng.choice(list(LOCATIONS)),
                spot=rng.choice(SPOTS))


def owner_text(item, lost_date, rng):
    spec = ITEMS[item["type"]]
    t = rng.choice(spec["owner"])
    c = rng.choice(COLORS[item["color"]][0])
    loc = rng.choice(LOCATIONS[item["loc"]])
    when = fmt_date(lost_date, rng)
    brand = item["brand"]
    templates = [
        f"Lost my {c} {brand} {t} at {loc} on {when}. Detail: {item['detail']}.",
        f"I think I left my {c} {t} in {item['spot']} of {loc} around {when}. It's a {brand} ({item['detail']}).",
        f"Missing {c} {brand} {t}, last seen {loc} ({item['spot']}) on {when}. Identifying detail: {item['detail']}.",
        f"Please help! Lost a {t} - {c}, {brand} brand - somewhere around {loc} on {when}. {item['detail'].capitalize()}.",
        f"{c.capitalize()} {t} lost {when} near {loc}. Brand {brand}. {item['detail'].capitalize()}.",
    ]
    return maybe_typo(rng.choice(templates), rng, 0.10)


def finder_text(item, found_date, rng, true_loc=True):
    """Return (text, held_at): the finder's description and the desk the item was handed to."""
    spec = ITEMS[item["type"]]
    t = rng.choice(spec["finder"])
    c = rng.choice(COLORS[item["color"]][1])
    loc_id = item["loc"] if true_loc else rng.choice(NEARBY[item["loc"]])
    loc = rng.choice(LOCATIONS[loc_id])
    when = fmt_date(found_date, rng)
    parts = []
    lead = rng.choice([f"Found a {c} {t} in {loc}", f"{c.capitalize()} {t} found at {loc}",
                       f"Picked up {c} {t} near {loc}", f"Turned in: {c} {t}, {loc}",
                       f"A {c} {t} was left in {rng.choice(SPOTS)} at {loc}"])
    parts.append(lead + f" on {when}.")
    if rng.random() < 0.55:   # finders often do not know / notice the brand
        b = rng.choice(BRAND_VARIANTS.get(item["brand"], [item["brand"], item["brand"].lower()]))
        parts.append(rng.choice([f"Looks like a {b}.", f"Brand: {b}.", f"Says {b} on it."]))
    if rng.random() < 0.50:
        parts.append(rng.choice([f"Detail: {item['detail']}.", f"Noticed: {item['detail']}."]))
    held_at = rng.choice(DESKS)
    return maybe_typo(" ".join(parts), rng, 0.10), held_at


def generate(out_dir=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"), seed=SEED):
    rng = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    found, lost = [], []

    # 1) true pairs
    for q in range(N_QUERIES):
        item = make_item(rng)
        lost_d = SEMESTER_START + timedelta(days=rng.randrange(SEMESTER_DAYS))
        found_d = lost_d + timedelta(days=rng.choice([0, 0, 0, 1, 1, 2, 3, 5]))
        same_loc = rng.random() > 0.30            # 30% recorded at a nearby building
        lost.append(dict(qid=f"L{q:03d}", text=owner_text(item, lost_d, rng), date=lost_d.isoformat(),
                         type=item["type"], color=item["color"], brand=item["brand"], loc=item["loc"]))
        text, held = finder_text(item, found_d, rng, same_loc)
        found.append(dict(docno=None, text=text, held_at=held, date=found_d.isoformat(), type=item["type"], color=item["color"], brand=item["brand"],
                          loc=item["loc"] if same_loc else "nearby", owner_qid=f"L{q:03d}"))

    # 2) distractors -- half are "hard negatives": same type as some query, often same colour
    for _ in range(N_DISTRACTORS):
        if rng.random() < 0.5:
            src = rng.choice(lost)
            item = make_item(rng, src["type"])
            if rng.random() < 0.5:
                item["color"] = src["color"]
        else:
            item = make_item(rng)
        found_d = SEMESTER_START + timedelta(days=rng.randrange(SEMESTER_DAYS + 5))
        text, held = finder_text(item, found_d, rng, True)
        found.append(dict(docno=None, text=text, held_at=held, date=found_d.isoformat(), type=item["type"], color=item["color"], brand=item["brand"], loc=item["loc"], owner_qid=""))

    rng.shuffle(found)
    for i, f in enumerate(found):
        f["docno"] = f"F{i:04d}"

    # 3) graded qrels
    qrels = []
    for q in lost:
        ld = date.fromisoformat(q["date"])
        for f in found:
            fd = date.fromisoformat(f["date"])
            if f["owner_qid"] == q["qid"]:
                g = 2
            elif f["type"] == q["type"] and f["color"] == q["color"] and -1 <= (fd - ld).days <= 5:
                g = 1
            else:
                continue
            qrels.append(dict(qid=q["qid"], docno=f["docno"], grade=g))

    def dump(name, rows, cols):
        with open(os.path.join(out_dir, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in cols})

    dump("found_items.csv", found, ["docno", "date", "text", "held_at", "type", "color", "brand", "loc", "owner_qid"])
    dump("lost_reports.csv", lost, ["qid", "date", "text", "type", "color", "brand", "loc"])
    dump("qrels.csv", qrels, ["qid", "docno", "grade"])

    # TREC-format export so the same collection can be loaded into Terrier / PyTerrier
    trec = os.path.join(out_dir, "trec")
    os.makedirs(trec, exist_ok=True)
    with open(os.path.join(trec, "docs.trec"), "w", newline="\n") as fh:
        for f in found:
            fh.write(f"<DOC>\n<DOCNO>{f['docno']}</DOCNO>\n<DATE>{f['date']}</DATE>\n<TEXT>\n{f['text']}\n</TEXT>\n</DOC>\n")
    with open(os.path.join(trec, "topics.trec"), "w", newline="\n") as fh:
        for q in lost:
            fh.write(f"<top>\n<num>{q['qid']}</num>\n<title>{q['text']}</title>\n</top>\n")
    with open(os.path.join(trec, "qrels.txt"), "w", newline="\n") as fh:
        for r in qrels:
            fh.write(f"{r['qid']} 0 {r['docno']} {r['grade']}\n")

    stats = dict(found_items=len(found), lost_reports=len(lost), qrels=len(qrels),
                 true_matches=sum(r["grade"] == 2 for r in qrels),
                 plausible=sum(r["grade"] == 1 for r in qrels))
    with open(os.path.join(out_dir, "stats.json"), "w", newline="\n") as fh:
        json.dump(stats, fh, indent=2)
    return stats


if __name__ == "__main__":
    print(generate())
