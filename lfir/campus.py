"""
Campus knowledge that a lost-and-found office at WMU would have: building names and nicknames,
which buildings are next to each other, and which colour words people confuse.

This is used three ways:
  * the attribute-aware tokenizer (aliases -> canonical attribute tokens)
  * soft attribute matching / learning-to-rank features (adjacent building, similar colour)
  * the web app (dropdowns and display names)
"""

BUILDINGS = {
    # id: (display name, aliases used in free text)
    "waldo":     ("Waldo Library", ["waldo library", "waldo", "library", "main library"]),
    "bernhard":  ("Bernhard Center", ["bernhard center", "bernhard", "student center", "student union"]),
    "floyd":     ("Floyd Hall (Engineering)", ["floyd hall", "floyd", "engineering building", "ceas", "parkview",
                                               "engineering"]),
    "schneider": ("Schneider Hall (Business)", ["schneider hall", "schneider", "business building", "haworth"]),
    "sangren":   ("Sangren Hall", ["sangren hall", "sangren", "education building"]),
    "src":       ("Student Recreation Center", ["student recreation center", "rec center", "gym", "src",
                                                "recreation center"]),
    "miller":    ("Miller Auditorium", ["miller auditorium", "miller", "auditorium"]),
    "dunbar":    ("Dunbar Hall", ["dunbar hall", "dunbar"]),
    "rood":      ("Rood Hall", ["rood hall", "rood", "math building"]),
    "wood":      ("Wood Hall", ["wood hall"]),
    "chem":      ("Chemistry Building", ["chemistry building", "chem building", "chemistry"]),
    "valley":    ("Valley Dining Center", ["valley dining center", "valley dining hall", "dining hall", "valley"]),
    "bus":       ("Bronco Transit bus", ["bronco transit", "campus bus", "bus stop", "bus"]),
    "kohrman":   ("Kohrman Hall", ["kohrman hall", "kohrman"]),
}

ADJACENT = {
    "waldo": {"bernhard", "sangren", "wood"}, "bernhard": {"waldo", "miller", "valley"},
    "floyd": {"schneider", "bus"}, "schneider": {"floyd", "bus"}, "sangren": {"waldo", "wood", "rood"},
    "src": {"valley", "bus"}, "miller": {"bernhard", "dunbar"}, "dunbar": {"miller", "kohrman"},
    "rood": {"sangren", "wood", "chem"}, "wood": {"rood", "sangren", "chem"}, "chem": {"wood", "rood"},
    "valley": {"src", "bernhard"}, "bus": {"floyd", "bernhard", "src", "schneider"}, "kohrman": {"dunbar", "sangren"},
}

# colour families people confuse when describing the same object
SIMILAR_COLORS = [
    {"black", "navy", "gray"},        # "dark"
    {"navy", "blue"},
    {"gray", "silver", "white"},
    {"red", "pink", "purple"},
    {"brown", "yellow"},              # tan / gold / khaki
    {"green", "navy"},                # dark green vs navy in poor light
]


def colors_similar(a, b):
    return a != b and any(a in g and b in g for g in SIMILAR_COLORS)


def buildings_adjacent(a, b):
    return b in ADJACENT.get(a, set())


CATEGORIES = {"backpack": "Backpack / bag", "laptop": "Laptop", "phone": "Phone", "water_bottle": "Water bottle",
              "wallet": "Wallet", "keys": "Keys", "headphones": "Headphones / earbuds", "jacket": "Jacket / coat",
              "hoodie": "Hoodie / sweatshirt", "umbrella": "Umbrella", "calculator": "Calculator",
              "glasses": "Glasses", "id_card": "ID / Bronco card", "notebook": "Notebook / binder",
              "charger": "Charger / cable", "tablet": "Tablet / iPad", "watch": "Watch", "gloves": "Gloves"}
COLORS = ["black", "navy", "blue", "gray", "silver", "red", "green", "white", "brown", "pink", "purple", "yellow"]
DESKS = ["Bernhard Center info desk", "Waldo circulation desk", "Floyd Hall main office", "WMU Public Safety",
         "SRC front desk", "Building custodian"]
