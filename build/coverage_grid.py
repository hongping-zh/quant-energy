"""The coverage grid, defined once.

Rows are (quantization method, GPU architecture); columns are model sizes.
make_coverage_matrix.py renders the PNG from this definition, and
make_coverage_page.py renders the claim-a-cell page from it - keeping the two
in sync is the whole point of this module.
"""

SIZES = [0.5, 1.1, 1.5, 3.0, 7.0, 8.0, 9.0, 14.0]
SIZE_LABELS = ["0.5B", "1.1B", "1.5B", "3B", "7B", "8B", "9B", "14B"]

ARCH_LABEL = {
    "volta": "Volta",
    "turing": "Turing",
    "ampere": "Ampere",
    "ada": "Ada",
    "blackwell": "Blackwell",
}

# (method, arch) rows, in the order they are drawn
ROWS = [
    ("bnb INT8", "ada"),
    ("bnb INT8", "ampere"),
    ("bnb NF4", "volta"),
    ("bnb NF4", "turing"),
    ("bnb NF4", "ampere"),
    ("bnb NF4", "ada"),
    ("bnb NF4", "blackwell"),
    ("llama.cpp Q4_0", "ada"),
]
SPLIT_BEFORE = ("llama.cpp Q4_0", "ada")   # runtime / workload shape changes here


def single_known_stack(stack):
    """True only when the cell's anchors share exactly one recorded stack."""
    if isinstance(stack, str):
        parts = stack.split("+")
    else:
        parts = [str(p) for p in stack]
    parts = [p.strip() for p in parts if p and p.strip()]
    if len(parts) != 1:
        return False
    tag = parts[0].lower()
    return "unknown" not in tag and tag != "mixed"
