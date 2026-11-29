"""RADAR-BCN | WBS 1.3.1 | Neighbourhood-code matching (risk R3: 8 vs 9 digits).

What the data dictionary (Smart Steps - Challenge 2026.pdf) tells us
--------------------------------------------------------------------
* Telefonica barrio codes look like ``80190101`` (el Raval) and ``80190103`` (la Barceloneta);
  municipality codes look like ``08019`` (Barcelona).  ``80190101`` is ``08019`` + ``0101`` with the
  leading zero lost when the column was read as a number: so the *same* code appears with 8 digits
  in one file and 9 digits in another.  We normalise everything to 9 digits first.
* The 4 digits after ``08019`` are NOT documented.  Two readings fit the two examples, because
  they agree for district 1 (Ciutat Vella) and only differ from district 2 on:

    ``district_seq``    -> DD SS : district (01..10) + sequence of the barri inside the district
    ``last2_official``  -> DD NN : district + the official city-wide barri number (01..73)

  e.g. Fort Pienc (official no. 5, 1st barri of the Eixample) would be ``..0201`` under
  district_seq and ``..0205`` under last2_official.
* Mobility (M1/M3) files carry the barrio NAME next to the code, and the population file has the
  official name for each of the 73 barris.  So we do not guess: ``build_code_map`` matches names,
  measures how often each reading agrees with the name match, and refuses to continue if neither does.
* Tourism files (T4..T9) carry only ``cod_barrio`` and no name: they reuse the map built from mobility.

Everything here is pure functions on small tables; nothing reads the confidential files.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

BCN_MUNICIPALITY = "08019"
# barris per district, districts 1..10 (Ciutat Vella ... Sant Marti); sums to the 73 official barris
DISTRICT_SIZES = (4, 6, 8, 3, 6, 5, 11, 13, 7, 10)
DISTRICT_OFFSET = tuple(int(x) for x in np.concatenate([[0], np.cumsum(DISTRICT_SIZES)[:-1]]))
OFFICIAL_CODES = [f"{i:02d}" for i in range(1, 74)]
SCHEMES = ("district_seq", "last2_official")
_MISSING = {"", "-", "na", "nan", "none", "null", "<na>"}
_ARTICLES = {"el", "la", "els", "les", "l", "de", "del", "dels", "d", "i", "y", "a", "en"}


# --------------------------------------------------------------------------- district helpers
def district_of(official: int) -> int:
    """District (1..10) of an official barri number (1..73)."""
    if not 1 <= official <= 73:
        raise ValueError(f"official barri number out of range: {official}")
    return int(np.searchsorted(np.cumsum(DISTRICT_SIZES), official, side="left")) + 1


# --------------------------------------------------------------------------- raw code handling
def normalise_code(x) -> Optional[str]:
    """Raw code (int / float / str, 8 or 9 digits, or an already-official 1-2 digit code) -> clean string.

    * 8-digit codes get their lost leading zero back  -> 9 digits   ('80190101' -> '080190101')
    * 1-2 digit codes are treated as already official -> 2 digits   ('7' -> '07')
    * '-', '', NA, 5-digit municipality codes, anything else -> None
    """
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    s = str(x).strip()
    if s.lower() in _MISSING:
        return None
    if re.fullmatch(r"\d+\.0+", s):          # 80190101.0 from a float column
        s = s.split(".")[0]
    if not s.isdigit():
        return None
    if len(s) in (1, 2):
        return s.zfill(2)
    if len(s) == 8:
        return s.zfill(9)
    if len(s) == 9:
        return s
    return None


def decode_barrio(code9: Optional[str], scheme: str) -> Optional[str]:
    """Normalised code -> official '01'..'73' under one reading of the 4 undocumented digits."""
    if code9 is None:
        return None
    if len(code9) == 2:                       # already official
        return code9 if 1 <= int(code9) <= 73 else None
    if len(code9) != 9 or not code9.startswith(BCN_MUNICIPALITY):
        return None
    dd, rest = int(code9[5:7]), int(code9[7:9])
    if not 1 <= dd <= 10:
        return None
    if scheme == "district_seq":
        return f"{DISTRICT_OFFSET[dd - 1] + rest:02d}" if 1 <= rest <= DISTRICT_SIZES[dd - 1] else None
    if scheme == "last2_official":
        return f"{rest:02d}" if 1 <= rest <= 73 and district_of(rest) == dd else None
    raise ValueError(f"unknown scheme {scheme!r}; choose from {SCHEMES}")


def name_key(name) -> str:
    """Accent-, case-, punctuation- and article-insensitive key for matching barrio names."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(t for t in s.split() if t not in _ARTICLES)


# --------------------------------------------------------------------------- the map
@dataclass
class CodeMap:
    """Result of matching Telefonica raw codes to the official 73 barris."""
    mapping: dict                       # normalised raw code -> '01'..'73'
    scheme: Optional[str]               # reading of the 4 digits that best explains the names (None if no names)
    agreement: dict                     # scheme -> share of name-matched codes it reproduces
    n_codes: int                        # distinct BCN barrio codes seen
    unmatched_names: list = field(default_factory=list)   # seen names with no official counterpart
    unresolved_codes: list = field(default_factory=list)  # codes that could not be mapped
    missing_official: list = field(default_factory=list)  # official barris with no raw code
    warnings: list = field(default_factory=list)

    @property
    def coverage(self) -> float:
        return len(set(self.mapping.values()) & set(OFFICIAL_CODES)) / 73

    def report(self) -> str:
        lines = [f"distinct BCN barrio codes seen : {self.n_codes}",
                 f"mapped to official 01..73      : {len(self.mapping)}  (coverage of the 73 barris: {self.coverage:.0%})",
                 f"reading of the 4 digits        : {self.scheme}",
                 "agreement with the name match  : " + ", ".join(f"{k}={v:.0%}" for k, v in self.agreement.items())]
        for label, items in (("names without official match", self.unmatched_names),
                             ("codes unresolved", self.unresolved_codes),
                             ("official barris never seen", self.missing_official)):
            if items:
                lines.append(f"{label}: {items}")
        lines += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)

    def apply(self, codes: pd.Series) -> pd.Series:
        """Map a raw code column to official codes (unknown / non-Barcelona codes -> <NA>)."""
        def one(u):
            c = normalise_code(u)
            if c is not None and len(c) == 2:          # already an official 01..73 code
                return c if 1 <= int(c) <= 73 else None
            return self.mapping.get(c)
        lut = {u: one(u) for u in pd.Series(codes.unique())}
        return codes.map(lut)


def build_code_map(observed: pd.DataFrame, official: pd.DataFrame, code_col: str = "code",
                   name_col: str = "name", min_agreement: float = 0.95) -> CodeMap:
    """Match observed (code, name) pairs against the official list.

    observed : DataFrame with one row per (raw code, name) pair seen in the mobility file
    official : population table (neighbourhood_code, neighbourhood_name)
    The name match is the ground truth; the digit readings are only accepted when they reproduce it.
    Codes whose name does not match get the winning reading, but only if that reading is >= min_agreement
    and does not collide with a code already claimed by another raw code.
    """
    off = (official[["neighbourhood_code", "neighbourhood_name"]].drop_duplicates()
           .assign(key=lambda d: d["neighbourhood_name"].map(name_key)))
    off["neighbourhood_code"] = off["neighbourhood_code"].astype(str).str.zfill(2)
    key2code = dict(zip(off["key"], off["neighbourhood_code"]))
    if len(key2code) != 73:
        raise ValueError(f"official table must have 73 distinct barri names, found {len(key2code)}")

    obs = observed[[code_col, name_col]].copy()
    obs["code9"] = obs[code_col].map(normalise_code)
    obs = obs[obs["code9"].notna() & obs["code9"].str.startswith(BCN_MUNICIPALITY, na=False)]
    obs = obs.drop_duplicates(["code9", name_col])
    obs["by_name"] = obs[name_col].map(lambda n: key2code.get(name_key(n)))
    codes = sorted(obs["code9"].unique())
    warnings: list[str] = []

    # a raw code whose names point at DIFFERENT official barris is ambiguous: never map it by name
    by_code = obs.dropna(subset=["by_name"]).groupby("code9")["by_name"].nunique()
    ambiguous = set(by_code[by_code > 1].index)
    if ambiguous:
        warnings.append(f"{len(ambiguous)} raw codes carry names of different barris and are not name-mapped: "
                        f"{sorted(ambiguous)[:5]}")
    matched = obs.dropna(subset=["by_name"]).drop_duplicates("code9")
    matched = matched[~matched["code9"].isin(ambiguous)]
    agreement = {}
    for s in SCHEMES:
        dec = matched["code9"].map(lambda c: decode_barrio(c, s))
        agreement[s] = float((dec == matched["by_name"]).mean()) if len(matched) else float("nan")
    best = max(SCHEMES, key=lambda s: -1 if np.isnan(agreement[s]) else agreement[s]) if len(matched) else None
    scheme = best if best is not None and agreement[best] >= min_agreement else None

    mapping: dict = {}
    for _, r in matched.iterrows():
        mapping[r["code9"]] = r["by_name"]
    unresolved: list = []
    if scheme is None and len(matched):
        warnings.append(f"no digit reading reproduces the names (best {best}: {agreement[best]:.0%}); "
                        f"only the {len(matched)} name-matched codes are mapped")
    claimed = set(mapping.values())
    for c in codes:
        if c in mapping:
            continue
        guess = decode_barrio(c, scheme) if scheme else None
        if guess is not None and guess not in claimed:
            mapping[c] = guess
            claimed.add(guess)
        else:
            unresolved.append(c)
    # a code that decoded to something its name contradicts is a mismatch, not a coverage gap
    clash = [c for c in matched["code9"] if scheme and decode_barrio(c, scheme) not in (None, mapping[c])]
    if clash:
        warnings.append(f"{len(clash)} codes disagree with the winning reading (name match kept): {clash[:5]}")

    unmatched_names = sorted(obs.loc[obs["by_name"].isna(), name_col].dropna().astype(str).unique())
    missing = sorted(set(OFFICIAL_CODES) - set(mapping.values()))
    if len(set(mapping.values())) < len(mapping):
        warnings.append("two raw codes map to the same official barri (kept; they will be summed)")
    return CodeMap(mapping=mapping, scheme=scheme, agreement=agreement, n_codes=len(codes),
                   unmatched_names=unmatched_names, unresolved_codes=unresolved,
                   missing_official=missing, warnings=warnings)


def sanity_check(cmap: CodeMap, min_coverage: float = 0.95) -> None:
    """Fail loudly (Charter objective 4: >= 95% of barris covered)."""
    if cmap.coverage < min_coverage:
        raise RuntimeError("code map covers only {:.0%} of the 73 barris (need >= {:.0%}).\n{}".format(
            cmap.coverage, min_coverage, cmap.report()))


def load_codemap(path) -> CodeMap:
    """Read the `<out stem>_codemap.csv` written by data_prep/aggregate_mobility.py (columns: code, name, official).

    Tourism files carry only `cod_barrio`, so they are mapped with the table built from the mobility names.
    """
    df = pd.read_csv(path, dtype=str)
    mapping = {normalise_code(c): o.zfill(2) for c, o in zip(df["code"], df["official"]) if normalise_code(c)}
    return CodeMap(mapping=mapping, scheme=None, agreement={}, n_codes=len(mapping),
                   missing_official=sorted(set(OFFICIAL_CODES) - set(mapping.values())))
