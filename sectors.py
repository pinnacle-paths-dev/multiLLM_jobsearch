"""Standard sector tags for companies, so the relevance screen can apply each
client's sector rule as a lookup instead of a judgment call.

Taxonomy: LinkedIn's industry names (the same list TheirStack uses), plus two
finer tags that LinkedIn lacks: "Financial Software & Data" and "AI Services".

Order of lookup for each company:
  1. OVERRIDES below (hand-set; for firms that straddle sectors)
  2. the run cache (cache/company_industries.json, kept between runs by GitHub)
  3. SEC EDGAR: the company's SIC code, mapped to the taxonomy (public firms, free)
  4. one Claude Haiku call that picks a tag from the fixed list (private firms)
"""
from __future__ import annotations

import json
import os
import re

import requests

TAXONOMY = [
    # finance
    "Financial Services", "Banking", "Investment Banking", "Investment Management",
    "Capital Markets", "Insurance", "Venture Capital and Private Equity Principals",
    "Financial Software & Data", "Credit Intermediation", "Real Estate",
    # services
    "Business Consulting and Services", "Accounting", "Law Practice", "Legal Services",
    "IT Services and IT Consulting", "AI Services", "Staffing and Recruiting",
    "Advertising Services", "Market Research",
    # tech and media
    "Software Development", "Technology, Information and Internet", "Information Services",
    "Internet Marketplace Platforms", "Telecommunications", "Computer Hardware Manufacturing",
    "Semiconductor Manufacturing", "Media and Entertainment",
    # other
    "Retail", "Consumer Services", "Restaurants", "Food and Beverage Manufacturing",
    "Pharmaceutical Manufacturing", "Biotechnology Research", "Hospitals and Health Care",
    "Medical Equipment Manufacturing", "Motor Vehicle Manufacturing", "Aviation and Aerospace",
    "Defense and Space Manufacturing", "Manufacturing", "Oil and Gas", "Utilities",
    "Construction", "Transportation and Logistics", "Hospitality", "Higher Education",
    "Government Administration", "Non-profit Organizations", "Spectator Sports",
]

# Firms whose SEC code or name misleads. Keys are normalized company names.
OVERRIDES = {
    "mastercard": "Financial Services", "visa": "Financial Services",
    "american express": "Financial Services", "paypal": "Financial Services",
    "block": "Financial Services", "s p global": "Financial Software & Data",
    "moody s": "Financial Software & Data", "fitch": "Financial Software & Data",
    "fitch ratings": "Financial Software & Data", "morningstar": "Financial Software & Data",
    "dbrs": "Financial Software & Data", "morningstar dbrs": "Financial Software & Data",
    "bloomberg": "Financial Software & Data", "factset": "Financial Software & Data",
    "lseg": "Financial Software & Data", "london stock exchange group": "Financial Software & Data",
    "msci": "Financial Software & Data", "kbra": "Financial Software & Data",
    "broadridge": "Financial Software & Data", "ss c": "Financial Software & Data",
    "fis": "Financial Software & Data", "fiserv": "Financial Software & Data",
    "simcorp": "Financial Software & Data", "clearwater analytics": "Financial Software & Data",
    "ridgeline": "Financial Software & Data", "enfusion": "Financial Software & Data",
    "allvue": "Financial Software & Data", "icapital": "Financial Software & Data",
    "addepar": "Financial Software & Data", "charles river development": "Financial Software & Data",
    "blackrock": "Investment Management", "state street": "Financial Services",
    "bny": "Banking", "bny mellon": "Banking", "northern trust": "Banking",
    "dtcc": "Capital Markets", "nasdaq": "Capital Markets", "cboe": "Capital Markets",
    "cboe global markets": "Capital Markets", "ice": "Capital Markets",
    "intercontinental exchange": "Capital Markets", "cme group": "Capital Markets",
    "blend360": "AI Services", "scale ai": "AI Services",
    "deloitte": "Business Consulting and Services", "ey": "Business Consulting and Services",
    "ernst young": "Business Consulting and Services", "pwc": "Business Consulting and Services",
    "kpmg": "Business Consulting and Services", "accenture": "Business Consulting and Services",
    "alpha fmc": "Business Consulting and Services", "gartner": "Information Services",
    "dla piper": "Law Practice",
}


def norm(name: str) -> str:
    n = (name or "").lower().replace("&", " ")
    n = re.sub(r"[^a-z0-9 ]", " ", n)
    n = re.sub(r"\b(inc|llc|ltd|plc|corp|corporation|co|company|group holdings|holdings|the|n a|na|lp|l p)\b", " ", n)
    return re.sub(r"\s+", " ", n).strip()


def sic_to_tag(sic: int) -> str | None:
    """Maps an SEC SIC code to the taxonomy (None if no clear match)."""
    table = [
        ((6020, 6099), "Banking"), ((6111, 6199), "Credit Intermediation"),
        ((6200, 6211), "Capital Markets"), ((6212, 6281), "Capital Markets"),
        ((6282, 6282), "Investment Management"), ((6283, 6299), "Capital Markets"),
        ((6300, 6411), "Insurance"), ((6500, 6553), "Real Estate"),
        ((6720, 6726), "Investment Management"), ((6798, 6798), "Real Estate"),
        ((6770, 6799), "Venture Capital and Private Equity Principals"),
        ((7370, 7372), "Software Development"), ((7373, 7379), "IT Services and IT Consulting"),
        ((7320, 7323), "Information Services"), ((7311, 7319), "Advertising Services"),
        ((8721, 8721), "Accounting"), ((8111, 8111), "Law Practice"),
        ((8741, 8748), "Business Consulting and Services"), ((7361, 7363), "Staffing and Recruiting"),
        ((4810, 4899), "Telecommunications"), ((5200, 5999), "Retail"), ((5812, 5812), "Restaurants"),
        ((2830, 2836), "Pharmaceutical Manufacturing"), ((8731, 8731), "Biotechnology Research"),
        ((8000, 8099), "Hospitals and Health Care"), ((3841, 3851), "Medical Equipment Manufacturing"),
        ((3711, 3716), "Motor Vehicle Manufacturing"), ((3720, 3729), "Aviation and Aerospace"),
        ((3760, 3769), "Defense and Space Manufacturing"), ((3570, 3579), "Computer Hardware Manufacturing"),
        ((3670, 3679), "Semiconductor Manufacturing"), ((1311, 1389), "Oil and Gas"),
        ((2911, 2911), "Oil and Gas"), ((4900, 4991), "Utilities"), ((1500, 1799), "Construction"),
        ((4000, 4799), "Transportation and Logistics"), ((7000, 7099), "Hospitality"),
        ((2000, 2099), "Food and Beverage Manufacturing"), ((7800, 7899), "Media and Entertainment"),
        ((4830, 4841), "Media and Entertainment"), ((2700, 2799), "Media and Entertainment"),
    ]
    for (lo, hi), tag in table:
        if lo <= sic <= hi:
            return tag
    if 2000 <= sic <= 3999:
        return "Manufacturing"
    return None


SEC_UA = {"User-Agent": os.environ.get("SEC_USER_AGENT") or "Pinnacle Paths role feed admin@pinnacle-paths.com"}
_sec_names: dict[str, int] | None = None


def _sec_index() -> dict[str, int]:
    global _sec_names
    if _sec_names is None:
        _sec_names = {}
        try:
            r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_UA, timeout=30)
            for row in (r.json() or {}).values():
                _sec_names.setdefault(norm(row.get("title", "")), int(row["cik_str"]))
        except Exception:  # noqa: BLE001
            pass
    return _sec_names


def sec_tag(company: str) -> str | None:
    cik = _sec_index().get(norm(company))
    if not cik:
        return None
    try:
        r = requests.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", headers=SEC_UA, timeout=30)
        sic = int(r.json().get("sic") or 0)
    except Exception:  # noqa: BLE001
        return None
    return sic_to_tag(sic) if sic else None


CACHE_PATH = os.path.join(os.path.dirname(__file__), "cache", "company_industries.json")


def load_cache() -> dict[str, str]:
    try:
        return json.load(open(CACHE_PATH))
    except Exception:  # noqa: BLE001
        return {}


def save_cache(cache: dict[str, str]) -> None:
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    json.dump(cache, open(CACHE_PATH, "w"), indent=1, sort_keys=True)


def haiku_tags(companies: list[str], model: str) -> dict[str, str]:
    """One call: picks a taxonomy tag for each company Claude knows of."""
    if not companies or not os.environ.get("ANTHROPIC_API_KEY"):
        return {}
    listing = "\n".join(f"- {c}" for c in companies)
    prompt = (
        "For each company, pick the ONE industry from this fixed list that best describes "
        "the company's main business (not the job). Use \"Financial Software & Data\" for "
        "software, data, ratings or index firms that sell mainly to financial institutions, and "
        "\"AI Services\" for AI-first consulting or AI services firms. If you don't know the "
        "company, answer \"unknown\".\n\nLIST: " + "; ".join(TAXONOMY) +
        f"\n\nCOMPANIES:\n{listing}\n\nReply with only a JSON object: {{\"company name\": \"industry\"}}")
    try:
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                     "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": model, "max_tokens": 3000, "messages": [{"role": "user", "content": prompt}]},
            timeout=120)
        text = "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")
        text = re.sub(r"```(?:json)?", "", text)
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except Exception:  # noqa: BLE001
        return {}
    return {c: t for c, t in data.items() if t in TAXONOMY}


def tag_companies(companies: list[str], model: str) -> dict[str, tuple[str, str]]:
    """company -> (tag, source). Source is override | cache | sec | claude | unknown."""
    cache = load_cache()
    out: dict[str, tuple[str, str]] = {}
    unknown = []
    for c in dict.fromkeys(companies):
        k = norm(c)
        if not k:
            continue
        if k in OVERRIDES:
            out[c] = (OVERRIDES[k], "override")
        elif k in cache:
            out[c] = (cache[k], "cache")
        else:
            tag = sec_tag(c)
            if tag:
                out[c] = (tag, "sec")
                cache[k] = tag
            else:
                unknown.append(c)
    for c, tag in haiku_tags(unknown, model).items():
        out[c] = (tag, "claude")
        cache[norm(c)] = tag
    for c in unknown:
        out.setdefault(c, ("unknown", "unknown"))
    save_cache(cache)
    return out
