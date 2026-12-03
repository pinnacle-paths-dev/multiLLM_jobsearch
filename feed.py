#!/usr/bin/env python3
"""
Pinnacle Paths — multi-LLM role feed.

For each client spec in config/, asks Gemini (Google Search grounding) and
Grok (xAI web_search tool) for open roles, normalizes the results to one
schema, removes duplicates, checks every link is live, scores consensus
(how many models found the same role), and emails a dated JSON feed as an
attachment via Resend. The Claude scheduled task finds it in Gmail and runs
the role-fit skill on it.

Environment variables (GitHub Secrets):
  GEMINI_API_KEY             Google AI Studio key
  XAI_API_KEY                xAI key
  RESEND_API_KEY             Resend key (sends the feed email)
  CLIENT_SPECS_JSON          JSON list of client specs
GitHub Actions variables:
  FEED_EMAIL_FROM            verified Resend sender, e.g. Role Feed <jobs@yourdomain>
  FEED_EMAIL_TO              inbox the Claude scheduled task reads
Optional:
  GEMINI_MODEL  (default gemini-3.5-flash)
  GROK_MODEL    (default grok-4.7)
  DRY_RUN=1     write feed to ./out/ instead of emailing
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import re
import sys
import time
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode

import requests

GEMINI_MODEL = os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash"
GROK_MODEL = os.environ.get("GROK_MODEL") or "grok-4.7"
MUSE_MODEL = os.environ.get("MUSE_MODEL") or "muse-spark-1.3"
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL") or "claude-sonnet-5-5"
CLAUDE_SEARCH_TOOL = os.environ.get("CLAUDE_SEARCH_TOOL") or "web_search_20250305"
CLAUDE_MAX_SEARCHES = int(os.environ.get("CLAUDE_MAX_SEARCHES") or 10)
# Web-search calls can take several minutes; one generous attempt beats two short ones.
TIMEOUT = 420
UA = {"User-Agent": "Mozilla/5.0 (PinnaclePathsRoleFeed/1.0)"}

FIELDS = ["title", "company", "url", "location", "posted_date", "comp", "why_fit"]

TRACKING_PARAMS = re.compile(
    r"^(utm_.*|gh_src|gh_jid_src|source|src|ref|refId|trk|trackingId|lever-source|"
    r"lever-origin|mode|iis|iisn|ccuid|jobPipeline|codes|gclid|fbclid|mc_cid|mc_eid)$",
    re.I,
)
CLOSED_SIGNALS = [
    "no longer available", "no longer accepting", "position has been filled",
    "job not found", "job has expired", "listing has closed", "position filled",
    "not accepting applications", "job has been removed", "this job is closed",
    "page not found", "posting has been closed",
]
AGGREGATOR_HOSTS = (
    "linkedin.com", "indeed.com", "glassdoor.com", "ziprecruiter.com", "builtin",
    "wellfound.com", "simplyhired.com", "monster.com", "dice.com", "talent.com",
    "jooble", "adzuna", "efinancialcareers", "themuse.com", "lensa.com",
    "strategicfinancecareers", "technyc.org", "mediabistro", "hotjobs.vet",
    "diversityjobs", "equest.com", "tealhq.com", "learn4good", "zapply.jobs", "jobleads.com", "workopia.io", "resumebuilder.careers", "hirebase.org", "freehire.me", "careerbuilder",
)
# Hosts of companies' own hiring systems: a live page here counts as verified.
ATS_HOSTS = ("myworkdayjobs.com", "myworkdaysite.com", "greenhouse.io", "lever.co",
             "ashbyhq.com", "icims.com", "oraclecloud.com", "successfactors", "eightfold.ai",
             "smartrecruiters.com", "jobvite.com", "workable.com", "taleo.net",
             "phenompeople.com", "avature.net", "ultipro.com", "paylocity.com",
             "bamboohr.com", "rippling.com", "dayforcehcm.com")
SENIORITY = {"senior", "sr", "director", "vp", "vice", "president", "svp", "evp",
             "head", "of", "the", "and", "&", "global", "lead", "principal", "-", ","}


# ---------------------------------------------------------------- prompt
def build_prompt(spec: dict) -> str:
    today = dt.date.today().isoformat()
    return f"""You are {spec.get('recruiter', 'a senior executive recruiter')}. Today is {today}.
Use live web search to find CURRENTLY OPEN job postings for this candidate.

CANDIDATE: {spec['candidate_summary']}
TARGET FUNCTIONS: {', '.join(spec['target_functions'])}
SENIORITY: {', '.join(spec['target_seniority'])}
INDUSTRIES: {', '.join(spec['target_industries'])}
GEOGRAPHY: {spec['geography']}
COMPENSATION: {spec['comp_floor']}
EXCLUDE: {'; '.join(spec['exclusions'])}
EXCLUDED COMPANIES: {', '.join(spec.get('excluded_companies', [])) or 'none'}
EXAMPLE TITLES: {', '.join(spec['example_good_titles'])}
PRIORITY COMPANIES (check these first, not a limit): {', '.join(spec.get('watch_companies', [])) or 'none'}
ALREADY SEEN (do not return these again): {'; '.join(spec.get('already_seen_roles', [])) or 'none'}

RULES
- Only roles posted within the last {spec['recency_days']} days and still open.
- Prefer the URL of the posting on the company's own careers site or ATS
  (Greenhouse, Lever, Ashby, Workday, SmartRecruiters).
- Copy every URL EXACTLY as it appears in your search results. Never build,
  guess, shorten or complete a URL or a job ID yourself. If you only found the
  role on an aggregator, give that aggregator's URL for THAT posting; it will be checked.
- Never give a search-results page (e.g. indeed.com/q-..., /jobs?q=...). Only list a
  role if you saw its own posting page; if you can't link to the posting, leave it out.
- posted_date must come from the posting or search result itself; otherwise
  write "unknown". Never estimate it.
- Return at most {spec['max_roles_per_model']} roles, best fit first.

OUTPUT: only a JSON array, no prose, no markdown fences. Each item:
{{"title": str, "company": str, "url": str, "location": str,
  "posted_date": "YYYY-MM-DD or unknown", "comp": "range or not disclosed",
  "why_fit": "one line"}}"""


# ---------------------------------------------------------------- model calls
def call_gemini(prompt: str) -> str:
    key = os.environ["GEMINI_API_KEY"]
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "tools": [{"google_search": {}}],
            "generationConfig": {"temperature": 0.2},
        },
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    parts = r.json()["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts)


def call_grok(prompt: str) -> str:
    key = os.environ["XAI_API_KEY"]
    r = requests.post(
        "https://api.x.ai/v1/responses",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": GROK_MODEL,
            "input": [{"role": "user", "content": prompt}],
            "tools": [{"type": "web_search"}],
        },
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return responses_text(r.json())


def call_claude(prompt: str) -> str:
    """Claude via the Anthropic API with its web search tool (billed per use).
    Searches are capped so one run can't run up the bill."""
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                 "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={
            "model": CLAUDE_MODEL,
            "max_tokens": 8000,
            "messages": [{"role": "user", "content": prompt}],
            "tools": [{"type": CLAUDE_SEARCH_TOOL, "name": "web_search",
                       "max_uses": CLAUDE_MAX_SEARCHES}],
        },
        timeout=TIMEOUT,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"Anthropic API HTTP {r.status_code}: {r.text[:200]}")
    return "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")


MODELS = {"gemini": call_gemini}
if os.environ.get("ANTHROPIC_API_KEY"):
    MODELS["claude"] = call_claude
# Grok was switched off on 2026-11-30 (about $25 a run). It comes back only if
# ENABLE_GROK=1 is set and XAI_API_KEY is present.
if os.environ.get("ENABLE_GROK") == "1" and os.environ.get("XAI_API_KEY"):
    MODELS["grok"] = call_grok


# ---------------------------------------------------------------- Muse (Meta Model API)
MUSE_FALLBACKS = ["muse-spark-1.3", "muse-spark-1.2", "muse-spark-1.1"]


def call_muse(prompt: str) -> str:
    """Meta's Muse Spark via the OpenAI-compatible Responses API, with web search.
    Falls back to older Muse Spark versions if the key can't use the newest."""
    key = os.environ["MUSE_API_KEY"]
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    models = [MUSE_MODEL] + [m for m in MUSE_FALLBACKS if m != MUSE_MODEL]
    last = ""
    for model in models:
        for tool in ("web_search", "web_search_preview"):
            body = {"model": model, "input": [{"role": "user", "content": prompt}],
                    "tools": [{"type": tool}]}
            r = requests.post("https://api.meta.ai/v1/responses", headers=headers,
                              json=body, timeout=TIMEOUT)
            if r.status_code < 400:
                return responses_text(r.json())
            last = f"Meta Model API HTTP {r.status_code} ({model}): {r.text[:200]}"
            if r.status_code == 400 and "tool" in r.text.lower():
                continue  # try the other web-search tool name
            break
        if "model_not_found" not in last and "not found" not in last.lower():
            break  # a different error: don't keep trying other models
    raise RuntimeError(last)


def responses_text(data: dict) -> str:
    """Pulls the text out of an OpenAI-style Responses API reply."""
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    texts = []
    for item in data.get("output", []):
        for c in item.get("content", []) or []:
            if c.get("type") in ("output_text", "text") and c.get("text"):
                texts.append(c["text"])
    return "\n".join(texts)


# Muse was switched off on 2026-12-01 (every model name returned "not found").
# It comes back only if ENABLE_MUSE=1 is set and MUSE_API_KEY is present.
if os.environ.get("ENABLE_MUSE") == "1" and os.environ.get("MUSE_API_KEY"):
    MODELS["muse"] = call_muse


SECRET_ENV = ("GEMINI_API_KEY", "XAI_API_KEY", "MUSE_API_KEY", "RESEND_API_KEY",
              "ANTHROPIC_API_KEY", "THEIRSTACK_API_KEY")


def redact(text: str) -> str:
    """Never let an API key reach an email, attachment or log."""
    for var in SECRET_ENV:
        val = os.environ.get(var)
        if val and len(val) > 6:
            text = text.replace(val, "[REDACTED]")
    return re.sub(r"(api_key|key|token)=[^&\s'\"]+", r"\1=[REDACTED]", text, flags=re.I)


# ---------------------------------------------------------------- parsing
def extract_json_array(text: str, need=("url", "title")) -> list[dict]:
    text = re.sub(r"```(?:json)?", "", text or "")
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict) and all(d.get(k) not in (None, "") for k in need)]


def normalize_url(url: str) -> str:
    url = url.strip().rstrip(").,;")
    parts = urlsplit(url)
    if not parts.scheme:
        parts = urlsplit("https://" + url)
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if not TRACKING_PARAMS.match(k)]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit(("https", parts.netloc.lower().removeprefix("www."), path,
                       urlencode(query), ""))


def title_tokens(title: str) -> frozenset[str]:
    words = re.findall(r"[a-z0-9]+", title.lower())
    return frozenset(w for w in words if w not in SENIORITY)


def company_key(company: str) -> str:
    c = re.sub(r"[^a-z0-9 ]", "", company.lower())
    c = re.sub(r"\b(inc|llc|ltd|corp|corporation|co|the|technologies|group)\b", "", c)
    return " ".join(c.split())


def same_role(a: dict, b: dict) -> bool:
    if a["url_norm"] == b["url_norm"]:
        return True
    if company_key(a["company"]) != company_key(b["company"]):
        return False
    ta, tb = title_tokens(a["title"]), title_tokens(b["title"])
    if not ta or not tb:
        return False
    return len(ta & tb) / len(ta | tb) >= 0.6


def merge(results: dict[str, list[dict]]) -> list[dict]:
    merged: list[dict] = []
    for model, roles in results.items():
        for raw in roles:
            role = {f: str(raw.get(f, "") or "").strip() for f in FIELDS}
            role["url_norm"] = normalize_url(role["url"])
            match = next((m for m in merged if same_role(m, role)), None)
            if match:
                if model not in match["source_models"]:
                    match["source_models"].append(model)
                match["alt_urls"] = sorted(set(match["alt_urls"]) | {role["url"]} - {match["url"]})
                for f in ("comp", "posted_date", "location"):
                    if match[f] in ("", "unknown", "not disclosed") and role[f]:
                        match[f] = role[f]
            else:
                role["source_models"] = [model]
                role["alt_urls"] = []
                merged.append(role)
    for m in merged:
        m["consensus_count"] = len(m["source_models"])
    return merged


# ---------------------------------------------------------------- TheirStack
THEIRSTACK_URL = "https://api.theirstack.com/v1/jobs/search"
THEIRSTACK_LIMIT = int(os.environ.get("THEIRSTACK_LIMIT") or 25)


_TS_CACHE: dict = {}


def _ts_headers() -> dict:
    return {"Authorization": f"Bearer {os.environ['THEIRSTACK_API_KEY']}",
            "Content-Type": "application/json"}


def _ts_industry_ids(names: list[str]) -> list[int]:
    """Industry names (LinkedIn taxonomy) -> TheirStack IDs, via the free catalog."""
    ids = []
    for name in names:
        key = ("ind", name.lower())
        if key not in _TS_CACHE:
            r = requests.get("https://api.theirstack.com/v0/catalog/industries",
                             params={"industry": name, "limit": 20}, headers=_ts_headers(), timeout=30)
            r.raise_for_status()
            rows = r.json().get("data", [])
            exact = [x for x in rows if (x.get("industry") or "").lower() == name.lower()]
            pick = (exact or rows[:1])
            _TS_CACHE[key] = pick[0]["industry_id"] if pick and "industry_id" in pick[0] else None
            if _TS_CACHE[key] is None:
                print(f"  theirstack: no industry match for '{name}'", file=sys.stderr)
        if _TS_CACHE[key] is not None:
            ids.append(_TS_CACHE[key])
    return sorted(set(ids))


def _ts_location_ids(names: list[str]) -> list[int]:
    """US state names -> TheirStack location IDs (GeoNames ADM1)."""
    ids = []
    for name in names:
        key = ("loc", name.lower())
        if key not in _TS_CACHE:
            r = requests.get("https://api.theirstack.com/v0/catalog/locations",
                             params={"name": name, "country_code": "US", "feature_code": "ADM1", "limit": 5},
                             headers=_ts_headers(), timeout=30)
            r.raise_for_status()
            body = r.json()
            rows = body.get("data", body) if isinstance(body, dict) else body
            rows = rows if isinstance(rows, list) else []
            _TS_CACHE[key] = rows[0].get("id") if rows and isinstance(rows[0], dict) else None
            if _TS_CACHE[key] is None:
                print(f"  theirstack: no location match for '{name}'", file=sys.stderr)
        if _TS_CACHE[key] is not None:
            ids.append(_TS_CACHE[key])
    return ids


def theirstack_body(spec: dict) -> dict:
    """Sector + pay floor + seniority, direct employers only. No title include-list:
    titles are judged later by the Claude run. A short title exclude-list removes
    obvious noise (engineering, sales, etc.)."""
    body = {
        "job_country_code_or": ["US"],
        "posted_at_max_age_days": spec["recency_days"],
        "is_closed": False,
        "company_type": "direct_employer",
        "job_seniority_or": spec.get("theirstack_seniority", ["c_level", "staff", "senior"]),
        "company_name_partial_match_not": spec.get("excluded_companies", []),
        "limit": THEIRSTACK_LIMIT,
        "page": 0,
    }
    if spec.get("theirstack_min_salary"):
        body["min_salary_usd"] = spec["theirstack_min_salary"]
    if spec.get("theirstack_level_titles"):
        # Level words in the title replace TheirStack's own seniority labels.
        body["job_title_or"] = spec["theirstack_level_titles"]
        body.pop("job_seniority_or", None)
    if spec.get("theirstack_title_not"):
        body["job_title_not"] = spec["theirstack_title_not"]
    if spec.get("theirstack_industries"):
        ids = _ts_industry_ids(spec["theirstack_industries"])
        if ids:
            body["industry_id_or"] = ids
    if spec.get("theirstack_states"):
        ids = _ts_location_ids(spec["theirstack_states"])
        if ids:
            body["job_location_or"] = [{"id": i} for i in ids]
    return body


def call_theirstack(spec: dict) -> list[dict]:
    """Real postings from TheirStack's job index (1 credit per job returned).
    Used only for clients whose spec has "theirstack": true."""
    body = theirstack_body(spec)
    print(f"  theirstack filters: industries={len(body.get('industry_id_or', []))} "
          f"locations={len(body.get('job_location_or', []))} min_salary={body.get('min_salary_usd')}",
          file=sys.stderr)
    r = requests.post(THEIRSTACK_URL, json=body, timeout=90, headers=_ts_headers())
    r.raise_for_status()
    out = []
    for j in r.json().get("data", []):
        locs = j.get("locations") or []
        loc = "; ".join(l.get("display_name", "") for l in locs if l.get("display_name"))
        if j.get("remote"):
            loc = (loc + " (remote)").strip()
        lo, hi = j.get("min_annual_salary_usd"), j.get("max_annual_salary_usd")
        comp = j.get("salary_string") or (f"${lo:,.0f}-${hi:,.0f}" if lo and hi else "")
        out.append({
            "title": j.get("job_title", ""),
            "company": (j.get("company_object") or {}).get("name") or j.get("company", ""),
            "url": j.get("final_url") or j.get("url") or "",
            "location": loc,
            "posted_date": j.get("date_posted", ""),
            "comp": comp,
            "why_fit": "",
            "index_url": j.get("url", ""),
        })
    return [o for o in out if o["url"] and o["title"]]


# ---------------------------------------------------------------- checks
def is_aggregator(url: str) -> bool:
    host = urlsplit(url).netloc.lower()
    return any(a in host for a in AGGREGATOR_HOSTS)


GREENHOUSE_JOB = re.compile(r"greenhouse\.io/(?:embed/job_app\?for=)?([A-Za-z0-9_-]+)/jobs/(\d+)")


RETRY_DELAYS = (3, 8, 20)


def http(method: str, url: str, **kw):
    """requests with a pause-and-retry when a site rate-limits us (HTTP 429/503).
    Workday in particular throttles requests from GitHub's servers."""
    delays = RETRY_DELAYS
    for i in range(len(delays) + 1):
        r = (requests.get if method == "GET" else requests.post)(url, **kw)
        if r.status_code not in (429, 503) or i == len(delays):
            return r
        wait = str((getattr(r, "headers", None) or {}).get("Retry-After", ""))
        time.sleep(min(int(wait), 30) if wait.isdigit() else delays[i])
    return r


def wrong_link(role: dict, note: str) -> None:
    """The role may be real but the model gave a bad address. Keep it as a lead
    (status 'unreachable') so the Claude run searches the company's own site."""
    role["link_status"] = "unreachable"
    role["link_wrong"] = True
    role["link_note"] = f"WRONG LINK ({note}) - role may still be real; find the posting on the company's own careers site"


def check_greenhouse(role: dict, slug: str, job_id: str) -> bool:
    """Checks a Greenhouse link against the board's public API. Returns True if handled."""
    try:
        r = requests.get(f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs/{job_id}",
                         headers=UA, timeout=25)
    except requests.RequestException:
        return False
    if r.status_code == 404:
        wrong_link(role, f"Greenhouse has no job {job_id} on board '{slug}'")
        greenhouse_board_match(role, slug)
        return True
    if r.status_code != 200:
        return False
    data = r.json()
    role["link_status"] = "live"
    role["ats_confirmed"] = True
    role["ats_source"] = f"Greenhouse (board '{slug}')"
    role["ats_checked_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes")
    role["ats_title"] = data.get("title", "")
    role["final_url"] = data.get("absolute_url", role["url"])
    if data.get("first_published"):
        role["first_published"] = data["first_published"][:10]
    key = title_tokens(role["title"])
    got = title_tokens(role["ats_title"])
    if key and got and len(key & got) / len(key | got) < 0.5:
        role["link_note"] = f"ATS title differs: '{role['ats_title']}' - Claude to check it is the same role"
    else:
        role["link_note"] = "confirmed on Greenhouse board API"
    return True


def best_title_match(title: str, candidates: list[tuple[str, str]]) -> tuple[str, str] | None:
    """(title, url) with the closest title, if close enough to be the same role."""
    key = title_tokens(title)
    best, score = None, 0.0
    for t, u in candidates:
        got = title_tokens(t)
        if key and got:
            sc = len(key & got) / len(key | got)
            if sc > score:
                best, score = (t, u), sc
    return best if score >= 0.6 else None


def _repaired(role: dict, title: str, url: str, source: str) -> None:
    role.setdefault("model_url", role["url"])
    role.update(url=url, url_norm=normalize_url(url), final_url=url, link_status="live",
                link_wrong=False, ats_confirmed=True, ats_source=source, ats_title=title,
                ats_checked_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"),
                link_note=f"model's job link was wrong; found '{title}' on the company's {source} board",
                verified_via="board_title_match")


def greenhouse_board_match(role: dict, slug: str) -> bool:
    """The model often gets the board right but invents the job number: list the
    board's open jobs and find the same title."""
    try:
        r = http("GET", f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs", headers=UA, timeout=25)
        jobs = r.json().get("jobs", []) if r.status_code == 200 else []
    except Exception:  # noqa: BLE001
        return False
    hit = best_title_match(role["title"], [(j.get("title", ""), j.get("absolute_url", "")) for j in jobs])
    if hit:
        _repaired(role, hit[0], hit[1], "Greenhouse")
        return True
    return False


def lever_board_match(role: dict, slug: str) -> bool:
    try:
        r = http("GET", f"https://api.lever.co/v0/postings/{slug}?mode=json", timeout=25)
        jobs = r.json() if r.status_code == 200 else []
    except Exception:  # noqa: BLE001
        return False
    hit = best_title_match(role["title"], [(j.get("text", ""), j.get("hostedUrl", "")) for j in jobs])
    if hit:
        _repaired(role, hit[0], hit[1], "Lever")
        return True
    return False


# ---------------------------------------------------------------- Workday
# Workday careers sites are JavaScript apps that page fetchers can't read, but
# every Workday site has a public JSON endpoint (the one its own page calls).
WORKDAY_JOB = re.compile(
    r"https://([\w-]+)\.wd(\d+)\.myworkdayjobs\.com/(?:[a-z]{2}-[A-Z]{2}/)?([^/?#]+)/job/([^?#]+)")
# Public careers sites of target firms (tenant, wd-number, site). Not secret.
KNOWN_WORKDAY = {
    "state street": ("statestreet", "1", "Global"),
    "charles river development": ("statestreet", "1", "Global"),
    "simcorp": ("simcorp", "3", "SimCorp_Jobs"),
    "fidelity investments": ("fmr", "1", "FidelityCareers"),
    "fidelity": ("fmr", "1", "FidelityCareers"),
}


def workday_base(tenant: str, n: str) -> str:
    return f"https://{tenant}.wd{n}.myworkdayjobs.com"


def workday_detail(role: dict, tenant: str, n: str, site: str, path: str) -> bool:
    """Reads one posting from Workday's JSON endpoint. Returns True if handled."""
    path = path.strip("/")
    if not path.startswith("job/"):
        path = "job/" + path
    try:
        r = http("GET", f"{workday_base(tenant, n)}/wday/cxs/{tenant}/{site}/{path}",
                         headers={**UA, "Accept": "application/json"}, timeout=25)
    except requests.RequestException:
        return False
    if r.status_code == 404:
        wrong_link(role, "posting not found on the company's Workday site")
        if not role.get("_wd_searched"):
            role["_wd_searched"] = True
            workday_search(role, tenant, n, site)
        role.pop("_wd_searched", None)
        return True
    if r.status_code != 200:
        return False
    info = (r.json() or {}).get("jobPostingInfo") or {}
    if not info:
        return False
    role["ats_title"] = info.get("title", "")
    role["final_url"] = info.get("externalUrl") or f"{workday_base(tenant, n)}/{site}/{path}"
    role["requisition_id"] = info.get("jobReqId", "")
    if info.get("startDate"):
        role["first_published"] = str(info["startDate"])[:10]
    if info.get("canApply") is False:
        role["link_status"], role["link_note"] = "closed", "Workday says applications are closed"
        return True
    role["link_status"] = "live"
    role["ats_confirmed"] = True
    role["ats_source"] = f"Workday ({tenant}.wd{n}.myworkdayjobs.com)"
    role["ats_checked_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes")
    role["link_note"] = "confirmed open on the company's Workday careers site"
    return True


def workday_search(role: dict, tenant: str, n: str, site: str) -> bool:
    """Finds a lead by title on the company's Workday site (for wrong/dead links)."""
    try:
        r = http("POST", f"{workday_base(tenant, n)}/wday/cxs/{tenant}/{site}/jobs",
                          headers={**UA, "Accept": "application/json", "Content-Type": "application/json"},
                          json={"appliedFacets": {}, "limit": 20, "offset": 0, "searchText": role["title"]},
                          timeout=25)
        if r.status_code != 200:
            return False
        postings = (r.json() or {}).get("jobPostings") or []
    except (requests.RequestException, ValueError):
        return False
    want = title_tokens(role["title"])
    best, best_score = None, 0.0
    for p in postings:
        got = title_tokens(p.get("title", ""))
        if want and got:
            score = len(want & got) / len(want | got)
            if score > best_score:
                best, best_score = p, score
    if not best or best_score < 0.5:
        return False
    found = workday_detail(role, tenant, n, site, best.get("externalPath", ""))
    if found:
        role["url"] = f"{workday_base(tenant, n)}/{site}{best.get('externalPath', '')}"
        role["link_wrong"] = False
        role["link_note"] = "original link was wrong; found on the company's Workday site by title"
    return found


LEVER_JOB = re.compile(r"jobs\.lever\.co/([A-Za-z0-9_.-]+)/([0-9a-f-]{36})")
ASHBY_JOB = re.compile(r"jobs\.ashbyhq\.com/([A-Za-z0-9_.%-]+)/([0-9a-f-]{36})")


def check_lever(role: dict, slug: str, job_id: str) -> bool:
    try:
        r = requests.get(f"https://api.lever.co/v0/postings/{slug}/{job_id}", timeout=20)
    except requests.RequestException:
        return False
    if r.status_code == 200:
        role.update(link_status="live", ats_confirmed=True, ats_source="lever",
                    ats_checked_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    final_url=r.json().get("hostedUrl") or role["url"], link_note="")
        return True
    if r.status_code == 404:
        role.update(link_status="closed", link_note="Lever: posting not found")
        lever_board_match(role, slug)
        return True
    return False


def check_ashby(role: dict, slug: str, job_id: str) -> bool:
    try:
        r = requests.get(f"https://api.ashbyhq.com/posting-api/job-board/{slug}", timeout=20)
    except requests.RequestException:
        return False
    if r.status_code != 200:
        return False
    jobs = r.json().get("jobs", [])
    hit = next((j for j in jobs if j.get("id") == job_id), None)
    if not hit:
        m = best_title_match(role["title"], [(j.get("title", ""), j.get("jobUrl", "")) for j in jobs])
        if m:
            _repaired(role, m[0], m[1], "Ashby")
            return True
    if hit:
        role.update(link_status="live", ats_confirmed=True, ats_source="ashby",
                    ats_checked_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    final_url=hit.get("jobUrl") or role["url"], link_note="")
    else:
        role.update(link_status="closed", link_note="Ashby: not on the company's job board")
    return True


THEIRSTACK_LOOKUPS = int(os.environ.get("THEIRSTACK_LOOKUPS") or 20)


def theirstack_lookup(role: dict) -> bool:
    """Finds the real posting by company + title in TheirStack's index.
    Costs 1 credit only when it finds a match."""
    if not os.environ.get("THEIRSTACK_API_KEY") or not role.get("company") or not role.get("title"):
        return False
    body = {"company_name_partial_match_or": [role["company"]], "job_title_or": [role["title"]],
            "posted_at_max_age_days": 60, "job_country_code_or": ["US"], "limit": 1, "page": 0}
    try:
        r = requests.post(THEIRSTACK_URL, json=body, timeout=60, headers=_ts_headers())
        r.raise_for_status()
        data = r.json().get("data", [])
    except Exception:  # noqa: BLE001
        return False
    if not data:
        return False
    j = data[0]
    url = j.get("final_url") or j.get("url")
    if not url:
        return False
    role["model_url"] = role["url"]
    role["url"], role["url_norm"] = url, normalize_url(url)
    role["verified_via"] = "theirstack"
    role["theirstack_closed"] = bool(j.get("is_closed") or j.get("date_closed"))
    return True


def ats_check(role: dict, url: str) -> bool:
    """Checks a URL against the company's hiring-system API. True if handled."""
    m = GREENHOUSE_JOB.search(url)
    if m and check_greenhouse(role, m.group(1), m.group(2)):
        return True
    w = WORKDAY_JOB.search(url)
    if w and workday_detail(role, *w.groups()):
        return True
    lv = LEVER_JOB.search(url)
    if lv and check_lever(role, *lv.groups()):
        return True
    ab = ASHBY_JOB.search(url)
    if ab and check_ashby(role, *ab.groups()):
        return True
    return False


SEARCH_PAGE = re.compile(r"/q-|[?&](q|keywords?|query|search)=|/jobs/?$|/search\b", re.I)


def check_link(role: dict) -> None:
    """Fills link_status: live | closed | dead | unreachable (incl. wrong links)."""
    role["is_aggregator_url"] = is_aggregator(role["url"])
    role["link_wrong"] = False
    role.setdefault("ats_confirmed", False)
    if role["is_aggregator_url"] and SEARCH_PAGE.search(role["url"]):
        # A search-results page is not a posting: the model may not have seen one.
        wrong_link(role, "link is a job-board search page, not a posting (role unconfirmed)")
        return
    if ats_check(role, role["url"]):
        return
    _check_page(role)
    # A Workday page always loads (an empty app shell), so if Workday's own API
    # didn't confirm the posting above, the page check proves nothing.
    if WORKDAY_JOB.search(role["url"]) and role["link_status"] == "live":
        role["link_status"], role["link_note"] = "unreachable", "Workday did not confirm the posting (may be closed)"
    # Model links often redirect (e.g. Gemini's search links) to a Workday or
    # Greenhouse page. A plain page check can't tell a real Workday posting from
    # the site's empty shell, so check the landing page with the system's API too.
    final = role.get("final_url") or ""
    if final and final != role["url"] and ats_check(role, final):
        return
    # Bad or aggregator link at a firm whose Workday site we know: look it up by title.
    if role["link_status"] != "live" or role["is_aggregator_url"] or role.get("link_wrong"):
        ck = company_key(role.get("company", ""))
        tenant = next((v for k, v in KNOWN_WORKDAY.items() if k in ck), None)
        w = WORKDAY_JOB.search(final) or WORKDAY_JOB.search(role["url"])
        if not tenant and w:
            tenant = (w.group(1), w.group(2), w.group(3))
        if tenant:
            workday_search(role, *tenant)


def _check_page(role: dict) -> None:
    """Plain page check for anything without an ATS API."""
    try:
        r = http("GET", role["url"], headers=UA, timeout=25, allow_redirects=True)
    except requests.RequestException as e:
        role["link_status"], role["link_note"] = "unreachable", type(e).__name__
        return
    role["final_url"] = r.url
    final = r.url.lower()
    if "error=true" in final or "error=" in urlsplit(final).query:
        wrong_link(role, "job board redirected with an error flag")
        return
    # A job-specific address that lands on a page without its job ID is a silent
    # redirect to the board's home page, not a live posting.
    path = urlsplit(role["url"]).path
    ids = re.findall(r"\d{6,}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", path, re.I)
    fpath = urlsplit(final).path.rstrip("/")
    shrank = fpath and len(fpath) < len(path.rstrip("/")) and path.lower().startswith(fpath)
    if (ids and not any(i.lower() in final for i in ids)) or shrank:
        # e.g. zapply.jobs/jobs/<id> -> zapply.jobs/jobs/: the posting is gone.
        wrong_link(role, "redirected away from the job's own page (posting likely removed)")
        return
    if r.status_code in (401, 403, 405, 429) or r.status_code >= 500:
        # The site blocked or rate-limited our checker; that says nothing about the job.
        role["link_status"], role["link_note"] = "unreachable", f"site blocked the check (HTTP {r.status_code})"
        return
    if r.status_code >= 400:
        role["link_status"], role["link_note"] = "dead", f"HTTP {r.status_code}"
        return
    # Read only the visible text: career sites keep phrases like "no longer
    # available" inside their scripts even on open postings.
    body = re.sub(r"(?is)<(script|style|noscript|template)[^>]*>.*?</\1>", " ", r.text[:600_000])
    body = re.sub(r"(?s)<[^>]+>", " ", body).lower()
    hit = next((s for s in CLOSED_SIGNALS if s in body), None)
    key = [w for w in title_tokens(role["title"]) if len(w) > 3]
    if hit:
        # Some career sites (e.g. Mastercard's) ship a hidden "no longer available"
        # message on open postings. If the title and an Apply button are visible
        # too, don't drop the role; flag it for a human or the Claude run.
        if key and sum(w in body for w in key) >= max(1, len(key) // 2) and "apply" in body:
            role["link_status"], role["link_note"] = "live", f"page also says '{hit}' - check it is still open"
        else:
            role["link_status"], role["link_note"] = "closed", f"page says '{hit}'"
        return
    if key and not any(w in body for w in key):
        # JS-rendered ATS pages often hide the title; don't drop, just flag.
        role["link_status"], role["link_note"] = "live", "title not found in raw HTML (JS page?) — Claude to verify"
        return
    role["link_status"], role["link_note"] = "live", ""


def on_company_system(role: dict) -> bool:
    """True if the live page is on a hiring system or on the company's own domain."""
    host = urlsplit(role.get("final_url") or role["url"]).netloc.lower()
    if any(h in host for h in ATS_HOSTS):
        return True
    # A company's own careers subdomain, even under a parent or brand name
    # (e.g. careers.exemplarluxurygroup.com for Saks Global).
    if (host.startswith("careers.") or host.startswith("jobs.")) and not is_aggregator("https://" + host):
        return True
    words = [w for w in company_key(role.get("company", "")).split() if len(w) >= 3]
    return bool(words) and words[0].replace("&", "") in host.replace("-", "")


def excluded(role: dict, spec: dict) -> bool:
    ck = company_key(role["company"])
    return any(company_key(x) == ck for x in spec.get("excluded_companies", []))


# ---------------------------------------------------------------- delivery
def _title_cell(r: dict) -> str:
    """Title as a clickable link for every live or ATS-confirmed role."""
    from html import escape
    t = escape(r.get("title", ""))
    live = r.get("verified") or r.get("ats_confirmed") or (r.get("link_status") == "live" and not r.get("link_wrong"))
    url = r.get("final_url") or r.get("url")
    return f"<a href='{escape(url, quote=True)}' style='color:#0F1F2E'>{t}</a>" if live and url else t


def escape_(t: str) -> str:
    from html import escape
    return escape(t or "")


def send_via_resend(spec: dict, filename: str, payload: dict) -> str:
    """Emails the feed as a JSON attachment. The client's Claude scheduled task
    finds it in Gmail by subject and reads the attachment."""
    import base64
    c = payload["counts"]
    subject = f"[Role Feed] {spec['client_id']} {dt.date.today().isoformat()}"
    rows = "".join(
        f"<tr><td style='font-family:Arial;padding:2px 8px'>{r['company']}<br><span style='color:#888;font-size:11px'>{escape_(r.get('industry', ''))}</span></td>"
        f"<td style='font-family:Arial;padding:2px 8px'>{_title_cell(r)}</td>"
        f"<td style='font-family:Arial;padding:2px 8px'>{'+'.join(r['source_models'])}</td>"
        f"<td style='font-family:Arial;padding:2px 8px'>{('OFF-TARGET (' + escape_(r.get('relevance_note','')) + ') · ') if r.get('relevant') is False else ''}{'VERIFIED · ' if r.get('verified') else ''}{'wrong link' if r.get('link_wrong') else ('confirmed on company ATS' if r.get('ats_confirmed') else ('page loads, posting not confirmed' if r['link_status'] == 'live' and not r.get('verified') else r['link_status']))}{' · link repaired' if r.get('model_url') else ''}</td></tr>"
        for r in payload["roles"][:40]
    )
    errs = "".join(f"<p style='font-family:Arial;color:#b00'>{k} error: {v}</p>"
                   for k, v in payload["model_errors"].items())
    html = (
        f"<p style='font-family:Arial'>Automated multi-LLM role feed for <b>{spec['client_name']}</b>. "
        f"Discovery leads only; the Claude run verifies each before anything reaches the client.</p>"
        f"<p style='font-family:Arial'>Gemini {c['raw_per_model'].get('gemini', 0)} · Claude "
        f"{c['raw_per_model'].get('claude', 'off')} · TheirStack {c['raw_per_model'].get('theirstack', 'off')} · after dedupe {c['after_dedupe']} · "
        f"<b>verified and on-target {c.get('verified_and_relevant', c['verified'])}</b> · verified {c['verified']} · off-target {c.get('off_target', 0)} · live {c['live']} · found by 2+ sources {c['multi_model']} · links repaired {c.get('repaired_on_board', 0) + c.get('repaired_by_search', 0)}</p>{errs}"
        f"<table style='border-collapse:collapse;font-size:12px'>{rows}</table>"
    )
    r = requests.post(
        "https://api.resend.com/emails",
        headers={"Authorization": f"Bearer {os.environ['RESEND_API_KEY']}",
                 "Content-Type": "application/json"},
        json={
            "from": os.environ["FEED_EMAIL_FROM"],
            "to": [os.environ["FEED_EMAIL_TO"]],
            "subject": subject,
            "html": html,
            "attachments": [{
                "filename": filename,
                "content": base64.b64encode(json.dumps(payload, indent=2).encode()).decode(),
            }],
        },
        timeout=60,
    )
    r.raise_for_status()
    return r.json().get("id", "")


# ---------------------------------------------------------------- main
SCREEN_MODEL = os.environ.get("SCREEN_MODEL") or "claude-haiku-5-5"


def relevance_screen(spec: dict, roles: list[dict]) -> str | None:
    """One cheap Claude call that marks each lead relevant or off-target for the
    client (sector, function, level). Off-target leads stay in the feed, sorted to
    the bottom with a reason. Returns an error string, or None."""
    if not roles:
        return None
    allowed = set(spec.get("allowed_industries") or [])
    if allowed:
        # Sector is a lookup, not a judgment: tag each company with a standard
        # industry and apply the client's list. Unknown companies pass to the
        # function/level screen below.
        import sectors
        tags = sectors.tag_companies([r.get("company", "") for r in roles], SCREEN_MODEL)
        for r in roles:
            tag, src = tags.get(r.get("company", ""), ("unknown", "unknown"))
            r["industry"], r["industry_source"] = tag, src
            if tag != "unknown" and tag not in allowed:
                r["relevant"] = False
                r["relevance_note"] = f"sector: {tag}"
    todo = [r for r in roles if r.get("relevant") is not False]
    if not todo or not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    sector_line = ("Sector has already been checked; judge ONLY function and level." if allowed
                   else "Judge sector, function and level.")
    leads = "\n".join(f"{i}. {r.get('company','')} | {r.get('title','')} | {r.get('location','')}"
                      for i, r in enumerate(todo))
    prompt = f"""You screen job leads for an executive career coach. {sector_line}
Be strict: a well-paid senior role in the wrong function (e.g. sales, engineering, legal,
compliance when not targeted) or the wrong level is off-target. Do not judge whether the job exists.

CANDIDATE: {spec['candidate_summary']}
TARGET FUNCTIONS: {', '.join(spec['target_functions'])}
SENIORITY: {', '.join(spec['target_seniority'])}
INDUSTRIES: {', '.join(spec['target_industries'])}
GEOGRAPHY: {spec['geography']}
EXCLUDE: {'; '.join(spec['exclusions'])}

LEADS (number. company | title | location):
{leads}

Reply with only a JSON array, one item per lead:
[{{"i": number, "relevant": true or false, "reason": "under 10 words"}}]"""
    try:
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                     "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": SCREEN_MODEL, "max_tokens": 4000,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=120)
        if r.status_code >= 400:
            return redact(f"screen HTTP {r.status_code}: {r.text[:200]}")
        text = "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")
        verdicts = extract_json_array(text, need=("i",))
    except Exception as e:  # noqa: BLE001
        return redact(f"{type(e).__name__}: {e}")[:300]
    for v in verdicts:
        try:
            i = int(v.get("i"))
        except (TypeError, ValueError):
            continue
        if 0 <= i < len(todo):
            todo[i]["relevant"] = bool(v.get("relevant"))
            todo[i]["relevance_note"] = str(v.get("reason", ""))[:120]
    return None


RESOLVE_MAX = int(os.environ.get("RESOLVE_MAX") or 8)
RESOLVE_MODEL = os.environ.get("RESOLVE_MODEL") or "claude-sonnet-5-5"


def resolve_link(role: dict) -> bool:
    """Asks Claude (with up to 3 web searches) for the posting on the company's own
    careers site, then checks that link. For on-target leads whose link failed."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    prompt = (f"Find the CURRENT job posting for \"{role['title']}\" at {role['company']}"
              f"{' (' + role['location'] + ')' if role.get('location') else ''} on the company's OWN careers "
              "site or hiring system (Workday, Greenhouse, Lever, Ashby, iCIMS, Oracle, Phenom, etc.). "
              "Not LinkedIn, Indeed or any job board. The company may post under a parent, brand "
              "or regional name (e.g. a subdomain for one office), and the exact title or level may "
              "differ slightly; accept the closest current posting for the same job. "
              "Reply with only the URL, or NONE if you cannot find it.")
    try:
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                     "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": RESOLVE_MODEL, "max_tokens": 1000,
                  "messages": [{"role": "user", "content": prompt}],
                  "tools": [{"type": CLAUDE_SEARCH_TOOL, "name": "web_search", "max_uses": 3}]},
            timeout=120)
        text = "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")
    except Exception:  # noqa: BLE001
        return False
    m = re.search(r"https?://[^\s)\]>\"']+", text)
    if not m or is_aggregator(m.group(0)):
        return False
    old_url = role["url"]
    trial = dict(role, url=m.group(0).rstrip(".,"), final_url="", link_note="")
    check_link(trial)
    trial["verified"] = is_verified(trial)
    if not trial["verified"]:
        return False
    trial.setdefault("model_url", old_url)
    trial["url_norm"] = normalize_url(trial["url"])
    trial["verified_via"] = trial.get("verified_via") or "claude_resolve"
    role.clear()
    role.update(trial)
    return True


def is_verified(r: dict) -> bool:
    return bool(r.get("ats_confirmed") or (
        r["link_status"] == "live" and not r.get("link_wrong") and not r["is_aggregator_url"]
        and on_company_system(r) and "title not found" not in r.get("link_note", "")))


def run_client(spec: dict) -> dict:
    prompt = build_prompt(spec)
    results, errors = {}, {}

    def ask(name, fn):
        for attempt in (1, 2):
            try:
                text = fn(prompt)
                roles = extract_json_array(text)
                if not roles:
                    # Answered, but not as a JSON list of roles: say so instead of a silent 0.
                    snippet = " ".join((text or "").split())[:160] or "(empty reply)"
                    return [], redact(f"no roles in reply: {snippet}")
                return roles, None
            except Exception as e:  # noqa: BLE001
                err = redact(f"{type(e).__name__}: {e}")[:300]
                if isinstance(e, requests.Timeout) or attempt == 2:
                    return [], err  # a timeout already waited TIMEOUT seconds
                time.sleep(5)
        return [], "no attempt made"

    # The models run at the same time, so a slow one doesn't hold up the others.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
        futures = {name: pool.submit(ask, name, fn) for name, fn in MODELS.items()}
    for name, fut in futures.items():
        results[name], err = fut.result()
        if err and not results[name]:
            errors[name] = err
        print(f"  {name}: {len(results[name])} roles", file=sys.stderr)

    # TheirStack's sector search was mostly off-target in testing (2026-12-01), so
    # it only runs if THEIRSTACK_DISCOVERY=1. TheirStack still repairs bad links below.
    if (spec.get("theirstack") and os.environ.get("THEIRSTACK_API_KEY")
            and os.environ.get("THEIRSTACK_DISCOVERY") == "1"):
        try:
            ts_roles = call_theirstack(spec)
        except Exception as e:  # noqa: BLE001
            ts_roles, errors["theirstack"] = [], redact(f"{type(e).__name__}: {e}")[:300]
        print(f"  theirstack: {len(ts_roles)} roles", file=sys.stderr)
        # TheirStack first, so its real link becomes each matched role's primary url.
        results = {"theirstack": ts_roles, **results}

    roles = [r for r in merge(results) if not excluded(r, spec)]
    if "theirstack" in results:
        for r in roles:
            r["index_confirmed"] = "theirstack" in r["source_models"]
            if not r["index_confirmed"]:
                r["index_note"] = "model lead not among this run's TheirStack results (a small sample) - this alone does not mean the link is wrong"
    for r in roles:
        check_link(r)
    # Second chance: a lead with a bad, dead or aggregator link is looked up in
    # TheirStack by company + title, and its real link is checked again.
    lookups = 0
    for r in roles:
        if lookups >= THEIRSTACK_LOOKUPS or r.get("ats_confirmed"):
            continue
        if r["link_status"] == "live" and not r["is_aggregator_url"] and not r.get("link_wrong"):
            continue
        if "theirstack" in r["source_models"]:
            continue
        lookups += 1
        if theirstack_lookup(r):
            check_link(r)
            r["verified_via"] = "theirstack"
    for r in roles:
        r["verified"] = is_verified(r)
        r.setdefault("verified_via", r.get("ats_source") or ("page" if r["verified"] else ""))
    screen_err = relevance_screen(spec, roles)
    if screen_err:
        errors["relevance_screen"] = screen_err
    # Last repair: on-target leads that still aren't verified get one quick web
    # search for the posting on the company's own site.
    resolved = 0
    for r in [x for x in roles if not x["verified"] and x.get("relevant") is not False
              and x["link_status"] != "closed"][:RESOLVE_MAX]:
        if resolve_link(r):
            resolved += 1
    status_rank = {"live": 0, "unreachable": 1, "closed": 2, "dead": 3}
    roles.sort(key=lambda r: (r.get("relevant") is False, not r["verified"], status_rank[r["link_status"]], -r["consensus_count"],
                              r["is_aggregator_url"]))
    return {
        "client_id": spec["client_id"],
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "models": {"gemini": GEMINI_MODEL, **({"claude": CLAUDE_MODEL} if "claude" in MODELS else {}), **({"grok": GROK_MODEL} if "grok" in MODELS else {}),
                   **({"muse": MUSE_MODEL} if "muse" in MODELS else {})},
        "model_errors": errors,
        "counts": {
            "raw_per_model": {k: len(v) for k, v in results.items()},
            "after_dedupe": len(roles),
            "live": sum(r["link_status"] == "live" for r in roles),
            "multi_model": sum(r["consensus_count"] > 1 for r in roles),
            "index_confirmed": sum(bool(r.get("index_confirmed")) for r in roles),
            "verified": sum(r["verified"] for r in roles),
            "off_target": sum(r.get("relevant") is False for r in roles),
            "verified_and_relevant": sum(r["verified"] and r.get("relevant") is not False for r in roles),
            "theirstack_lookups": lookups,
            "repaired_by_search": resolved,
            "repaired_on_board": sum(r.get("verified_via") == "board_title_match" for r in roles),
        },
        "note": "verified=true means the posting was confirmed open on the company's own hiring system or page (or via TheirStack's real link, then checked). The Claude run still opens each before it reaches any email.",
        "roles": roles,
    }


def load_specs() -> list[dict]:
    """Client specs come from the CLIENT_SPECS_JSON secret (a JSON list) so no
    client data lives in the repo. Falls back to config/*.json for local runs,
    skipping the example file."""
    raw = os.environ.get("CLIENT_SPECS_JSON", "").strip()
    if raw:
        data = json.loads(raw)
        return data if isinstance(data, list) else [data]
    paths = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "config", "*.json")))
    return [json.load(open(p)) for p in paths if not p.endswith("example_client.json")]


def main() -> int:
    dry = os.environ.get("DRY_RUN") == "1"
    only = sys.argv[1:]  # optional client ids
    rc = 0
    for spec in load_specs():
        if only and spec["client_id"] not in only:
            continue
        print(f"[{spec['client_id']}]", file=sys.stderr)
        payload = run_client(spec)
        fname = f"{spec['client_id']}_role_feed_{dt.date.today().isoformat()}.json"
        if dry:
            os.makedirs("out", exist_ok=True)
            json.dump(payload, open(os.path.join("out", fname), "w"), indent=2)
            print(f"  wrote out/{fname}", file=sys.stderr)
        else:
            print(f"  emailed {fname} (Resend id {send_via_resend(spec, fname, payload)})", file=sys.stderr)
        if len(payload["model_errors"]) == len(MODELS):
            rc = 1  # every model failed: make the GitHub run go red
    return rc


if __name__ == "__main__":
    sys.exit(main())
