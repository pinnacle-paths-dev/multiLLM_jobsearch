import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import feed

GEMINI_TEXT = """```json
[{"title":"Director, Marketing Operations","company":"Braze, Inc.","url":"https://job-boards.greenhouse.io/braze/jobs/123?gh_src=abc&utm_source=x","location":"New York, NY","posted_date":"2026-11-20","comp":"not disclosed","why_fit":"AEP/AJO depth"},
 {"title":"VP Partner Marketing","company":"Current Employer Inc","url":"https://example.com/jobs/9","location":"NYC","posted_date":"unknown","comp":"","why_fit":"x"}]
```"""
GROK_TEXT = """Here you go:
[{"title":"Sr. Director Marketing Operations","company":"Braze","url":"https://www.linkedin.com/jobs/view/555","location":"NYC","posted_date":"unknown","comp":"$220K-$260K","why_fit":"ops leader"},
 {"title":"Head of Demand Generation","company":"Klaviyo","url":"https://job-boards.greenhouse.io/klaviyo/jobs/77","location":"Remote","posted_date":"2026-11-18","comp":"not disclosed","why_fit":"demand gen"}]"""

MUSE_TEXT = """[{"title":"Head of Demand Generation","company":"Klaviyo","url":"https://job-boards.greenhouse.io/klaviyo/jobs/77","location":"Remote","posted_date":"2026-11-20","comp":"not disclosed","why_fit":"muse"}]"""


def test_pipeline():
    spec = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config", "example_client.json")))
    orig_models, orig_check = feed.MODELS, feed.check_link
    feed.MODELS = {"gemini": lambda p: GEMINI_TEXT, "grok": lambda p: GROK_TEXT, "muse": lambda p: MUSE_TEXT}
    feed.check_link = lambda r: r.update(link_status="live", link_note="", is_aggregator_url=feed.is_aggregator(r["url"]))
    try:
        out = feed.run_client(spec)
    finally:
        feed.MODELS, feed.check_link = orig_models, orig_check
    roles = out["roles"]
    assert out["counts"]["raw_per_model"] == {"gemini": 2, "grok": 2, "muse": 1}
    klaviyo = [r for r in roles if r["company"] == "Klaviyo"][0]
    assert klaviyo["source_models"] == ["grok", "muse"], "Muse role should merge with Grok's"
    assert not any(r["company"] == "Current Employer Inc" for r in roles), "excluded company leaked"
    braze = [r for r in roles if "braze" in r["company"].lower()]
    assert len(braze) == 1, "Braze duplicate not merged"
    b = braze[0]
    assert b["consensus_count"] == 2 and b["source_models"] == ["gemini", "grok"]
    assert b["comp"] == "$220K-$260K", "comp not backfilled from second model"
    assert "gh_src" not in b["url_norm"] and "utm" not in b["url_norm"]
    assert roles[0] is b, "multi-model role should rank first"
    assert len(roles) == 2
    assert "Current Employer Inc" in spec["excluded_companies"]
    assert "Today is" in feed.build_prompt(spec)
    print(json.dumps(out["counts"]), "OK")

def test_monish_regressions():
    """Cases Nirbhay caught by hand on 2026-12-01."""
    from unittest import mock
    import feed

    class Page:
        status_code = 200
        url = "https://careers.mastercard.com/us/en/job/R-291974/Director-Finance-Business-Partner"
        text = ("<script>var m='This job is no longer available';</script>"
                "<h1>Director, Finance Business Partner</h1><button>Apply</button>")
    role = {"title": "Director, Finance Business Partner", "company": "Mastercard", "url": Page.url}
    with mock.patch.object(feed.requests, "get", return_value=Page()):
        feed.check_link(role)
    assert role["link_status"] == "live" and feed.on_company_system(role), role

    class Blocked(Page):
        status_code = 429
    feed.RETRY_DELAYS = (0,)
    r2 = {"title": "VP FP&A", "company": "Shake Shack", "url": "https://example.com/x"}
    with mock.patch.object(feed.requests, "get", return_value=Blocked()):
        feed._check_page(r2)
    assert r2["link_status"] == "unreachable", r2

    r3 = {"title": "Director FP&A", "company": "Mastercard",
          "url": "https://jobs.strategicfinancecareers.com/jobs/x"}
    assert feed.is_aggregator(r3["url"]) and not feed.on_company_system(r3)

    class Missing:
        status_code = 404
        def json(self): return {}
    r4 = {"title": "SVP Finance Transformation", "company": "Mastercard", "url": "x"}
    with mock.patch.object(feed.requests, "get", return_value=Missing()), \
         mock.patch.object(feed, "workday_search", return_value=False):
        assert feed.workday_detail(r4, "mastercard", "1", "CorporateCareers", "job/SVP_R-1")
    assert r4["link_wrong"] and r4["link_status"] == "unreachable", r4
    print("monish regressions ok")


def test_retry_and_screen():
    import os
    from unittest import mock
    import feed
    feed.RETRY_DELAYS = (0, 0)

    class R:
        def __init__(self, code, data=None): self.status_code, self._d, self.headers = code, data or {}, {}
        def json(self): return self._d
    seq = [R(429), R(200, {"ok": 1})]
    with mock.patch.object(feed.requests, "get", side_effect=seq):
        assert feed.http("GET", "https://x").status_code == 200

    os.environ["ANTHROPIC_API_KEY"] = "test"
    roles = [{"company": "BlackRock", "title": "Director, Aladdin Product", "location": "NY"},
             {"company": "Deepgram", "title": "Director of Research, TTS", "location": "SF"}]
    reply = {"content": [{"type": "text", "text": '[{"i":0,"relevant":true,"reason":"asset manager"},{"i":1,"relevant":false,"reason":"wrong sector"}]'}]}
    spec = {"candidate_summary": "x", "target_functions": ["a"], "target_seniority": ["b"],
            "target_industries": ["c"], "geography": "d", "exclusions": ["e"]}
    with mock.patch.object(feed.requests, "post", return_value=R(200, reply)):
        assert feed.relevance_screen(spec, roles) is None
    assert roles[0]["relevant"] and roles[1]["relevant"] is False
    del os.environ["ANTHROPIC_API_KEY"]
    print("retry + screen ok")


def test_sector_tags():
    import os, tempfile
    from unittest import mock
    import feed, sectors
    sectors.CACHE_PATH = os.path.join(tempfile.mkdtemp(), "c.json")
    sectors._sec_names = {"cisco systems": 858877}
    assert sectors.sic_to_tag(6282) == "Investment Management"
    assert sectors.sic_to_tag(3576) == "Computer Hardware Manufacturing"

    class R:
        def __init__(self, d): self._d = d
        def json(self): return self._d
    with mock.patch.object(sectors.requests, "get", return_value=R({"sic": "3576"})), \
         mock.patch.object(sectors, "haiku_tags", return_value={"Deepgram": "Software Development"}):
        tags = sectors.tag_companies(["BlackRock", "Cisco Systems", "Deepgram", "Nobody LLC"], "m")
    assert tags["BlackRock"] == ("Investment Management", "override")
    assert tags["Cisco Systems"] == ("Computer Hardware Manufacturing", "sec")
    assert tags["Deepgram"] == ("Software Development", "claude")
    assert tags["Nobody LLC"][0] == "unknown"
    assert sectors.load_cache()["deepgram"] == "Software Development"

    spec = {"allowed_industries": ["Investment Management", "Financial Software & Data"],
            "candidate_summary": "x", "target_functions": ["a"], "target_seniority": ["b"],
            "target_industries": ["c"], "geography": "d", "exclusions": ["e"]}
    roles = [{"company": "BlackRock", "title": "Director, Aladdin"},
             {"company": "Cisco Systems", "title": "Leader, Enterprise"}]
    with mock.patch.object(sectors, "tag_companies", return_value={
            "BlackRock": ("Investment Management", "override"),
            "Cisco Systems": ("Computer Hardware Manufacturing", "sec")}):
        feed.relevance_screen(spec, roles)   # no API key: sector rule only
    assert roles[1]["relevant"] is False and "sector" in roles[1]["relevance_note"]
    assert roles[0].get("relevant") is not False
    print("sector tags ok")


def test_link_repairs():
    """Real cases from 2026-12-03 that Nirbhay found by hand."""
    from unittest import mock
    import feed
    feed.RETRY_DELAYS = (0,)

    class R:
        def __init__(self, code, data=None, text="", url=""):
            self.status_code, self._d, self.text, self.url, self.headers = code, data or {}, text, url, {}
        def json(self): return self._d

    board = {"jobs": [{"title": "Senior Director, Corporate FP&A", "id": 6234231004,
                       "absolute_url": "https://job-boards.greenhouse.io/grafanalabs/jobs/6234231004"},
                      {"title": "Staff Engineer", "id": 1, "absolute_url": "x"}]}
    def gh(url, **kw):
        return R(200, board) if url.endswith("/jobs") else R(404)
    role = {"title": "Senior Director, Corporate FP&A", "company": "Grafana Labs",
            "url": "https://job-boards.greenhouse.io/grafanalabs/jobs/6251116004"}
    with mock.patch.object(feed.requests, "get", side_effect=gh):
        feed.check_link(role)
    assert role["url"].endswith("6234231004") and role["ats_confirmed"] and not role["link_wrong"], role
    assert role["model_url"].endswith("6251116004")

    saks = {"title": "VP, Corporate Finance & FP&A", "company": "Saks Global",
            "url": "https://careers.exemplarluxurygroup.com/us/en/job/R-108705/VP-Corporate-Finance-FP-A",
            "link_status": "live", "is_aggregator_url": False}
    assert feed.on_company_system(saks)
    assert not feed.on_company_system({"company": "X", "url": "https://www.indeed.com/q-x"})
    print("link repairs ok")


def test_pavan_cases():
    """Cases Nirbhay found on 2026-12-03."""
    from unittest import mock
    import feed
    feed.RETRY_DELAYS = (0,)

    class R:
        def __init__(self, code, text="", url=""):
            self.status_code, self.text, self.url, self.headers = code, text, url, {}
        def json(self): return {}
    r = {"title": "Executive Director, Global Technology Strategy", "company": "JPMorgan Chase",
         "url": "https://example-board.com/jobs/15cef3e2-2d8a-4c84-9e09-cef405f100fd/", "is_aggregator_url": False}
    with mock.patch.object(feed.requests, "get", return_value=R(200, "Entry level jobs", "https://example-board.com/jobs/")):
        feed._check_page(r)
    assert r["link_wrong"], r

    ms = {"title": "Chief of Staff for CIO", "company": "Morgan Stanley",
          "url": "https://ms.wd5.myworkdayjobs.com/External/job/New-York/Chief-of-Staff_PT-JR046199"}
    shell = R(200, "<html>Workday</html>", ms["url"])
    with mock.patch.object(feed, "workday_detail", return_value=False), \
         mock.patch.object(feed.requests, "get", return_value=shell):
        feed.check_link(ms)
    assert ms["link_status"] == "unreachable", ms
    print("pavan cases ok")


def test_search_pages_and_hidden_closed_text():
    from unittest import mock
    import feed
    r = {"title": "Senior Director, FP&A", "company": "Rhone Apparel",
         "url": "https://www.indeed.com/q-senior-director-l-stamford,-ct-jobs.html"}
    feed.check_link(r)
    assert r["link_wrong"], r

    class P:
        status_code, headers = 200, {}
        url = "https://careers.mastercard.com/us/en/job/R-295140/Vice-President-Financial-Planning-Analysis"
        text = ("<div class='hidden'>This job is no longer available</div>"
                "<h1>Vice President, Financial Planning &amp; Analysis</h1><a>Apply now</a>")
    m = {"title": "Vice President, Financial Planning & Analysis", "company": "Mastercard", "url": P.url,
         "is_aggregator_url": False}
    with mock.patch.object(feed.requests, "get", return_value=P()):
        feed._check_page(m)
    assert m["link_status"] == "live", m
    print("search pages + hidden closed text ok")


if __name__ == "__main__":
    test_pipeline()


class _Resp:
    def __init__(self, status=200, url="", text="", data=None):
        self.status_code, self.url, self.text, self._d = status, url, text, data
    def json(self):
        return self._d


def test_link_checks():
    import feed as f
    real = {"title": "Director, Product & Technology Operations", "first_published": "2026-08-11T11:41:14-04:00",
            "absolute_url": "https://boards.greenhouse.io/acme/jobs/7854596003"}
    def fake_get(url, **k):
        if "boards-api.greenhouse.io/v1/boards/acme/jobs/7854596003" in url:
            return _Resp(200, url, "", real)
        if "boards-api.greenhouse.io" in url:
            return _Resp(404, url)
        if "careers.example.com/jobs/123456789" in url:   # silent redirect to board home
            return _Resp(200, "https://careers.example.com/search", "<html>All jobs</html>")
        return _Resp(200, url, "<html>Director of Marketing Operations</html>")
    orig = f.requests.get
    f.requests.get = fake_get
    try:
        a = {"title": "Director, Product & Technology Operations", "url": "https://job-boards.greenhouse.io/acme/jobs/7854596003"}
        b = {"title": "SimCorp Partnership Lead", "url": "https://job-boards.greenhouse.io/acme/jobs/4567890"}
        c = {"title": "Head of Data", "url": "https://careers.example.com/jobs/123456789"}
        d = {"title": "Director of Marketing Operations", "url": "https://jobs.lever.co/acme/abc"}
        for r in (a, b, c, d):
            f.check_link(r)
        assert a["link_status"] == "live" and a["first_published"] == "2026-08-11" and not a["link_wrong"]
        assert b["link_status"] == "unreachable" and b["link_wrong"], b
        assert c["link_status"] == "unreachable" and c["link_wrong"], c
        assert d["link_status"] == "live" and not d["link_wrong"], d
        print("link checks OK")
    finally:
        f.requests.get = orig


def test_monish_regressions():
    """Cases Nirbhay caught by hand on 2026-12-01."""
    from unittest import mock
    import feed

    class Page:
        status_code = 200
        url = "https://careers.mastercard.com/us/en/job/R-291974/Director-Finance-Business-Partner"
        text = ("<script>var m='This job is no longer available';</script>"
                "<h1>Director, Finance Business Partner</h1><button>Apply</button>")
    role = {"title": "Director, Finance Business Partner", "company": "Mastercard", "url": Page.url}
    with mock.patch.object(feed.requests, "get", return_value=Page()):
        feed.check_link(role)
    assert role["link_status"] == "live" and feed.on_company_system(role), role

    class Blocked(Page):
        status_code = 429
    feed.RETRY_DELAYS = (0,)
    r2 = {"title": "VP FP&A", "company": "Shake Shack", "url": "https://example.com/x"}
    with mock.patch.object(feed.requests, "get", return_value=Blocked()):
        feed._check_page(r2)
    assert r2["link_status"] == "unreachable", r2

    r3 = {"title": "Director FP&A", "company": "Mastercard",
          "url": "https://jobs.strategicfinancecareers.com/jobs/x"}
    assert feed.is_aggregator(r3["url"]) and not feed.on_company_system(r3)

    class Missing:
        status_code = 404
        def json(self): return {}
    r4 = {"title": "SVP Finance Transformation", "company": "Mastercard", "url": "x"}
    with mock.patch.object(feed.requests, "get", return_value=Missing()), \
         mock.patch.object(feed, "workday_search", return_value=False):
        assert feed.workday_detail(r4, "mastercard", "1", "CorporateCareers", "job/SVP_R-1")
    assert r4["link_wrong"] and r4["link_status"] == "unreachable", r4
    print("monish regressions ok")


if __name__ == "__main__":
    test_link_checks()


def test_muse_and_redact():
    import os
    import feed as f
    reply = {"output": [{"type": "web_search_call"},
                        {"type": "message", "content": [{"type": "output_text", "text": MUSE_TEXT}]}]}
    assert f.extract_json_array(f.responses_text(reply))[0]["company"] == "Klaviyo"
    os.environ["MUSE_API_KEY"] = "LLM_1234567890_secretvalue"
    leaked = "HTTPError 404 for url: https://x/jobs?api_key=LLM_1234567890_secretvalue&page=0"
    clean = f.redact(leaked)
    assert "secretvalue" not in clean and "[REDACTED]" in clean, clean
    assert "secretvalue" not in f.redact("Bearer LLM_1234567890_secretvalue failed")
    del os.environ["MUSE_API_KEY"]
    print("muse + redact OK")


def test_monish_regressions():
    """Cases Nirbhay caught by hand on 2026-12-01."""
    from unittest import mock
    import feed

    class Page:
        status_code = 200
        url = "https://careers.mastercard.com/us/en/job/R-291974/Director-Finance-Business-Partner"
        text = ("<script>var m='This job is no longer available';</script>"
                "<h1>Director, Finance Business Partner</h1><button>Apply</button>")
    role = {"title": "Director, Finance Business Partner", "company": "Mastercard", "url": Page.url}
    with mock.patch.object(feed.requests, "get", return_value=Page()):
        feed.check_link(role)
    assert role["link_status"] == "live" and feed.on_company_system(role), role

    class Blocked(Page):
        status_code = 429
    feed.RETRY_DELAYS = (0,)
    r2 = {"title": "VP FP&A", "company": "Shake Shack", "url": "https://example.com/x"}
    with mock.patch.object(feed.requests, "get", return_value=Blocked()):
        feed._check_page(r2)
    assert r2["link_status"] == "unreachable", r2

    r3 = {"title": "Director FP&A", "company": "Mastercard",
          "url": "https://jobs.strategicfinancecareers.com/jobs/x"}
    assert feed.is_aggregator(r3["url"]) and not feed.on_company_system(r3)

    class Missing:
        status_code = 404
        def json(self): return {}
    r4 = {"title": "SVP Finance Transformation", "company": "Mastercard", "url": "x"}
    with mock.patch.object(feed.requests, "get", return_value=Missing()), \
         mock.patch.object(feed, "workday_search", return_value=False):
        assert feed.workday_detail(r4, "mastercard", "1", "CorporateCareers", "job/SVP_R-1")
    assert r4["link_wrong"] and r4["link_status"] == "unreachable", r4
    print("monish regressions ok")


if __name__ == "__main__":
    test_muse_and_redact()


def test_workday():
    import feed as f
    detail = {"jobPostingInfo": {"title": "Head of Product, Private Markets", "jobReqId": "R-123",
                                 "startDate": "2026-11-20", "canApply": True,
                                 "externalUrl": "https://statestreet.wd1.myworkdayjobs.com/Global/job/Boston/Head-of-Product_R-123"}}
    closed = {"jobPostingInfo": {"title": "Old Role", "jobReqId": "R-9", "canApply": False}}
    def fake_get(url, **k):
        if "/wday/cxs/statestreet/Global/job/Boston/Head-of-Product_R-123" in url:
            return _Resp(200, url, "", detail)
        if "/wday/cxs/fmr/FidelityCareers/job/X/Old_R-9" in url:
            return _Resp(200, url, "", closed)
        if "careers.statestreet.com" in url:
            return _Resp(404, url, "")
        return _Resp(404, url, "")
    def fake_post(url, json=None, **k):
        assert "/wday/cxs/statestreet/Global/jobs" in url and json["searchText"]
        return _Resp(200, url, "", {"jobPostings": [
            {"title": "Associate, Fund Accounting", "externalPath": "/job/Boston/Assoc_R-1"},
            {"title": "Head of Product, Private Markets", "externalPath": "/job/Boston/Head-of-Product_R-123"}]})
    og, op = f.requests.get, f.requests.post
    f.requests.get, f.requests.post = fake_get, fake_post
    try:
        a = {"title": "Head of Product, Private Markets", "company": "State Street",
             "url": "https://statestreet.wd1.myworkdayjobs.com/en-US/Global/job/Boston/Head-of-Product_R-123"}
        b = {"title": "Head of Product, Private Markets", "company": "State Street / Charles River Development",
             "url": "https://careers.statestreet.com/jobs/999999999"}   # dead link -> found by title
        c = {"title": "Old Role", "company": "Fidelity Investments",
             "url": "https://fmr.wd1.myworkdayjobs.com/FidelityCareers/job/X/Old_R-9"}
        for r in (a, b, c):
            f.check_link(r)
        assert a["link_status"] == "live" and a["ats_confirmed"] and a["requisition_id"] == "R-123", a
        assert a["first_published"] == "2026-11-20"
        assert b["link_status"] == "live" and b["ats_confirmed"] and "Head-of-Product_R-123" in b["url"], b
        assert c["link_status"] == "closed" and not c["ats_confirmed"], c
        print("workday OK")
    finally:
        f.requests.get, f.requests.post = og, op


def test_monish_regressions():
    """Cases Nirbhay caught by hand on 2026-12-01."""
    from unittest import mock
    import feed

    class Page:
        status_code = 200
        url = "https://careers.mastercard.com/us/en/job/R-291974/Director-Finance-Business-Partner"
        text = ("<script>var m='This job is no longer available';</script>"
                "<h1>Director, Finance Business Partner</h1><button>Apply</button>")
    role = {"title": "Director, Finance Business Partner", "company": "Mastercard", "url": Page.url}
    with mock.patch.object(feed.requests, "get", return_value=Page()):
        feed.check_link(role)
    assert role["link_status"] == "live" and feed.on_company_system(role), role

    class Blocked(Page):
        status_code = 429
    feed.RETRY_DELAYS = (0,)
    r2 = {"title": "VP FP&A", "company": "Shake Shack", "url": "https://example.com/x"}
    with mock.patch.object(feed.requests, "get", return_value=Blocked()):
        feed._check_page(r2)
    assert r2["link_status"] == "unreachable", r2

    r3 = {"title": "Director FP&A", "company": "Mastercard",
          "url": "https://jobs.strategicfinancecareers.com/jobs/x"}
    assert feed.is_aggregator(r3["url"]) and not feed.on_company_system(r3)

    class Missing:
        status_code = 404
        def json(self): return {}
    r4 = {"title": "SVP Finance Transformation", "company": "Mastercard", "url": "x"}
    with mock.patch.object(feed.requests, "get", return_value=Missing()), \
         mock.patch.object(feed, "workday_search", return_value=False):
        assert feed.workday_detail(r4, "mastercard", "1", "CorporateCareers", "job/SVP_R-1")
    assert r4["link_wrong"] and r4["link_status"] == "unreachable", r4
    print("monish regressions ok")


if __name__ == "__main__":
    test_workday()


def test_muse_fallback():
    import os
    import feed as f
    seen = []
    def fake_post(url, json=None, **k):
        seen.append(json["model"])
        if json["model"] == "muse-spark-1.3":
            return _Resp(404, url, '{"error":{"code":"model_not_found"}}')
        return _Resp(200, url, "", {"output_text": MUSE_TEXT})
    op = f.requests.post
    f.requests.post = fake_post
    os.environ["MUSE_API_KEY"] = "LLM_test_key_123"
    try:
        out = f.call_muse("p")
        assert seen == ["muse-spark-1.3", "muse-spark-1.2"], seen
        assert "Klaviyo" in out
        print("muse fallback OK")
    finally:
        f.requests.post = op
        del os.environ["MUSE_API_KEY"]


def test_monish_regressions():
    """Cases Nirbhay caught by hand on 2026-12-01."""
    from unittest import mock
    import feed

    class Page:
        status_code = 200
        url = "https://careers.mastercard.com/us/en/job/R-291974/Director-Finance-Business-Partner"
        text = ("<script>var m='This job is no longer available';</script>"
                "<h1>Director, Finance Business Partner</h1><button>Apply</button>")
    role = {"title": "Director, Finance Business Partner", "company": "Mastercard", "url": Page.url}
    with mock.patch.object(feed.requests, "get", return_value=Page()):
        feed.check_link(role)
    assert role["link_status"] == "live" and feed.on_company_system(role), role

    class Blocked(Page):
        status_code = 429
    feed.RETRY_DELAYS = (0,)
    r2 = {"title": "VP FP&A", "company": "Shake Shack", "url": "https://example.com/x"}
    with mock.patch.object(feed.requests, "get", return_value=Blocked()):
        feed._check_page(r2)
    assert r2["link_status"] == "unreachable", r2

    r3 = {"title": "Director FP&A", "company": "Mastercard",
          "url": "https://jobs.strategicfinancecareers.com/jobs/x"}
    assert feed.is_aggregator(r3["url"]) and not feed.on_company_system(r3)

    class Missing:
        status_code = 404
        def json(self): return {}
    r4 = {"title": "SVP Finance Transformation", "company": "Mastercard", "url": "x"}
    with mock.patch.object(feed.requests, "get", return_value=Missing()), \
         mock.patch.object(feed, "workday_search", return_value=False):
        assert feed.workday_detail(r4, "mastercard", "1", "CorporateCareers", "job/SVP_R-1")
    assert r4["link_wrong"] and r4["link_status"] == "unreachable", r4
    print("monish regressions ok")


if __name__ == "__main__":
    test_muse_fallback()


def test_theirstack():
    import os
    from unittest import mock
    import feed

    class R:
        status_code = 200
        def raise_for_status(self): pass
        def json(self):
            return {"data": [{"job_title": "Director, Transformation Office", "company_object": {"name": "DTCC"},
                              "url": "https://www.linkedin.com/jobs/view/1", "final_url": "https://dtcc.wd1.myworkdayjobs.com/x/job/1",
                              "locations": [{"display_name": "Jersey City, NJ"}], "date_posted": "2026-11-25"}]}

    os.environ["THEIRSTACK_API_KEY"] = "test"
    spec = {"recency_days": 14, "excluded_companies": [], "theirstack_min_salary": 250000}
    with mock.patch.object(feed.requests, "post", return_value=R()):
        ts = feed.call_theirstack(spec)
    assert ts[0]["url"].startswith("https://dtcc.wd1"), ts
    merged = feed.merge({"theirstack": ts, "grok": [
        {"title": "Director Transformation Office", "company": "DTCC", "url": "https://dtcc.com/made-up"}]})
    assert len(merged) == 1 and merged[0]["source_models"] == ["theirstack", "grok"]
    assert merged[0]["url"].startswith("https://dtcc.wd1")
    del os.environ["THEIRSTACK_API_KEY"]
    print("theirstack ok")


def test_claude_and_verification():
    import os
    from unittest import mock
    import feed

    class Resp:
        def __init__(self, status, data=None, text=""):
            self.status_code, self._d, self.text, self.url = status, data or {}, text, ""
        def json(self): return self._d
        def raise_for_status(self):
            if self.status_code >= 400: raise RuntimeError(self.status_code)

    os.environ["ANTHROPIC_API_KEY"] = "test"
    reply = {"content": [{"type": "server_tool_use"}, {"type": "text", "text": '[{"title": "Director, AI Strategy",'},
                         {"type": "text", "text": ' "company": "Acme", "url": "https://jobs.lever.co/acme/11111111-2222-3333-4444-555555555555"}]'}]}
    with mock.patch.object(feed.requests, "post", return_value=Resp(200, reply)):
        roles = feed.extract_json_array(feed.call_claude("p"))
    assert roles[0]["company"] == "Acme", roles

    role = {"title": "Director, AI Strategy", "company": "Acme", "url": roles[0]["url"]}
    with mock.patch.object(feed.requests, "get", return_value=Resp(200, {"hostedUrl": "https://jobs.lever.co/acme/x"})):
        feed.check_link(role)
    assert role["ats_confirmed"] and role["ats_source"] == "lever", role

    os.environ["THEIRSTACK_API_KEY"] = "test"
    bad = {"title": "Head of AI", "company": "Beta", "url": "https://made.up/job/1", "url_norm": ""}
    found = {"data": [{"final_url": "https://boards.greenhouse.io/beta/jobs/42", "url": "x"}]}
    with mock.patch.object(feed.requests, "post", return_value=Resp(200, found)):
        assert feed.theirstack_lookup(bad)
    assert bad["url"].endswith("/42") and bad["model_url"] == "https://made.up/job/1"
    del os.environ["ANTHROPIC_API_KEY"], os.environ["THEIRSTACK_API_KEY"]
    print("claude + verification ok")


def test_monish_regressions():
    """Cases Nirbhay caught by hand on 2026-12-01."""
    from unittest import mock
    import feed

    class Page:
        status_code = 200
        url = "https://careers.mastercard.com/us/en/job/R-291974/Director-Finance-Business-Partner"
        text = ("<script>var m='This job is no longer available';</script>"
                "<h1>Director, Finance Business Partner</h1><button>Apply</button>")
    role = {"title": "Director, Finance Business Partner", "company": "Mastercard", "url": Page.url}
    with mock.patch.object(feed.requests, "get", return_value=Page()):
        feed.check_link(role)
    assert role["link_status"] == "live" and feed.on_company_system(role), role

    class Blocked(Page):
        status_code = 429
    feed.RETRY_DELAYS = (0,)
    r2 = {"title": "VP FP&A", "company": "Shake Shack", "url": "https://example.com/x"}
    with mock.patch.object(feed.requests, "get", return_value=Blocked()):
        feed._check_page(r2)
    assert r2["link_status"] == "unreachable", r2

    r3 = {"title": "Director FP&A", "company": "Mastercard",
          "url": "https://jobs.strategicfinancecareers.com/jobs/x"}
    assert feed.is_aggregator(r3["url"]) and not feed.on_company_system(r3)

    class Missing:
        status_code = 404
        def json(self): return {}
    r4 = {"title": "SVP Finance Transformation", "company": "Mastercard", "url": "x"}
    with mock.patch.object(feed.requests, "get", return_value=Missing()), \
         mock.patch.object(feed, "workday_search", return_value=False):
        assert feed.workday_detail(r4, "mastercard", "1", "CorporateCareers", "job/SVP_R-1")
    assert r4["link_wrong"] and r4["link_status"] == "unreachable", r4
    print("monish regressions ok")


if __name__ == "__main__":
    test_theirstack()
    test_claude_and_verification()
    test_monish_regressions()
    test_retry_and_screen()
    test_sector_tags()
    test_link_repairs()
    test_pavan_cases()
    test_search_pages_and_hidden_closed_text()

