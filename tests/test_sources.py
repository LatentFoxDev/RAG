import asyncio
import gzip
import json
import socket
from urllib.parse import parse_qs

import httpx
import pytest

from research_agent import sources
from research_agent.sources import SourceError, fetch_document, search_papers


def public_dns(host, port, **kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


def install_http(monkeypatch, handler, dns=public_dns):
    monkeypatch.setattr(sources.socket, "getaddrinfo", dns)
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(sources.httpx, "AsyncHTTPTransport", lambda **kwargs: transport)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.org/file",
        "http://127.0.0.1/",
        "http://10.0.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://192.168.1.1/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[64:ff9b::7f00:1]/",
        "http://[2002:7f00:1::]/",
        "http://localhost/",
        "http://localhost./",
        "http://server.local/",
        "http://metadata.google.internal/",
        "https://name:password@example.org/",
        "http://example.org:0/",
        "http://example.org:65536/",
        "http://example.org\\@127.0.0.1/",
        "http://example.org/\nHost:localhost",
        "http://[fe80::1%25eth0]/",
    ],
)
def test_private_and_ambiguous_urls_never_reach_http(monkeypatch, url):
    def handler(request):
        pytest.fail("blocked URL reached the HTTP transport")

    install_http(monkeypatch, handler)
    with pytest.raises(SourceError):
        asyncio.run(fetch_document(url))


def test_all_dns_answers_must_be_public(monkeypatch):
    def mixed_dns(host, port, **kwargs):
        return public_dns(host, port) + [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.1.2.3", port))]

    install_http(monkeypatch, lambda request: pytest.fail("unsafe DNS reached HTTP"), mixed_dns)
    with pytest.raises(SourceError, match="混合解析"):
        asyncio.run(fetch_document("https://example.org/paper"))


def test_dns_is_pinned_while_host_and_tls_name_are_preserved(monkeypatch):
    calls = []

    def rebinding_dns(host, port, **kwargs):
        calls.append(host)
        address = "93.184.216.34" if len(calls) == 1 else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

    def handler(request):
        assert request.url.host == "93.184.216.34"
        assert request.headers["host"] == "example.org"
        assert request.extensions["sni_hostname"] == "example.org"
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"Public evidence")

    install_http(monkeypatch, handler, rebinding_dns)
    parsed = asyncio.run(fetch_document("https://example.org/paper"))
    assert calls == ["example.org"]
    assert parsed.content == "Public evidence"
    assert parsed.metadata["url"] == "https://example.org/paper"


def test_redirect_to_private_address_is_rejected_before_request(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(302, headers={"location": "http://169.254.169.254/metadata"})

    install_http(monkeypatch, handler)
    with pytest.raises(SourceError, match="禁止访问"):
        asyncio.run(fetch_document("https://example.org/paper"))
    assert len(requests) == 1


def test_same_domain_redirect_resolves_and_validates_again(monkeypatch):
    resolutions = []

    def dns(host, port, **kwargs):
        resolutions.append(host)
        address = "93.184.216.34" if len(resolutions) == 1 else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

    install_http(monkeypatch, lambda request: httpx.Response(302, headers={"location": "/changed"}), dns)
    with pytest.raises(SourceError, match="禁止访问"):
        asyncio.run(fetch_document("https://example.org/original"))
    assert resolutions == ["example.org", "example.org"]


def test_public_relative_redirect_and_html_metadata(monkeypatch):
    def handler(request):
        if request.url.path == "/old":
            return httpx.Response(302, headers={"location": "/paper"})
        html = """<!doctype html><html><head><title>页面标题</title>
        <meta name="citation_title" content="A real paper">
        <meta name="citation_author" content="A. Researcher"></head><body>
        <nav>导航噪声</nav><main><h1>Study</h1><p>Actual evidence.</p>
        <script>fake evidence</script><p>Limitations remain.</p></main><footer>广告</footer>
        </body></html>"""
        return httpx.Response(
            200, headers={"content-type": "text/html; charset=utf-8"}, content=html.encode("utf-8")
        )

    install_http(monkeypatch, handler)
    parsed = asyncio.run(fetch_document("https://example.org/old"))
    assert parsed.title == "A real paper"
    assert parsed.content == "Study\nActual evidence.\nLimitations remain."
    assert parsed.kind == "web"
    assert parsed.metadata["content_scope"] == "webpage"
    assert parsed.metadata["url"] == "https://example.org/paper"
    assert parsed.metadata["requested_url"] == "https://example.org/old"
    assert parsed.metadata["authors"] == ["A. Researcher"]


class Chunks(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"a" * 20
        yield b"b" * 20


@pytest.mark.parametrize("with_length", [True, False])
def test_response_size_is_bounded_with_and_without_length(monkeypatch, with_length):
    monkeypatch.setattr(sources, "MAX_RESPONSE_BYTES", 30)
    headers = {"content-type": "text/plain"}
    if with_length:
        headers["content-length"] = "40"
    install_http(monkeypatch, lambda request: httpx.Response(200, headers=headers, stream=Chunks()))
    with pytest.raises(SourceError, match="超过允许大小"):
        asyncio.run(fetch_document("https://example.org/large"))


def test_compressed_responses_are_not_decompressed_without_bound(monkeypatch):
    install_http(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            headers={"content-type": "text/html", "content-encoding": "gzip"},
            content=gzip.compress(b"<p>content</p>"),
        ),
    )
    with pytest.raises(SourceError, match="压缩响应"):
        asyncio.run(fetch_document("https://example.org/gzip"))


@pytest.mark.parametrize("status", [401, 403, 404, 429, 500, 503])
def test_provider_failure_is_not_returned_as_a_document(monkeypatch, status):
    install_http(monkeypatch, lambda request: httpx.Response(status, text="upstream failure"))
    with pytest.raises(SourceError, match=f"HTTP {status}"):
        asyncio.run(fetch_document("https://example.org/failure"))


def test_timeout_is_actionable(monkeypatch):
    def handler(request):
        raise httpx.ReadTimeout("internal transport detail", request=request)

    install_http(monkeypatch, handler)
    with pytest.raises(SourceError, match="超时"):
        asyncio.run(fetch_document("https://example.org/slow"))


def test_total_deadline_applies_even_when_individual_chunks_are_fast(monkeypatch):
    monkeypatch.setattr(sources, "TOTAL_TIMEOUT_SECONDS", 0.01)

    async def handler(request):
        await asyncio.sleep(0.1)
        return httpx.Response(200, text="too late")

    install_http(monkeypatch, handler)
    with pytest.raises(SourceError, match="超时"):
        asyncio.run(fetch_document("https://example.org/slow"))


def test_dns_failure_has_readable_message(monkeypatch):
    def dns(*args, **kwargs):
        raise socket.gaierror("not found")

    install_http(monkeypatch, lambda request: pytest.fail("DNS failed"), dns)
    with pytest.raises(SourceError, match="无法解析"):
        asyncio.run(fetch_document("https://unknown.example/paper"))


def test_unsupported_or_empty_web_content_is_not_fabricated(monkeypatch):
    install_http(
        monkeypatch,
        lambda request: httpx.Response(
            200, headers={"content-type": "text/html"}, content=b"<script>app()</script>"
        ),
    )
    with pytest.raises(SourceError, match="没有可提取正文"):
        asyncio.run(fetch_document("https://example.org/js"))


def test_search_preserves_actual_abstract_metadata_and_caps_limit(monkeypatch):
    def handler(request):
        query = parse_qs(request.url.query.decode())
        assert query["pageSize"] == ["20"]
        assert query["resultType"] == ["core"]
        assert "secret-key" not in str(request.url)
        assert "secret-key" not in str(request.headers)
        payload = {
            "resultList": {
                "result": [
                    {
                        "title": "Evidence <i>retrieval</i>",
                        "doi": "10.1234/test",
                        "pubYear": "2024",
                        "authorList": {"author": [{"fullName": "Ada Researcher"}]},
                        "abstractText": "<p>This is only an abstract.</p><p>It has limitations.</p>",
                    },
                    {"title": "No available abstract", "id": "123", "source": "MED"},
                ]
            }
        }
        return httpx.Response(200, json=payload)

    install_http(monkeypatch, handler)
    results = asyncio.run(sources._search_europe_pmc("evidence retrieval", limit=100, api_key="secret-key"))
    assert results[0] == {
        "title": "Evidence retrieval",
        "url": "https://doi.org/10.1234/test",
        "authors": ["Ada Researcher"],
        "year": 2024,
        "abstract": "This is only an abstract.\nIt has limitations.",
        "doi": "10.1234/test",
        "provider": "Europe PMC",
        "content_scope": "abstract",
    }
    assert results[1]["abstract"] == ""
    assert results[1]["url"] == "https://europepmc.org/article/MED/123"


@pytest.mark.parametrize("payload", ["not json", "{}", json.dumps({"resultList": {"result": {}}})])
def test_bad_search_response_raises_instead_of_inventing_results(monkeypatch, payload):
    install_http(monkeypatch, lambda request: httpx.Response(200, text=payload))
    with pytest.raises(SourceError, match="无法识别"):
        asyncio.run(search_papers("retrieval"))


def test_search_service_unavailable_is_a_real_error(monkeypatch):
    install_http(monkeypatch, lambda request: httpx.Response(503))
    with pytest.raises(SourceError, match="HTTP 503"):
        asyncio.run(search_papers("retrieval"))


def test_legitimate_empty_search_is_empty(monkeypatch):
    install_http(monkeypatch, lambda request: httpx.Response(200, json={"resultList": {"result": []}}))
    assert asyncio.run(sources._search_europe_pmc("nonexistent phrase")) == []


def test_search_merges_pmc_and_med_records_without_inventing_an_abstract(monkeypatch):
    records = [
        {"id": "PMC123", "source": "PMC", "title": "One study"},
        {
            "id": "456",
            "source": "MED",
            "pmcid": "PMC123",
            "title": "One study.",
            "doi": "10.1234/one",
            "abstractText": "Actual abstract",
        },
    ]
    install_http(monkeypatch, lambda request: httpx.Response(200, json={"resultList": {"result": records}}))
    results = asyncio.run(sources._search_europe_pmc("one study"))
    assert len(results) == 1
    assert results[0]["abstract"] == "Actual abstract"
    assert results[0]["doi"] == "10.1234/one"


def test_circular_redirect_fails_without_repeated_downloads(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(302, headers={"location": "/same"})

    install_http(monkeypatch, handler)
    with pytest.raises(SourceError, match="循环重定向"):
        asyncio.run(fetch_document("https://example.org/same"))
    assert len(requests) == 1


def test_redirect_count_is_bounded(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(302, headers={"location": f"/next-{len(requests)}"})

    install_http(monkeypatch, handler)
    with pytest.raises(SourceError, match="重定向次数过多"):
        asyncio.run(fetch_document("https://example.org/start"))
    assert len(requests) == sources.MAX_REDIRECTS + 1


ARXIV_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
<entry><id>http://arxiv.org/abs/2401.01234v2</id><title>Memory\nfor Agents</title>
<published>2024-01-03T00:00:00Z</published><summary>Evidence &amp; limitations.</summary>
<author><name>Ada Author</name></author><arxiv:doi>10.1234/real-record</arxiv:doi></entry>
</feed>"""


def test_arxiv_is_primary_and_query_terms_are_encoded(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        assert request.headers["host"] == "export.arxiv.org"
        parameters = parse_qs(request.url.query.decode())
        assert parameters["search_query"] == ['all:"retrieval" AND all:"augmented generation"']
        assert parameters["max_results"] == ["20"]
        assert "secret-api-key" not in str(request.url)
        return httpx.Response(200, headers={"content-type": "application/atom+xml"}, content=ARXIV_FEED)

    install_http(monkeypatch, handler)
    results = asyncio.run(
        search_papers('retrieval "augmented generation"', limit=100, api_key="secret-api-key")
    )
    assert len(requests) == 1
    assert results == [
        {
            "title": "Memory for Agents",
            "url": "https://arxiv.org/abs/2401.01234v2",
            "authors": ["Ada Author"],
            "year": 2024,
            "abstract": "Evidence & limitations.",
            "doi": "10.1234/real-record",
            "provider": "arXiv",
            "content_scope": "abstract",
        }
    ]


def test_crossref_fallback_records_provenance_and_does_not_invent_abstract(monkeypatch):
    hosts = []

    def handler(request):
        host = request.headers["host"]
        hosts.append(host)
        if host == "export.arxiv.org":
            return httpx.Response(503)
        assert host == "api.crossref.org"
        assert parse_qs(request.url.query.decode())["query.bibliographic"] == ["agent memory"]
        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "DOI": "10.1234/example",
                            "title": ["An actual metadata record"],
                            "author": [{"given": "Ada", "family": "Researcher"}],
                            "published": {"date-parts": [[2025, 10, 1]]},
                        }
                    ]
                }
            },
        )

    install_http(monkeypatch, handler)
    results = asyncio.run(search_papers("agent memory"))
    assert hosts == ["export.arxiv.org", "api.crossref.org"]
    assert results[0]["abstract"] == ""
    assert results[0]["content_scope"] == "bibliographic_record"
    assert results[0]["year"] == 2025
    assert results[0]["authors"] == ["Ada Researcher"]
    assert results[0]["provider"] == "Crossref"
    assert results[0]["fallback_from"] == ["arXiv"]


def test_last_resort_europe_pmc_is_labelled(monkeypatch):
    def handler(request):
        if request.headers["host"] != "www.ebi.ac.uk":
            return httpx.Response(429)
        return httpx.Response(
            200,
            json={
                "resultList": {
                    "result": [
                        {"id": "123", "source": "MED", "title": "Study", "abstractText": "Abstract only"}
                    ]
                }
            },
        )

    install_http(monkeypatch, handler)
    result = asyncio.run(search_papers("study"))[0]
    assert result["provider"] == "Europe PMC"
    assert result["fallback_from"] == ["arXiv", "Crossref"]


def test_valid_empty_arxiv_does_not_claim_provider_failure(monkeypatch):
    hosts = []

    def handler(request):
        hosts.append(request.headers["host"])
        return httpx.Response(200, content='<feed xmlns="http://www.w3.org/2005/Atom"/>')

    install_http(monkeypatch, handler)
    assert asyncio.run(search_papers("rare query")) == []
    assert hosts == ["export.arxiv.org"]


@pytest.mark.parametrize(
    "body",
    [
        b'<!DOCTYPE feed [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><feed>&xxe;</feed>',
        "<!DOCTYPE feed><feed/>".encode("utf-16"),
    ],
)
def test_arxiv_xml_entities_are_rejected_before_parsing(monkeypatch, body):
    install_http(monkeypatch, lambda request: httpx.Response(200, content=body))
    monkeypatch.setattr(sources.ET, "fromstring", lambda value: pytest.fail("unsafe XML reached parser"))
    with pytest.raises(SourceError, match="不安全"):
        asyncio.run(sources._search_arxiv("test", 1))


def test_arxiv_error_feed_is_not_a_paper(monkeypatch):
    body = (
        '<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/api/errors#1</id>'
        "<title>Error</title><summary>bad query</summary></entry></feed>"
    )
    install_http(monkeypatch, lambda request: httpx.Response(200, content=body))
    with pytest.raises(SourceError, match="拒绝了检索请求"):
        asyncio.run(sources._search_arxiv("test", 1))
