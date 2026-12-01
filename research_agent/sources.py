"""Public academic search and bounded, DNS-pinned document fetching.

DNS results are validated before every redirect hop. Connections use a validated
literal IP while retaining the original HTTP Host and TLS SNI/certificate name,
so an attacker cannot change DNS between validation and connection.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import socket
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any
from urllib.parse import quote, unquote, urlencode, urljoin, urlsplit

import httpx

from . import PROJECT_NAME, __version__
from .documents import MAX_DOCUMENT_BYTES, DocumentError, ParsedDocument, decode_text, parse_document

MAX_RESPONSE_BYTES = MAX_DOCUMENT_BYTES
MAX_SEARCH_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 4
TOTAL_TIMEOUT_SECONDS = 35
DNS_TIMEOUT_SECONDS = 5
EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
ARXIV_SEARCH_URL = "https://export.arxiv.org/api/query"
CROSSREF_SEARCH_URL = "https://api.crossref.org/works"
SEARCH_PROVIDER = "arXiv / Crossref / Europe PMC"
_REDIRECTS = {301, 302, 303, 307, 308}
_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".home", ".lan", ".onion")


class SourceError(ValueError):
    """An external source failed or was rejected by the network policy."""


def _public_ip(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    if not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _public_ip(str(ip.ipv4_mapped))
        # Translation/tunnelling can hide an IPv4 private destination.
        if ip.sixtofour is not None or ip.teredo is not None:
            return False
        if ip in ipaddress.IPv6Network("64:ff9b::/96") or ip in ipaddress.IPv6Network("64:ff9b:1::/48"):
            return False
    return True


async def _validated_target(url: str) -> tuple[httpx.URL, str]:
    if not isinstance(url, str) or len(url) > 8192 or re.search(r"[\x00-\x20\x7f\\]", url):
        raise SourceError("网址格式无效，不能包含空白、控制字符或反斜杠。")
    try:
        parts = urlsplit(url)
        if parts.scheme.lower() not in {"http", "https"}:
            raise SourceError("仅允许访问公共 HTTP 或 HTTPS 网址。")
        if not parts.hostname or parts.username is not None or parts.password is not None:
            raise SourceError("网址必须包含公开主机，且不能嵌入用户名或密码。")
        host = parts.hostname.rstrip(".").encode("idna").decode("ascii").lower()
        if "%" in host or host == "localhost" or host.endswith(_BLOCKED_SUFFIXES):
            raise SourceError("禁止访问本机、内网或本地域名。")
        port = parts.port if parts.port is not None else (443 if parts.scheme.lower() == "https" else 80)
        if not 1 <= port <= 65535:
            raise SourceError("网址端口无效。")
        parsed = httpx.URL(url).copy_with(host=host, fragment=None)
    except SourceError:
        raise
    except (ValueError, UnicodeError, httpx.InvalidURL) as exc:
        raise SourceError("网址格式无效。") from exc
    try:
        ipaddress.ip_address(host)
        addresses = [host]
    except ValueError:
        try:
            records = await asyncio.wait_for(
                asyncio.to_thread(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM),
                timeout=DNS_TIMEOUT_SECONDS,
            )
        except TimeoutError as exc:
            raise SourceError("网址 DNS 解析超时，请稍后重试。") from exc
        except OSError as exc:
            raise SourceError("无法解析网址的主机名，请检查地址或网络。") from exc
        addresses = list(dict.fromkeys(record[4][0] for record in records))
    if not addresses or any(not _public_ip(address) for address in addresses):
        raise SourceError("禁止访问内网、本机、链路本地、保留地址或混合解析到这些地址的域名。")
    return parsed, addresses[0]


class _PinnedTransport(httpx.AsyncBaseTransport):
    def __init__(self, target: httpx.URL, address: str):
        self.target = target
        self.address = address
        self.inner = httpx.AsyncHTTPTransport(trust_env=False, retries=0)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.host != self.target.host or request.url.port != self.target.port:
            raise SourceError("请求目标与已校验的主机不一致。")
        headers = httpx.Headers(request.headers)
        headers["Host"] = self.target.netloc.decode("ascii")
        extensions = dict(request.extensions)
        extensions["sni_hostname"] = self.target.host
        pinned = httpx.Request(
            request.method,
            request.url.copy_with(host=self.address),
            headers=headers,
            stream=request.stream,
            extensions=extensions,
        )
        return await self.inner.handle_async_request(pinned)

    async def aclose(self) -> None:
        await self.inner.aclose()


@dataclass
class _Fetched:
    url: str
    headers: httpx.Headers
    body: bytes


async def _download(url: str, max_bytes: int) -> _Fetched:
    try:
        async with asyncio.timeout(TOTAL_TIMEOUT_SECONDS):
            current = url
            visited: set[str] = set()
            for hop in range(MAX_REDIRECTS + 1):
                target, address = await _validated_target(current)
                canonical = str(target)
                if canonical in visited:
                    raise SourceError("来源发生循环重定向，无法读取。")
                visited.add(canonical)
                transport = _PinnedTransport(target, address)
                async with httpx.AsyncClient(
                    transport=transport,
                    trust_env=False,
                    follow_redirects=False,
                    timeout=httpx.Timeout(10, connect=5, pool=5),
                    headers={
                        "User-Agent": f"{PROJECT_NAME}/{__version__} (public-document-reader)",
                        "Accept-Encoding": "identity",
                    },
                ) as client:
                    async with client.stream("GET", target) as response:
                        if response.status_code in _REDIRECTS:
                            location = response.headers.get("location")
                            if not location:
                                raise SourceError("来源返回了没有目标地址的重定向。")
                            if hop == MAX_REDIRECTS:
                                raise SourceError("来源重定向次数过多。")
                            current = urljoin(canonical, location)
                            continue
                        if not 200 <= response.status_code < 300:
                            raise SourceError(f"来源服务返回 HTTP {response.status_code}，未取得可用内容。")
                        encoding = response.headers.get("content-encoding", "identity").strip().lower()
                        if encoding not in {"", "identity"}:
                            raise SourceError("来源强制返回压缩响应，无法在大小限制内安全读取。")
                        declared = response.headers.get("content-length")
                        if declared:
                            try:
                                length = int(declared)
                            except ValueError as exc:
                                raise SourceError("来源返回了无效的响应长度。") from exc
                            if length < 0:
                                raise SourceError("来源返回了无效的响应长度。")
                            if length > max_bytes:
                                raise SourceError("来源内容超过允许大小（文档上限 10 MB）。")
                        body = bytearray()
                        async for block in response.aiter_bytes(chunk_size=64 * 1024):
                            if len(body) + len(block) > max_bytes:
                                raise SourceError("来源内容超过允许大小（文档上限 10 MB）。")
                            body.extend(block)
                        return _Fetched(canonical, httpx.Headers(response.headers), bytes(body))
    except SourceError:
        raise
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise SourceError("来源请求超时，请稍后重试。") from exc
    except httpx.HTTPError as exc:
        raise SourceError("无法连接来源服务或读取响应，请检查网络后重试。") from exc
    raise SourceError("无法获取来源内容。")


class _ReadableHTML(HTMLParser):
    _IGNORE = {"script", "style", "noscript", "svg", "template", "nav", "footer", "header"}
    _BREAKS = {"p", "div", "section", "article", "main", "h1", "h2", "h3", "h4", "li", "tr", "td", "th", "br"}
    _VOID = {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.parts: list[str] = []
        self.main: list[str] = []
        self.article: list[str] = []
        self.title: list[str] = []
        self.meta: dict[str, list[str]] = {}

    def _append(self, value: str) -> None:
        if any(tag in self._IGNORE for tag in self.stack) or "head" in self.stack:
            return
        self.parts.append(value)
        if "main" in self.stack:
            self.main.append(value)
        if "article" in self.stack:
            self.article.append(value)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "meta":
            key = (attributes.get("name") or attributes.get("property") or "").lower()
            value = attributes.get("content")
            if key and value:
                self.meta.setdefault(key, []).append(value.strip())
        if tag in self._BREAKS:
            self._append("\n")
        if tag not in self._VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in self._BREAKS:
            self._append("\n")
        if tag in self.stack:
            index = len(self.stack) - 1 - self.stack[::-1].index(tag)
            del self.stack[index:]

    def handle_data(self, data: str) -> None:
        if "title" in self.stack:
            self.title.append(data)
        else:
            self._append(data)

    @staticmethod
    def clean(parts: list[str]) -> str:
        text = "".join(parts)
        lines = [re.sub(r"[\t\f\v ]+", " ", line).strip() for line in text.splitlines()]
        return "\n".join(line for line in lines if line).strip()

    def body(self) -> str:
        return self.clean(self.main) or self.clean(self.article) or self.clean(self.parts)


def _html_text(text: str) -> str:
    parser = _ReadableHTML()
    parser.feed(text)
    parser.close()
    return parser.body()


def _decode_html(data: bytes, content_type: str) -> str:
    charset = re.search(r"charset\s*=\s*[\"']?([\w.-]+)", content_type, re.I)
    if not charset:
        charset = re.search(r"charset\s*=\s*[\"']?([\w.-]+)", data[:4096].decode("ascii", "ignore"), re.I)
    if charset:
        try:
            return data.decode(charset.group(1))
        except (LookupError, UnicodeError) as exc:
            raise SourceError("网页字符编码无效，无法可靠提取正文。") from exc
    return decode_text(data)[0]


async def fetch_document(url: str) -> ParsedDocument:
    fetched = await _download(url, max_bytes=MAX_RESPONSE_BYTES)
    content_type = fetched.headers.get("content-type", "").lower()
    media_type = content_type.split(";", 1)[0].strip()
    try:
        if fetched.body.lstrip().startswith(b"%PDF-") or media_type == "application/pdf":
            filename = unquote(urlsplit(fetched.url).path.rsplit("/", 1)[-1]) or "远程文献"
            if not filename.lower().endswith(".pdf"):
                filename += ".pdf"
            document = await asyncio.to_thread(parse_document, filename, fetched.body)
        elif media_type in {"text/html", "application/xhtml+xml"} or (
            not media_type and re.search(rb"<(?:!doctype\s+html|html|head|body)\b", fetched.body[:512], re.I)
        ):
            parser = _ReadableHTML()
            parser.feed(_decode_html(fetched.body, content_type))
            parser.close()
            content = parser.body()
            if not content:
                raise SourceError("网页没有可提取正文，可能需要登录、JavaScript 或人工访问。")
            if len(content) > 2_000_000:
                raise SourceError("网页提取后的文字过多，请选择更具体的页面。")
            title = (
                parser.meta.get("citation_title")
                or parser.meta.get("og:title")
                or ["".join(parser.title).strip() or urlsplit(fetched.url).hostname or "网页文档"]
            )[0]
            publication_date = (
                parser.meta.get("citation_publication_date") or parser.meta.get("citation_date") or [""]
            )[0]
            year_match = re.match(r"^(\d{4})(?:\D|$)", publication_date)
            document = ParsedDocument(
                title[:500],
                content,
                "web",
                {
                    "content_scope": "webpage",
                    "locator_type": "character",
                    "authors": parser.meta.get("citation_author", []),
                    "doi": (parser.meta.get("citation_doi") or [""])[0],
                    "publication_date": publication_date,
                    "year": int(year_match.group(1)) if year_match else None,
                    "extraction_note": "仅提取此网页的可见正文，不保证是论文全文；脚本、导航和图片内容未提取。",
                },
            )
        elif media_type in {"text/plain", "text/markdown"}:
            document = parse_document("download.txt", fetched.body)
        else:
            raise SourceError("该网址未返回支持的 PDF、HTML 或纯文本文档。")
    except DocumentError as exc:
        raise SourceError(str(exc)) from exc
    document.metadata.update(
        url=fetched.url,
        requested_url=url,
        content_type=media_type,
        size_bytes=len(fetched.body),
    )
    return document


async def _search_europe_pmc(query: str, limit: int = 8, api_key: str = "") -> list[dict[str, Any]]:
    """Europe PMC's public core search. Abstracts remain abstracts; no LLM fallback.

    ``api_key`` is accepted for the common service interface but is neither
    required nor transmitted to this public provider.
    """
    if not isinstance(query, str) or not query.strip() or len(query) > 1000:
        raise SourceError("检索词不能为空，且不能超过 1000 个字符。")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise SourceError("检索条数必须是正整数。")
    limit = min(limit, 20)
    parameters = urlencode(
        {"query": query.strip(), "format": "json", "resultType": "core", "pageSize": limit}
    )
    fetched = await _download(f"{EUROPE_PMC_SEARCH_URL}?{parameters}", max_bytes=MAX_SEARCH_BYTES)
    try:
        payload = json.loads(fetched.body)
        records = payload["resultList"]["result"]
        if not isinstance(records, list):
            raise TypeError("result is not a list")
    except (ValueError, KeyError, TypeError) as exc:
        raise SourceError("Europe PMC 返回了无法识别的检索结果，请稍后重试。") from exc
    results: list[dict[str, Any]] = []
    identifiers: dict[str, int] = {}
    for record in records[:limit]:
        if not isinstance(record, dict) or not record.get("title"):
            raise SourceError("Europe PMC 检索结果缺少必要的文献信息。")
        doi = str(record.get("doi") or "").strip()
        article_id, source = str(record.get("id") or ""), str(record.get("source") or "")
        if doi:
            paper_url = "https://doi.org/" + quote(doi, safe="/")
        elif article_id and source:
            paper_url = f"https://europepmc.org/article/{quote(source, safe='')}/{quote(article_id, safe='')}"
        else:
            raise SourceError("Europe PMC 检索结果缺少可追溯的文献地址。")
        author_list = record.get("authorList", {})
        raw_authors = author_list.get("author", []) if isinstance(author_list, dict) else []
        authors = []
        for author in raw_authors if isinstance(raw_authors, list) else []:
            if isinstance(author, dict):
                name = (
                    author.get("fullName")
                    or author.get("collectiveName")
                    or " ".join(
                        str(author.get(key) or "").strip() for key in ("firstName", "lastName")
                    ).strip()
                )
                if name:
                    authors.append(str(name))
        if not authors and record.get("authorString"):
            authors = [part.strip() for part in str(record["authorString"]).split(",") if part.strip()]
        raw_year = str(record.get("pubYear") or "")
        year = int(raw_year) if re.fullmatch(r"\d{4}", raw_year) else None
        result = {
            "title": _html_text(str(record["title"])),
            "url": paper_url,
            "authors": authors,
            "year": year,
            "abstract": _html_text(str(record.get("abstractText") or "")),
            "doi": doi,
            "provider": "Europe PMC",
            "content_scope": "abstract" if record.get("abstractText") else "bibliographic_record",
        }
        pmcid = str(record.get("pmcid") or (article_id if source == "PMC" else ""))
        keys = (["doi:" + doi.lower()] if doi else []) + (["pmcid:" + pmcid.upper()] if pmcid else [])
        previous = next((identifiers[key] for key in keys if key in identifiers), None)
        if previous is None:
            previous = len(results)
            results.append(result)
        else:
            # PMC and MED may describe the same paper; do not count them as
            # independent evidence. Prefer the actual record with an abstract.
            existing = results[previous]
            quality = (bool(result["abstract"]), bool(result["doi"]), bool(result["authors"]))
            previous_quality = (bool(existing["abstract"]), bool(existing["doi"]), bool(existing["authors"]))
            if quality > previous_quality:
                results[previous] = result
        for key in keys:
            identifiers[key] = previous
    return results


def _arxiv_expression(query: str) -> str:
    """AND natural-language terms, preserving explicitly quoted phrases."""
    terms = [phrase or word for phrase, word in re.findall(r'"([^\"]+)"|(\S+)', query)]
    escaped = [term.replace("\\", "\\\\").replace('"', '\\"') for term in terms]
    return " AND ".join(f'all:"{term}"' for term in escaped)


async def _search_arxiv(query: str, limit: int) -> list[dict[str, Any]]:
    parameters = urlencode(
        {
            "search_query": _arxiv_expression(query),
            "start": 0,
            "max_results": limit,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    fetched = await _download(f"{ARXIV_SEARCH_URL}?{parameters}", max_bytes=MAX_SEARCH_BYTES)
    # Atom from arXiv is UTF-8. Reject DTDs/entities rather than allowing XML
    # parsers to resolve external resources or expand attacker-controlled text.
    if b"\x00" in fetched.body or re.search(rb"<!\s*(?:DOCTYPE|ENTITY)\b", fetched.body, re.I):
        raise SourceError("arXiv 返回了不安全或不支持的 XML 内容。")
    try:
        root = ET.fromstring(fetched.body)
    except ET.ParseError as exc:
        raise SourceError("arXiv 返回了无法识别的检索结果。") from exc
    atom = "{http://www.w3.org/2005/Atom}"
    if root.tag != atom + "feed":
        raise SourceError("arXiv 返回了无法识别的 Atom 文献列表。")
    results = []
    for entry in root.findall(atom + "entry")[:limit]:
        identifier = (entry.findtext(atom + "id") or "").strip()
        try:
            parsed_id = urlsplit(identifier)
        except ValueError as exc:
            raise SourceError("arXiv 文献标识格式无效。") from exc
        if "/api/errors" in parsed_id.path:
            raise SourceError("arXiv 拒绝了检索请求，请检查检索词。")
        paper_id = parsed_id.path.removeprefix("/abs/")
        if parsed_id.hostname not in {"arxiv.org", "export.arxiv.org"} or not re.fullmatch(
            r"(?:\d{4}\.\d{4,5}|[a-zA-Z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?", paper_id
        ):
            raise SourceError("arXiv 返回了无法核对的文献地址。")
        title = re.sub(r"\s+", " ", entry.findtext(atom + "title") or "").strip()
        summary = re.sub(r"\s+", " ", entry.findtext(atom + "summary") or "").strip()
        published = entry.findtext(atom + "published") or ""
        year = int(published[:4]) if re.match(r"^\d{4}-", published) else None
        if not title:
            raise SourceError("arXiv 检索结果缺少文献标题。")
        results.append(
            {
                "title": title,
                "url": "https://arxiv.org/abs/" + paper_id,
                "authors": [
                    name
                    for author in entry.findall(atom + "author")
                    if (name := (author.findtext(atom + "name") or "").strip())
                ],
                "year": year,
                "abstract": summary,
                "doi": (entry.findtext("{http://arxiv.org/schemas/atom}doi") or "").strip(),
                "provider": "arXiv",
                "content_scope": "abstract" if summary else "bibliographic_record",
            }
        )
    return results


async def _search_crossref(query: str, limit: int) -> list[dict[str, Any]]:
    parameters = urlencode({"query.bibliographic": query, "rows": limit})
    fetched = await _download(f"{CROSSREF_SEARCH_URL}?{parameters}", max_bytes=MAX_SEARCH_BYTES)
    try:
        payload = json.loads(fetched.body)
        records = payload["message"]["items"]
        if not isinstance(records, list):
            raise TypeError("items is not a list")
    except (ValueError, TypeError, KeyError) as exc:
        raise SourceError("Crossref 返回了无法识别的检索结果。") from exc
    results = []
    for record in records[:limit]:
        if not isinstance(record, dict):
            raise SourceError("Crossref 文献记录格式无效。")
        titles, doi = record.get("title"), str(record.get("DOI") or "").strip()
        if not isinstance(titles, list) or not titles or not doi:
            continue  # Incomplete records cannot become verifiable sources.
        year = None
        for field in ("published", "published-print", "published-online", "issued"):
            date = record.get(field)
            try:
                candidate = date["date-parts"][0][0]
                if isinstance(candidate, int) and 1000 <= candidate <= 9999:
                    year = candidate
                    break
            except (KeyError, IndexError, TypeError):
                continue
        authors = []
        raw_authors = record.get("author", [])
        for author in raw_authors if isinstance(raw_authors, list) else []:
            if isinstance(author, dict):
                name = (
                    author.get("name")
                    or " ".join(str(author.get(part) or "").strip() for part in ("given", "family")).strip()
                )
                if name:
                    authors.append(str(name))
        abstract = _html_text(str(record.get("abstract") or ""))
        results.append(
            {
                "title": _html_text(str(titles[0])),
                "url": "https://doi.org/" + quote(doi, safe="/"),
                "authors": authors,
                "year": year,
                "abstract": abstract,
                "doi": doi,
                "provider": "Crossref",
                "content_scope": "abstract" if abstract else "bibliographic_record",
            }
        )
    if records and not results:
        raise SourceError("Crossref 返回的记录均缺少可核对的标题或 DOI。")
    return results


async def search_papers(query: str, limit: int = 8, api_key: str = "") -> list[dict[str, Any]]:
    """Search arXiv first, falling back to Crossref/Europe PMC on service failure.

    The returned ``provider`` and ``content_scope`` are provenance metadata.
    ``fallback_from`` records failed providers when a fallback was used. A valid
    empty result is respected; no provider failure becomes synthetic evidence.
    These three public APIs do not require or receive ``api_key``.
    """
    if not isinstance(query, str) or not query.strip() or len(query) > 1000:
        raise SourceError("检索词不能为空，且不能超过 1000 个字符。")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise SourceError("检索条数必须是正整数。")
    limit = min(limit, 20)
    failures: list[tuple[str, str]] = []
    for provider, search in (
        ("arXiv", _search_arxiv),
        ("Crossref", _search_crossref),
        ("Europe PMC", _search_europe_pmc),
    ):
        try:
            results = await search(query.strip(), limit)
            if failures:
                for result in results:
                    result["fallback_from"] = [name for name, _ in failures]
            return results
        except SourceError as exc:
            failures.append((provider, str(exc)))
    raise SourceError("文献检索服务不可用。" + "；".join(f"{name}：{message}" for name, message in failures))
