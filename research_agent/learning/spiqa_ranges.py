"""Read pinned SPIQA ZIP members with byte ranges and per-member CRC validation."""

from __future__ import annotations

import io
import re
import struct
import time
import zipfile
import zlib

import requests

REPO = "google/spiqa"
REVISION = "1774b71511f029b82089a069d75328f25fbf0705"
ARCHIVE_SIZE = 32023842111
ARCHIVE_SHA256 = "83162b3385b21fa06e2e9500b7b8b11a85c44951f5bf0c18fc8d8d249d185c9f"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/train_val/SPIQA_train_val_Images.zip"
MAX_MEMBER_BYTES = 20 * 1024 * 1024


def fetch_range(
    session: requests.Session, start: int, end: int, *, url: str = URL, size: int = ARCHIVE_SIZE
) -> bytes:
    if not 0 <= start <= end < size:
        raise ValueError("ZIP 分段范围无效")
    for attempt in range(4):
        try:
            response = session.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=(30, 120))
            expected = f"bytes {start}-{end}/{size}"
            if (
                response.status_code != 206
                or response.headers.get("Content-Range") != expected
                or len(response.content) != end - start + 1
            ):
                raise ValueError("ZIP 服务器未提供指定字节范围")
            return response.content
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, session: requests.Session, *, url: str = URL, size: int = ARCHIVE_SIZE):
        self.session, self.url, self.size, self.offset = session, url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.offset, io.SEEK_END: self.size}.get(whence)
        if start is None or start + offset < 0:
            raise ValueError("invalid seek")
        self.offset = start + offset
        return self.offset

    def read(self, length=-1):
        if length is None or length < 0:
            length = self.size - self.offset
        length = min(length, max(0, self.size - self.offset))
        if not length:
            return b""
        data = fetch_range(self.session, self.offset, self.offset + length - 1, url=self.url, size=self.size)
        self.offset += length
        return data


def remote_index(session: requests.Session) -> dict[str, zipfile.ZipInfo]:
    with zipfile.ZipFile(HTTPRangeFile(session)) as archive:
        entries = archive.infolist()
    result = {info.filename: info for info in entries}
    if len(entries) != len(result):
        raise ValueError("SPIQA ZIP 包含重复条目，停止提取")
    return result


def zip_member_name(paper_id: str, figure: str, *, prefix: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", paper_id) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*\.png", figure
    ):
        raise ValueError("SPIQA 论文或图片文件名无效")
    return f"{prefix}/{paper_id}/{figure}"


def fetch_member(session: requests.Session, info: zipfile.ZipInfo) -> bytes:
    if (
        info.file_size <= 0
        or info.file_size > MAX_MEMBER_BYTES
        or info.compress_size <= 0
        or info.compress_size > MAX_MEMBER_BYTES
        or info.compress_type not in (0, 8)
        or info.flag_bits & 1
    ):
        raise ValueError("SPIQA ZIP 条目大小或压缩方式不受支持")
    # Read a small header margin once; fall back to the exact payload if the local extra field is longer.
    margin = 1024 + len(info.filename.encode("utf-8"))
    end = min(ARCHIVE_SIZE - 1, info.header_offset + 30 + margin + info.compress_size - 1)
    payload = fetch_range(session, info.header_offset, end)
    header = struct.unpack("<IHHHHHIIIHH", payload[:30])
    if header[0] != 0x04034B50 or header[3] != info.compress_type or header[2] & 1:
        raise ValueError("ZIP 条目头与索引不一致")
    start = 30 + header[-2] + header[-1]
    if start + info.compress_size > len(payload):
        payload = fetch_range(
            session, info.header_offset, info.header_offset + start + info.compress_size - 1
        )
    local_name = payload[30 : 30 + header[-2]].decode("utf-8" if header[2] & 0x800 else "cp437")
    if local_name != info.filename:
        raise ValueError("ZIP 条目名称与索引不一致")
    compressed = payload[start : start + info.compress_size]
    if info.compress_type == 0:
        raw = compressed
    else:
        decompressor = zlib.decompressobj(-15)
        raw = decompressor.decompress(compressed, info.file_size + 1)
        if not decompressor.eof or decompressor.unconsumed_tail or decompressor.unused_data:
            raise ValueError("ZIP 条目压缩数据无效")
    if (
        len(raw) != info.file_size
        or zlib.crc32(raw) & 0xFFFFFFFF != info.CRC
        or not raw.startswith(b"\x89PNG\r\n\x1a\n")
    ):
        raise ValueError("SPIQA 图片解压、CRC 或格式校验失败")
    return raw
