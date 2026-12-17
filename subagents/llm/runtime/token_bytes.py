"""Byte pieces of Hugging Face ByteLevel BPE tokenizers.

A generation-time rule works on the bytes each token writes, not on decoded text: a token may carry a value's
end, a key's start and a closer together. ByteLevel tokenizers store every base vocabulary token as visible
Unicode characters, one per byte (GPT-2's ``bytes_to_unicode``); added non-special tokens write their UTF-8
content and special tokens write no bytes (end of sequence included).
"""
from __future__ import annotations

from typing import Any


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte-to-visible-Unicode map used by ByteLevel BPE."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def hf_byte_pieces(tokenizer: Any) -> list[bytes]:
    """Every token id's byte piece for a ByteLevel tokenizer, or raise ValueError for any other tokenizer."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    decoder = getattr(backend, "decoder", None)
    if backend is None or decoder is None or type(decoder).__name__ != "ByteLevel":
        raise ValueError(f"tokenizer decoder is not ByteLevel: {type(decoder).__name__}")
    byte_decoder = {char: byte for byte, char in bytes_to_unicode().items()}
    added = backend.get_added_tokens_decoder()
    size = len(tokenizer)
    pieces: list[bytes] = []
    for token_id in range(size):
        token = added.get(token_id)
        if token is not None:
            pieces.append(b"" if token.special else token.content.encode("utf-8"))
            continue
        text = backend.id_to_token(token_id)
        if text is None:
            pieces.append(b"")
            continue
        try:
            pieces.append(bytes(byte_decoder[char] for char in text))
        except KeyError as exc:
            raise ValueError(f"token {token_id} has a character outside the ByteLevel alphabet") from exc
    return pieces
