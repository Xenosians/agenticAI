"""Byte pieces and call-token tables for specialist constraints (17 Dec 2026).

A generation-time rule works on the bytes each token writes. For a Hugging Face ByteLevel BPE tokenizer the base
vocabulary stores bytes as GPT-2's visible Unicode characters; added non-special tokens write their UTF-8 content and
special tokens write no bytes. Any other tokenizer is refused rather than guessed at.
"""
from types import SimpleNamespace

import pytest
import torch

from subagents.llm.runtime.plan_constraint import CallTokenTable, hf_call_table
from subagents.llm.runtime.token_bytes import bytes_to_unicode, hf_byte_pieces


class ByteLevel:
    """Stands in for tokenizers.decoders.ByteLevel (matched by class name)."""


class Added:
    def __init__(self, content, special=False):
        self.content, self.special = content, special


class RawBackend:
    def __init__(self, tokens, added=None, decoder=None):
        self._tokens = tokens
        self._added = added or {}
        self.decoder = ByteLevel() if decoder is None else decoder

    def get_added_tokens_decoder(self):
        return dict(self._added)

    def id_to_token(self, token_id):
        return self._tokens[token_id]


class FakeTokenizer:
    def __init__(self, raw, size):
        self.backend_tokenizer = raw
        self._size = size

    def __len__(self):
        return self._size


def encode_piece(piece):
    return "".join(bytes_to_unicode()[byte] for byte in piece)


def test_bytes_to_unicode_is_a_reversible_map_of_every_byte():
    mapping = bytes_to_unicode()
    assert len(mapping) == 256 and set(mapping) == set(range(256))
    assert len(set(mapping.values())) == 256
    assert mapping[ord("!")] == "!" and mapping[ord("~")] == "~"
    assert mapping[ord(" ")] == "\u0120" and mapping[0] == "\u0100"


def test_hf_byte_pieces_combines_bytelevel_base_and_added_tokens():
    pieces = [b"a", b'{"na', b"x", b"me", "é".encode("utf-8")]
    tokens = [encode_piece(piece) for piece in pieces]
    added = {
        0: Added("<unk>", special=True),
        2: Added("Z", special=False),
    }
    raw = RawBackend(tokens, added)
    assert hf_byte_pieces(FakeTokenizer(raw, len(tokens))) == [b"", b'{"na', b"Z", b"me", "é".encode("utf-8")]


def test_an_added_token_writes_its_utf8_content_and_specials_write_no_bytes():
    raw = RawBackend([encode_piece(b"a"), encode_piece(b"b")], {
        0: Added("<eos>", special=True),
        1: Added("café", special=False),
    })
    assert hf_byte_pieces(FakeTokenizer(raw, 2)) == [b"", "café".encode("utf-8")]


def test_a_missing_base_token_writes_no_bytes():
    class Missing(RawBackend):
        def id_to_token(self, token_id):
            return None

    raw = Missing([])
    assert hf_byte_pieces(FakeTokenizer(raw, 2)) == [b"", b""]


@pytest.mark.parametrize("tokenizer", [
    object(),
    SimpleNamespace(backend_tokenizer=None),
    FakeTokenizer(RawBackend([], decoder=object()), 0),
])
def test_a_tokenizer_that_is_not_bytelevel_is_refused(tokenizer):
    with pytest.raises(ValueError, match="not ByteLevel"):
        hf_byte_pieces(tokenizer)


def test_a_base_token_with_a_character_outside_the_byte_alphabet_is_refused():
    raw = RawBackend(["a", "☃"])
    with pytest.raises(ValueError, match="token 1"):
        hf_byte_pieces(FakeTokenizer(raw, 2))


def test_hf_call_table_builds_a_call_token_table_from_the_tokenizer():
    pieces = [b"", b"a", b'"']
    raw = RawBackend([encode_piece(piece) for piece in pieces])
    table = hf_call_table(FakeTokenizer(raw, len(pieces)))
    assert isinstance(table, CallTokenTable)
    assert table.pieces == pieces
    assert table.piece_to_ids == {b"a": (1,), b'"': (2,)}
    assert table.specials == [0] and table.quote_ids == [2]


TABLE_PIECES = [
    b"", b"a", b"a", b"ab", b"abc", b"b", b" ", b" \t", b"\t", b"\n", b'"', b' \\', b'{', b"[\r",
    "é".encode("utf-8"), b"a" + "é".encode("utf-8"),
]


def _table():
    return CallTokenTable(TABLE_PIECES)


def test_call_token_table_groups_duplicate_pieces_and_finds_pieces_by_prefix():
    table = _table()
    assert table.piece_to_ids[b"a"] == (1, 2)
    assert table.piece_to_ids[b"ab"] == (3,)
    assert b"" not in table.piece_to_ids
    assert table.starts_with(b"a") == (1, 2, 3, 4, 15)
    assert table.starts_with(b"ab") == (3, 4)
    assert table.starts_with(b"abc") == (4,)
    assert table.starts_with(b"zzz") == ()
    assert table.starts_with(b"") == tuple(range(1, len(TABLE_PIECES)))


def test_call_token_table_caches_prefix_lookups():
    table = _table()
    first = table.starts_with(b"ab")
    assert table.starts_with(b"ab") is first
    assert b"ab" in table._starts_cache


def test_call_token_table_marks_json_text_refusal_text_and_whitespace_only_pieces():
    table = _table()
    assert table.specials == [0]
    assert table.json_text_ids == [1, 2, 3, 4, 5, 6, 12, 14, 15]
    refusal_expected = [index for index, piece in enumerate(TABLE_PIECES)
                        if piece and not (set(piece) & set(b"[{\r\n"))]
    assert torch.nonzero(table.refusal_text).flatten().tolist() == refusal_expected
    assert table.quote_ids == [10, 11]
    assert table.ws_ids == [6, 7, 8, 9]
    assert torch.nonzero(table.json_text).flatten().tolist() == [1, 2, 3, 4, 5, 6, 12, 14, 15]
    assert torch.nonzero(table.ws_only).flatten().tolist() == [6, 7, 8, 9]
    assert table.lengths.tolist() == [len(piece) for piece in TABLE_PIECES]
    assert table.lengths.dtype == torch.long
    assert table.max_piece == max(len(piece) for piece in TABLE_PIECES)
    assert table.size == len(TABLE_PIECES)
