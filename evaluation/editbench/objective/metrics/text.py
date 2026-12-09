"""Whole-clip text errors and the aligned speech duration used for speech RDE."""
import ctypes as ct
import os
import re
import unicodedata
from functools import lru_cache

from rapidfuzz.distance import Levenshtein


@lru_cache(maxsize=1)
def icu_transliterator():
    """Bind the same ICU Traditional-Simplified transliterator used by the benchmark."""
    lib = ct.CDLL(os.environ.get("ICU_I18N_LIBRARY", "libicui18n.so.75"))
    char = ct.POINTER(ct.c_uint16)
    integer = ct.c_int32
    new = lib.utrans_openU_75
    new.restype = ct.c_void_p
    new.argtypes = [char, integer, integer, char, integer, ct.c_void_p, ct.POINTER(integer)]
    convert = lib.utrans_transUChars_75
    convert.argtypes = [ct.c_void_p, char, ct.POINTER(integer), integer, integer,
                        ct.POINTER(integer), ct.POINTER(integer)]
    convert.restype = None
    name = "Traditional-Simplified".encode("utf-16-le")
    length = len(name) // 2
    status = integer()
    handle = new((ct.c_uint16 * length).from_buffer_copy(name), length, 0, None,
                 0, None, ct.byref(status))
    if not handle or status.value > 0:
        raise RuntimeError(f"ICU initialization failed ({status.value})")
    return lib, handle, convert


@lru_cache(maxsize=4096)
def simplified(text):
    _, handle, convert = icu_transliterator()
    raw = text.encode("utf-16-le")
    length = ct.c_int32(len(raw) // 2)
    buffer = (ct.c_uint16 * (length.value * 4 + 24))()
    ct.memmove(buffer, raw, len(raw))
    end, status = ct.c_int32(length.value), ct.c_int32()
    convert(handle, buffer, ct.byref(length), len(buffer), 0, ct.byref(end), ct.byref(status))
    if status.value > 0:
        raise ValueError(f"ICU conversion failed ({status.value})")
    return bytes(buffer)[:2 * length.value].decode("utf-16-le")


def tokens(text, unit, convert):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    if convert:
        text = simplified(text)
    text = "".join(c if unicodedata.category(c)[0] in "LNM" or c == "'" else " " for c in text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
    words = text.split()
    return list("".join(words)) if unit == "CER" else words


def text_error(unit, gt, hypothesis):
    # Kana identifies Japanese passages whose Han characters must keep their spelling.
    kana = re.compile(r"[\u3040-\u30ff]")
    reference = tokens(gt, unit, not kana.search(gt))
    output = tokens(hypothesis, unit, not kana.search(gt) and not kana.search(hypothesis))
    if not reference:
        raise ValueError("empty_normalized_gt")
    errors = Levenshtein.distance(reference, output)
    return errors / len(reference), errors, len(reference)


def speech_span(transcript, source_text):
    chinese = bool(re.search(r"[\u3400-\u9fff]", source_text))
    unit = "CER" if chinese else "WER"
    reference = tokens(source_text, unit, chinese)
    hypothesis, times = [], []
    for mark in transcript["times"]:
        for token in tokens(mark["text"], unit, chinese):
            hypothesis.append(token)
            times.append((mark["start_time"], mark["end_time"]))
    matched = {}
    for tag, start, end, other_start, _ in Levenshtein.opcodes(reference, hypothesis):
        if tag == "equal":
            for index in range(start, end):
                matched[index] = other_start + index - start
    last = len(reference) - 1
    if 0 not in matched or last not in matched or len(matched) < 0.6 * len(reference):
        raise ValueError("sentence_endpoints_not_aligned")
    seconds = times[matched[last]][1] - times[matched[0]][0]
    if seconds <= 0:
        raise ValueError("invalid_speech_span")
    return seconds
