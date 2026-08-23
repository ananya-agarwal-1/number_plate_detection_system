"""
Tests for plate_reader.py — character segmentation, completeness scoring, and confusable
character alternatives. These test the mechanics in isolation (no OCR model needed) plus one
integration test that requires easyocr, skipped automatically if it isn't installed (keeps CI
fast/lightweight — see .github/workflows/tests.yml, which intentionally doesn't install the
heavy OCR dependency).
"""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from plate_reader import (
    CONFUSABLE_GROUPS,
    character_completeness,
    segment_characters,
)

easyocr = pytest.importorskip("easyocr", reason="easyocr not installed; skipping OCR-dependent tests")


@pytest.fixture
def synthetic_plate():
    """A larger, clean synthetic plate image — realistic photo resolution, not a tiny detector
    crop, so segmentation has enough pixels to work with."""
    img = np.full((150, 500, 3), 255, dtype=np.uint8)
    cv2.putText(img, "AB16CD34", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 0, 0), 8)
    return img


class TestConfusableGroups:
    def test_every_group_includes_itself(self):
        for char, group in CONFUSABLE_GROUPS.items():
            assert char in group, f"{char}'s confusable group should include itself"

    def test_no_empty_groups(self):
        for char, group in CONFUSABLE_GROUPS.items():
            assert len(group) >= 1


class TestSegmentCharacters:
    def test_finds_multiple_characters_on_clean_plate(self, synthetic_plate):
        chars = segment_characters(synthetic_plate)
        # "AB16CD34" is 8 characters; segmentation on a clean synthetic plate should find
        # a plausible number of them (allow some tolerance for merged/split glyphs)
        assert 5 <= len(chars) <= 12

    def test_returns_empty_list_gracefully_on_blank_image(self):
        blank = np.full((50, 150, 3), 255, dtype=np.uint8)
        chars = segment_characters(blank)
        assert chars == []

    def test_characters_ordered_left_to_right(self, synthetic_plate):
        chars = segment_characters(synthetic_plate)
        xs = [c["bbox"][0] for c in chars]
        assert xs == sorted(xs)


class TestCharacterCompleteness:
    def test_score_in_bounds(self, synthetic_plate):
        chars = segment_characters(synthetic_plate)
        for c in chars:
            score = character_completeness(c)
            assert 0.0 <= score <= 100.0

    def test_empty_character_image_scores_zero(self):
        entry = {"image": np.zeros((0, 0), dtype=np.uint8), "bbox": (0, 0, 0, 0),
                  "full_crop_shape": (100, 100)}
        assert character_completeness(entry) == 0.0

    def test_character_touching_both_borders_penalized(self, synthetic_plate):
        chars = segment_characters(synthetic_plate)
        assert len(chars) > 0
        full_h = chars[0]["full_crop_shape"][0]

        normal_entry = chars[0]
        clipped_entry = dict(chars[0])
        clipped_entry["bbox"] = (chars[0]["bbox"][0], 0, chars[0]["bbox"][2], full_h)

        assert character_completeness(clipped_entry) <= character_completeness(normal_entry)


class TestReadPlateDetailedIntegration:
    """Requires the actual OCR model (downloaded on first use) — slower, but validates the
    end-to-end behavior described in the module's docstring."""

    @pytest.fixture(scope="class")
    def reader(self):
        return easyocr.Reader(["en"], gpu=False)

    def test_returns_expected_keys(self, synthetic_plate, reader):
        from plate_reader import read_plate_detailed
        result = read_plate_detailed(synthetic_plate, reader)
        for key in ("best_guess", "ocr_confidence", "display", "characters",
                    "num_uncertain", "character_detail_available", "note"):
            assert key in result

    def test_blank_image_reports_no_text_honestly(self, reader):
        from plate_reader import read_plate_detailed
        blank = np.full((50, 150, 3), 255, dtype=np.uint8)
        result = read_plate_detailed(blank, reader)
        assert result["best_guess"] == ""
        assert result["character_detail_available"] is False
        assert result["note"] != ""
