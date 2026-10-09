"""Tests for the helpers the text and vector searches share."""

import pytest

from pop_can.search.utils import clean_names


@pytest.mark.parametrize("names", [None, []], ids=["none", "empty"])
def test_no_names_gives_an_empty_list(names: list[str] | None) -> None:
    assert clean_names(names) == []


def test_whitespace_around_each_name_is_removed() -> None:
    assert clean_names(["  KOLOR ", "\tLena Harbor\n"]) == ["KOLOR", "Lena Harbor"]


@pytest.mark.parametrize(
    "blank",
    ["", "   ", "\t\n", "　", " 　"],
    ids=["empty", "spaces", "tab and newline", "ideographic space", "mixed spaces"],
)
def test_blank_names_are_dropped(blank: str) -> None:
    assert clean_names([blank, "KOLOR"]) == ["KOLOR"]


def test_ideographic_space_around_a_name_is_removed() -> None:
    assert clean_names(["　吳文忻　"]) == ["吳文忻"]


def test_case_and_inner_spacing_are_kept() -> None:
    names = ["kolor", "Beat  Friday", "Christy 陳懿"]

    assert clean_names(names) == names


def test_order_is_kept_and_the_input_is_not_changed() -> None:
    names = [" b ", "", " a "]

    assert clean_names(names) == ["b", "a"]
    assert names == [" b ", "", " a "]
