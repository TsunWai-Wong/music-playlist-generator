"""Tests for the helpers the text and vector searches share."""

import pytest

from pop_can.search.utils import check_table_name, clean_names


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


@pytest.mark.parametrize(
    "table", ["curated.song_embeddings", "curated.song_embeddings_3072", "a_b.c1"]
)
def test_a_plain_schema_and_table_name_is_accepted(table: str) -> None:
    assert check_table_name(table) == table


@pytest.mark.parametrize(
    "table",
    ["songs", "curated.songs; DROP TABLE x", "Curated.Songs", "curated.", "a.b.c", ""],
)
def test_anything_else_is_refused_before_it_reaches_sql(table: str) -> None:
    with pytest.raises(ValueError, match="not a plain schema.table name"):
        check_table_name(table)
