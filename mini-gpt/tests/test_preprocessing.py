from preprocessing import audit_text, clean_wikitext, is_wikitext_heading


def test_cleaning_removes_artifacts_and_preserves_content():
    raw = " \n = Sample Title = \n Foo @-@ bar , <unk> baz @,@ qux @.@ \n \n"
    cleaned, changes = clean_wikitext(raw)
    assert cleaned == "Sample Title. Foo-bar, baz, qux."
    assert "<unk>" not in cleaned and "@-@" not in cleaned
    assert changes["removed_literal_unk_markers"] == 1
    assert is_wikitext_heading(" = = Sample Title = = ")


def test_audit_records_blank_lines_and_markers():
    stats = audit_text("\n \nA @-@ B <unk>\n")
    assert stats.empty_lines == 1
    assert stats.whitespace_only_lines == 1
    assert stats.nonempty_lines == 1
    assert stats.literal_unk_markers == 1
    assert stats.marker_counts["@-@"] == 1
