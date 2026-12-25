"""Loading the corpus: row i of the table must always belong to row i of the embeddings."""
import json

import pandas as pd
import pytest
import torch

from conftest import make_corpus, unit
from daleel.corpus import excluded_links, load_corpus, parse_categories


def write_corpus(folder, df, start=0, csv="multi_scholar_clean.csv", pt="qwen3_06b_multi_scholar_embeddings.pt"):
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / csv, index=False)
    torch.save(torch.stack([unit(start + i) for i in range(len(df))]), folder / pt)


def write_extra(folder, links, start, source="New Scholar (YouTube)"):
    df = pd.DataFrame({"fatwa_id": range(len(links)), "source": source, "title": [f"extra {i}" for i in range(len(links))],
                       "question": "q", "answer": "a", "links": links, "categories": "[]", "embed_text": "t"})
    write_corpus(folder, df, start, "clean.csv", "embeddings.pt")


def position(emb, i):
    return int(emb[i].argmax())


def test_rows_and_embeddings_stay_together_after_filtering(tmp_path):
    df = make_corpus()
    df.loc[[1, 5], "source"] = "Saleh bin Humaid"  # not in INCLUDED_SCHOLARS
    write_corpus(tmp_path, df)
    corpus = load_corpus(tmp_path)
    out, emb = corpus.df, corpus.embeddings
    assert len(out) == len(emb) == 10
    assert [f"title {position(emb, i)}" for i in range(len(emb))] == list(out["title"])


def test_missing_text_is_empty_not_the_word_nan(tmp_path):
    df = make_corpus()
    df.loc[1, "question"] = None
    write_corpus(tmp_path, df)
    assert load_corpus(tmp_path).df.loc[1, "question"] == ""


def test_fatwas_without_an_answer_are_not_searchable(tmp_path):
    df = make_corpus()
    df.loc[0, "answer"] = None
    df.loc[5, "answer"] = "  "
    write_corpus(tmp_path, df)
    corpus = load_corpus(tmp_path)
    out, emb = corpus.df, corpus.embeddings
    assert len(out) == len(emb) == 10
    assert [f"title {position(emb, i)}" for i in range(len(emb))] == list(out["title"])


def test_extra_datasets_skip_repeated_and_excluded_videos(tmp_path):
    write_corpus(tmp_path, make_corpus())
    extra = tmp_path / "extra"
    write_extra(extra / "a", ["https://youtu.be/1", "https://youtu.be/2", "https://youtu.be/2"], 20)
    write_extra(extra / "b", ["https://youtu.be/1", "https://youtu.be/3", "https://youtu.be/4"], 30)
    (extra / "b" / "exclusions.json").write_text(json.dumps({"links": {"https://youtu.be/4": {"reason": "x"}}}))
    corpus = load_corpus(tmp_path)
    out, emb = corpus.df, corpus.embeddings
    added = out.iloc[12:]
    assert list(added["links"]) == ["https://youtu.be/1", "https://youtu.be/2", "https://youtu.be/3"]
    assert [position(emb, i) for i in added.index] == [20, 21, 31]
    assert out["fatwa_id"].is_unique
    assert "New Scholar (YouTube)" in corpus.scholars


def test_one_corpus_does_not_change_the_next(tmp_path):
    """The scholars of an extra dataset used to be added to a global list."""
    write_corpus(tmp_path / "a", make_corpus())
    write_extra(tmp_path / "a" / "extra" / "x", ["https://youtu.be/1"], 20, source="Saleh bin Humaid")
    load_corpus(tmp_path / "a")
    df = make_corpus()
    df.loc[1, "source"] = "Saleh bin Humaid"
    write_corpus(tmp_path / "b", df)
    assert "Saleh bin Humaid" not in load_corpus(tmp_path / "b").scholars


def test_a_broken_exclusions_file_hides_nothing(tmp_path):
    (tmp_path / "exclusions.json").write_text("{not json")
    assert excluded_links(tmp_path) == set()


@pytest.mark.parametrize("rows, dim", [(5, 1024), (12, 8)])
def test_embeddings_of_the_wrong_size_are_refused(tmp_path, rows, dim):
    write_corpus(tmp_path, make_corpus().head(4) if rows == 5 else make_corpus())
    torch.save(torch.ones(rows, dim), tmp_path / "qwen3_06b_multi_scholar_embeddings.pt")
    with pytest.raises(ValueError):
        load_corpus(tmp_path)


def test_missing_files_are_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="multi_scholar_clean.csv"):
        load_corpus(tmp_path)


@pytest.mark.parametrize("value, expected", [
    ("['الفقه', 'الصيام']", ["الفقه", "الصيام"]), ("[]", []), ("", []), (None, []), (float("nan"), []),
    (["a", " "], ["a"]), ("a, b;c", ["a", "b", "c"]),
])
def test_categories(value, expected):
    assert parse_categories(value) == expected
