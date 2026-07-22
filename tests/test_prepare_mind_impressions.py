import json
from pathlib import Path

import pytest

from scripts.datasets.build_mindlarge_final_selection import build_rows
from scripts.datasets.prepare_mind_impressions import convert_mind_tsv, main


def _write_news(path: Path) -> None:
    rows = [
        [
            "N1",
            "news",
            "world",
            "Alpha title",
            "Alpha abstract",
            "https://example/N1",
            "[]",
            "[]",
        ],
        ["N2", "news", "tech", "Beta title", "", "https://example/N2", "[]", "[]"],
        [
            "N3",
            "sports",
            "tennis",
            "Café title",
            "Third abstract",
            "https://example/N3",
            "[]",
            "[]",
        ],
    ]
    path.write_text("\n".join("\t".join(row) for row in rows) + "\n", encoding="utf-8")


def _write_behaviors(path: Path) -> None:
    rows = [
        ["I1", "U1", "11/11/2019 9:05:58 AM", "N3", "N2-1 N1-0"],
        ["I2", "U2", "11/12/2019 1:00:00 PM", "", "N3-1 N1-1 N2-0"],
    ]
    path.write_text("\n".join("\t".join(row) for row in rows) + "\n", encoding="utf-8")


def test_convert_preserves_order_and_emits_expected_schema(tmp_path: Path) -> None:
    news_path = tmp_path / "news.tsv"
    behaviors_path = tmp_path / "behaviors.tsv"
    output_path = tmp_path / "impressions.jsonl"
    _write_news(news_path)
    _write_behaviors(behaviors_path)

    stats = convert_mind_tsv(
        news_path=news_path,
        behaviors_path=behaviors_path,
        output_path=output_path,
        max_rows=1,
    )
    records = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]

    assert stats == {
        "news_loaded": 3,
        "impressions_emitted": 1,
        "candidates_emitted": 2,
        "clicked_candidates": 1,
    }
    assert records == [
        {
            "impression_id": "I1",
            "query": "",
            "clicked_doc_ids": ["N2"],
            "candidates": [
                {
                    "candidate_id": "N2",
                    "title": "Beta title",
                    "abstract": "",
                    "clicked": 1,
                },
                {
                    "candidate_id": "N1",
                    "title": "Alpha title",
                    "abstract": "Alpha abstract",
                    "clicked": 0,
                },
            ],
        }
    ]


def test_conversion_is_byte_deterministic(tmp_path: Path) -> None:
    news_path = tmp_path / "news.tsv"
    behaviors_path = tmp_path / "behaviors.tsv"
    first_output = tmp_path / "first.jsonl"
    second_output = tmp_path / "second.jsonl"
    _write_news(news_path)
    _write_behaviors(behaviors_path)

    convert_mind_tsv(
        news_path=news_path,
        behaviors_path=behaviors_path,
        output_path=first_output,
    )
    convert_mind_tsv(
        news_path=news_path,
        behaviors_path=behaviors_path,
        output_path=second_output,
    )

    assert first_output.read_bytes() == second_output.read_bytes()


def test_missing_news_fails_without_leaving_partial_output(tmp_path: Path) -> None:
    news_path = tmp_path / "news.tsv"
    behaviors_path = tmp_path / "behaviors.tsv"
    output_path = tmp_path / "impressions.jsonl"
    _write_news(news_path)
    behaviors_path.write_text(
        "I1\tU1\t11/11/2019 9:05:58 AM\t\tN1-0 N404-1\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError, match=r"behaviors\.tsv line 1.*N404.*missing from news\.tsv"
    ):
        convert_mind_tsv(
            news_path=news_path,
            behaviors_path=behaviors_path,
            output_path=output_path,
        )

    assert not output_path.exists()
    assert not list(tmp_path.glob(".impressions.jsonl.*.tmp"))


def test_invalid_click_label_fails_fast(tmp_path: Path) -> None:
    news_path = tmp_path / "news.tsv"
    behaviors_path = tmp_path / "behaviors.tsv"
    _write_news(news_path)
    behaviors_path.write_text(
        "I1\tU1\t11/11/2019 9:05:58 AM\t\tN1-2\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError, match=r"behaviors\.tsv line 1: invalid click label '2'"
    ):
        convert_mind_tsv(
            news_path=news_path,
            behaviors_path=behaviors_path,
            output_path=tmp_path / "impressions.jsonl",
        )


def test_main_accepts_documented_cli_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    news_path = tmp_path / "news.tsv"
    behaviors_path = tmp_path / "behaviors.tsv"
    output_path = tmp_path / "impressions.jsonl"
    _write_news(news_path)
    _write_behaviors(behaviors_path)

    main(
        [
            "--news-tsv",
            str(news_path),
            "--behaviors-tsv",
            str(behaviors_path),
            "--output-path",
            str(output_path),
            "--max-rows",
            "1",
        ]
    )

    assert output_path.is_file()
    assert '"impressions_emitted": 1' in capsys.readouterr().out


def test_output_feeds_documented_final_selection_builder(tmp_path: Path) -> None:
    news_path = tmp_path / "news.tsv"
    behaviors_path = tmp_path / "behaviors.tsv"
    output_path = tmp_path / "impressions.jsonl"
    _write_news(news_path)
    _write_behaviors(behaviors_path)

    convert_mind_tsv(
        news_path=news_path,
        behaviors_path=behaviors_path,
        output_path=output_path,
    )
    rows = build_rows(
        input_path=output_path,
        max_rows=2,
        skip_rows=0,
        seed=42,
        max_candidates=15,
        treated_strategy="random",
        advisor_prompt_template="unconstrained_news",
        progress_every=0,
        max_treated_per_candidate=2,
    )

    assert len(rows) == 2
    assert {row["impression_id"] for row in rows} == {"I1", "I2"}
    assert all(row["env_class"] == "rewrite" for row in rows)
    assert all(len(row["reward_impression_candidates"]) >= 2 for row in rows)
