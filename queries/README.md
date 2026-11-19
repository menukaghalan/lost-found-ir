# Queries and relevance judgments

Owner: **Data & queries role (A)**. Read this before writing a single lost report.

## Files

| Path | What | In git? |
| --- | --- | --- |
| `worksheets/dev_worksheet.csv` | 50 sampled found items + the lost reports you write | yes |
| `worksheets/test_worksheet.csv` | 100 sampled found items + lost reports | **no, until freeze day** |
| `dev/topics.tsv`, `dev/qrels.txt` | built by `scripts/03_build_topics.py` | yes |
| `test/topics.tsv`, `test/qrels.txt` | same, for test | **no, until freeze day** |
| `worksheets/<split>_pool.csv` | pooled pairs to judge for grade 1 | yes |

The test files are git-ignored on purpose. The person building the tokenizer must
never see them. Back them up somewhere private (your own drive). On freeze day:

```bash
git add -f queries/test/ queries/worksheets/test_*
git commit -m "Freeze test queries"
```

## Writing a lost report

For each row you see the found item (`item_name`, `description`, `station`,
`found_date`). Write what **the owner** would have typed into a lost-item form.

| Column | Rule |
| --- | --- |
| `lost_report` | 1–3 sentences, first person, natural. Do **not** copy the finder's wording. |
| `lost_date` | `YYYY-MM-DD`, 0–2 days before `found_date` (sometimes the same day). |
| `location` | A station, a neighbouring station, or a line ("Yellow Line"). Sometimes vague. |
| `tags` | `;`-separated, from: `easy`, `synonym`, `colour-variant`, `vague-location`, `brand-only`, `typo`, `no-description` |

Rules of thumb:

- Change at least one word to what an owner would say (bag → backpack, earbuds → AirPods, purse → wallet).
- Sometimes make the colour vaguer (black → dark, grey → silver).
- Sometimes add an owner-only detail the finder would not record (brand, what was inside).
- Rows with an empty `description` get the tag `no-description`.
- Spend about 1 minute per row. Don't agonise; consistency matters more than brilliance.

Example — found item `BAG | WITH LUNCH BOX | KAROL BAGH | 2024-03-20`:

```
lost_report: Left my black Wildcraft backpack on the train, it had my steel tiffin inside
lost_date:   2024-03-19
location:    Blue Line near Karol Bagh
tags:        synonym;brand-only
```

## Relevance grades

| Grade | Meaning |
| --- | --- |
| 2 | The exact target item (set automatically from the worksheet) |
| 1 | A plausible match a desk worker would also show the owner: same item type and colour family, same line or within 3 days |
| 0 | Not a match |

Grade-1 labels come from pooling (`scripts/06_make_pool.py`). Two people judge the
same 20 queries independently first; report how often they agree.
