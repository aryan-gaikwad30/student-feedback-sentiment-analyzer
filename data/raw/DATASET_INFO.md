# Dataset Provenance, Attribution & License Summary

- **Original Dataset Repository:** https://github.com/mbalvi/student_feedback_data
- **Raw File URL:** https://raw.githubusercontent.com/mbalvi/student_feedback_data/main/Student_Feedback.csv
- **Upstream License:** GNU General Public License v3.0 (GPL-3.0) — verbatim license text preserved in [`data/raw/LICENSE`](LICENSE).
- **Attribution:** Derived from `Student_Feedback.csv` by `mbalvi/student_feedback_data`.
- **Domain:** Higher Education Institute (HEI) student feedback comments covering teaching methodology, subject knowledge, course content, attitude, assessment, and classroom environment.
- **Raw Encoding:** `cp1252` (contains Windows non-breaking space `0xa0` bytes)
- **Raw Schema:** `comments` (text), `sentiments` (`1` = Positive, `0` = Negative, `2` = Neutral)
- **Raw Record Count:** 1,086 (`Positive`: 551, `Negative`: 436, `Neutral`: 99)
- **Modifications Applied in `data/processed/student_feedback_clean.csv`:**
  - Normalized column names (`comments` -> `feedback`, `sentiments` -> `sentiment`) and integer labels (`1` -> `Positive`, `0` -> `Negative`, `2` -> `Neutral`).
  - Removed 2 conflicting-label duplicate rows (`"You taught us very well"` labeled Negative vs `"you taught us very well"` labeled Positive).
  - Removed 23 case/whitespace-normalized duplicate rows.
  - Saved output in UTF-8 encoding (`1,061` clean rows: `Positive`: 548 [51.65%], `Negative`: 414 [39.02%], `Neutral`: 99 [9.33%]).
- **Class Imbalance:** Max-to-min class ratio is 5.54 (Neutral is the minority class at 9.33%).
