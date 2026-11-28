# Dataset Provenance & Validation Summary

- **Source Repository:** https://github.com/mbalvi/student_feedback_data
- **Raw File URL:** https://raw.githubusercontent.com/mbalvi/student_feedback_data/main/Student_Feedback.csv
- **License:** GNU General Public License v3.0 (GPL-3.0)
- **Domain:** Higher Education Institute (HEI) student feedback comments covering teaching methodology, subject knowledge, course content, attitude, assessment, and classroom environment.
- **Raw Encoding:** `cp1252` (contains Windows non-breaking space `0xa0` bytes)
- **Raw Schema:** `comments` (text), `sentiments` (`1` = Positive, `0` = Negative, `2` = Neutral)
- **Raw Record Count:** 1,086 (`Positive`: 551, `Negative`: 436, `Neutral`: 99)
- **Validation & Deduplication:**
  - Missing/empty feedback entries: 0
  - Invalid sentiment labels: 0
  - Conflicting-label duplicate texts removed: 2 (`"You taught us very well"` labeled Negative vs `"you taught us very well"` labeled Positive)
  - Normalized text duplicates removed: 23
- **Clean Record Count:** 1,061 (`Positive`: 548 [51.65%], `Negative`: 414 [39.02%], `Neutral`: 99 [9.33%])
- **Class Imbalance:** Max-to-min class ratio is 5.54 (Neutral is the minority class at 9.33%).
