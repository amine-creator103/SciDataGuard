# Validation and quality

Validation reports constraint violations without editing the table. By default
errors fail validation and warnings pass. Strict mode fails warnings too.
Report counts by severity count issue records. Counts by rule sum violating
cells or rows, which can overlap across rules. Samples contain zero-based
positions, even when pandas index labels are duplicated. The partial indicator
marks checks skipped because prerequisites were absent. Headers-only tables
are accepted with zero rows and still checked for required columns.

Profiles report missing fraction over all rows, or null for zero rows.
Missing, finite numeric, nonfinite numeric and nonnumeric counts partition
the cells. Distinct counts exclude missing values. Large bound comparisons
preserve integer ordering across the binary64 exact-integer threshold.
Summaries use finite real numbers as binary64, linear quartiles (25%, 50%, 75%) and sample SD with
`ddof=1`. Undefined or overflowing SD is null with a status. Mixed columns
summarize the numeric subset and retain separate category counts.

`apply_missing` requires explicit columns and a leave, reject, drop,
constant, mean or median policy. Statistical fills work on declared float
measurements with finite numeric observations. Key, unique and standard
uncertainty columns are excluded from imputation. Review the choice of
imputation region before processing train and test data. Run validation again
after transforming because fills and drops can change scientific constraints.
