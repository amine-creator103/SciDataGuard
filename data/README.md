# Synthetic laboratory data

The four rows are manually specified synthetic measurements. Regenerate them with
`python scripts/generate_example_data.py`. No random source or seed is used.
IDs and UTC timestamps identify fictional samples. Temperature is in degrees
Celsius, pressure is in kPa, and its companion is a one-standard-deviation
uncertainty in kPa. Rows 3 and 4 deliberately contain a missing temperature
and an out-of-range pressure. The dataset and generator use the project MIT license.
